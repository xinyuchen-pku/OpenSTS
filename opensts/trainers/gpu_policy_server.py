"""Learner-local batched inference over the actors' shared-memory slots."""

from bisect import bisect_left
from contextlib import nullcontext
from threading import Lock
import warnings

import numpy as np
import torch

from ..env.shm_ring import OBS_FIELDS, observation_fields


class GPUInferenceServer:
    def __init__(self, model, config, workers, lanes, device, bf16, action_seed, bucket_sizes=None,
                 *, use_cudagraph=True, stream=None, remote_workers=0):
        self.model, self.device, self.bf16 = model, device, bf16
        self.cuda = device.type == "cuda"
        self.stream, self.graph, self.prev_total = stream, None, 0
        self.workers, self.capacity = workers, workers * lanes
        self.lock = Lock()
        batch = self.capacity
        self.bucket_sizes = tuple(sorted(set(bucket_sizes or ())))
        if self.bucket_sizes and (self.bucket_sizes[0] < 1 or self.bucket_sizes[-1] != batch):
            raise ValueError("Inference buckets must be positive and cover the server capacity")
        self.cpu = tuple(torch.empty((batch, *shape), dtype=torch.from_numpy(np.empty(0, dtype=dtype)).dtype,
                                     pin_memory=self.cuda)
                         for dtype, shape in observation_fields(config.max_tokens, config.max_actions).values())
        self.inputs = tuple(tensor.numpy() for tensor in self.cpu)
        if self.cuda:
            self.generator = torch.Generator(device=device).manual_seed(action_seed)
            self.cpu_outputs = tuple(torch.empty(batch, dtype=dtype, pin_memory=True)
                                     for dtype in (torch.int64, torch.float32, torch.float32))
            self.outputs = tuple(tensor.numpy() for tensor in self.cpu_outputs)
            if use_cudagraph and bucket_sizes is None and isinstance(model, torch.nn.Module):
                self._capture(batch, config.max_actions)
        else:
            self.generators = [torch.Generator(device=device).manual_seed(action_seed + worker)
                               for worker in range(workers + remote_workers)]

    def _autocast(self):
        # Capture the parameter casts so replay sees in-place policy updates.
        return torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False) if self.bf16 else nullcontext()

    @torch.inference_mode()
    def _capture(self, batch, max_actions):
        with torch.cuda.device(self.device):
            current = torch.cuda.current_stream(self.device)
            stream = self.stream
            if stream is None or stream == torch.cuda.default_stream(self.device):
                stream = torch.cuda.Stream(device=self.device, priority=-1)
            stream.wait_stream(current)
            try:
                with torch.cuda.stream(stream):
                    inputs = tuple(torch.zeros_like(tensor, device=self.device) for tensor in self.cpu)
                    gpu_noise = torch.ones((batch, max_actions), dtype=torch.float32, device=self.device)
                    with self._autocast():
                        for _ in range(3):
                            self.model(*inputs)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream), self._autocast():
                        output = self.model(*inputs)
                        log_probs = output.logits.float().log_softmax(-1)
                        actions = (log_probs - gpu_noise.log()).argmax(-1)
                        logp = log_probs.gather(1, actions[:, None]).squeeze(1)
                        values = output.value.float()
                self.gpu_inputs, self.gpu_noise = inputs, gpu_noise
                self.static_outputs, self.graph = (actions, logp, values), graph
            except RuntimeError as exc:
                warnings.warn(f"STS2 CUDA Graph capture failed; using eager inference ({exc})",
                              RuntimeWarning, stacklevel=2)
            finally:
                current.wait_stream(stream)

    def _forward(self, total):
        batch = self.bucket_sizes[bisect_left(self.bucket_sizes, total)] if self.bucket_sizes else total
        inputs = tuple(tensor[:total].to(self.device, non_blocking=True) for tensor in self.cpu)
        if batch > total:
            inputs = tuple(torch.cat((tensor, tensor.new_zeros((batch - total, *tensor.shape[1:])))) for tensor in inputs)
        with self._autocast():
            return self.model(*inputs)

    def serve(self, requests):
        # Packing, sampling, and writing responses all reuse the same buffers.
        device = torch.cuda.device(self.device) if self.cuda else nullcontext()
        with self.lock, device:
            self._serve(requests)

    def serve_remote(self, worker_slot, rows, start, count, bootstrap):
        worker = self.workers + worker_slot
        for offset in range(0, count, self.capacity):
            self.serve([(worker, rows, start + offset, min(self.capacity, count - offset), bootstrap)])

    @torch.inference_mode()
    def _serve(self, requests):
        total = 0
        packed = []
        for worker, rows, start, count, bootstrap in requests:
            src, dst = slice(total, total + count), slice(start, start + count)
            for field, target in zip(OBS_FIELDS, self.inputs, strict=True):
                target[src] = rows[field][dst]
            packed.append((worker, rows, src, dst, bootstrap))
            total += count
        if not total:
            return
        with torch.cuda.stream(self.stream) if self.stream is not None else nullcontext():
            if self.graph is not None:
                for field, host, device in zip(OBS_FIELDS, self.cpu, self.gpu_inputs, strict=True):
                    device[:total].copy_(host[:total], non_blocking=True)
                    if total < self.prev_total and field in ("tok_mask", "cand_mask"):
                        device[total:self.prev_total].zero_()
                self.prev_total = total
                self.gpu_noise.exponential_(generator=self.generator)
                self.graph.replay()
                actions, logp, values = self.static_outputs
            else:
                output = self._forward(total)
                log_probs = output.logits[:total].log_softmax(-1)
                if self.cuda:
                    noise = torch.empty_like(log_probs).exponential_(generator=self.generator)
                else:
                    noise = torch.ones_like(log_probs)
                    for worker, _, src, _, bootstrap in packed:
                        if not bootstrap:
                            noise[src].exponential_(generator=self.generators[worker])
                actions = (log_probs - noise.log()).argmax(-1)
                logp = log_probs.gather(1, actions[:, None]).squeeze(1)
                values = output.value[:total]
            if self.cuda:
                for host, result in zip(self.cpu_outputs, (actions, logp, values), strict=True):
                    host[:total].copy_(result[:total], non_blocking=True)
                torch.cuda.current_stream(self.device).synchronize()
                actions, logp, values = self.outputs
            else:
                actions, logp, values = actions.cpu().numpy(), logp.cpu().numpy(), values.cpu().numpy()
        for _, rows, src, dst, bootstrap in packed:
            rows["value"][dst] = values[src]
            if not bootstrap:
                rows["action"][dst], rows["logp"][dst] = actions[src], logp[src]
