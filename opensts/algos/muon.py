"""Moonlight momentum orthogonalization for hidden matrices."""

from collections.abc import Callable, Iterable, Mapping
from typing import Any

import torch
from torch import Tensor, nn
from torch.optim import AdamW, Optimizer


def _newton_schulz(matrix: Tensor, steps: int, batched: bool = False) -> Tensor:
    transpose = matrix.shape[-2] > matrix.shape[-1]
    matrix = matrix.mT if transpose else matrix
    matrix = matrix / (matrix.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    multiply = torch.bmm if batched else torch.matmul
    for _ in range(steps):
        gram = multiply(matrix, matrix.mT)
        matrix = 3.4445 * matrix + multiply(-4.7750 * gram + multiply(2.0315 * gram, gram), matrix)
    return matrix.mT if transpose else matrix


def orthogonalize(update: Tensor, steps: int = 5) -> Tensor:
    matrix = update.reshape(update.shape[0], -1).float()
    return _newton_schulz(matrix, steps).reshape_as(update).to(update.dtype)


def _orthogonalize_batch(updates: Tensor, steps: int) -> Tensor:
    return _newton_schulz(updates.bfloat16(), steps, batched=True)


def _is_future(name: str) -> bool:
    return any(part.startswith("fh_") for part in name.split("."))


def _is_qkv(name: str) -> bool:
    return name == "qkv.weight" or name.endswith((".qkv.weight", "in_proj_weight"))


def select(model: nn.Module, min_dim: int = 64) -> list[tuple[str, nn.Parameter, int]]:
    """Select hidden linear weights and identify packed attention projections."""
    output_weights = set()
    for module in model.modules():
        if isinstance(module, nn.Sequential):
            last = next((layer for layer in reversed(module) if isinstance(layer, nn.Linear)), None)
            if last is not None:
                output_weights.add(last.weight)
    selected = []
    seen = set()
    for name, module in model.named_modules():
        if _is_future(name) or name.endswith("_v29"):
            continue
        if isinstance(module, nn.MultiheadAttention):
            param, leaf = module.in_proj_weight, "in_proj_weight"
        elif isinstance(module, nn.Linear):
            param, leaf = module.weight, "weight"
        else:
            continue
        full_name = f"{name}.{leaf}" if name else leaf
        output = name.rsplit(".", 1)[-1] in {"head", "output"} or name.endswith("_head")
        if (param is not None and param.requires_grad and param not in output_weights and param not in seen
                and min(param.shape) >= min_dim and not output):
            selected.append((full_name, param, 3 if _is_qkv(full_name) else 1))
            seen.add(param)
    return selected


class Muon(Optimizer):
    def __init__(self, params: Iterable[nn.Parameter | tuple[str, nn.Parameter] | tuple[str, nn.Parameter, int]],
                 lr: float = 0.014, momentum: float = 0.95, weight_decay: float = 0.0, ns_steps: int = 5,
                 *, nesterov: bool = True, rms: float = 0.2, qkv_split_names: Iterable[str] | None = None) -> None:
        if lr <= 0 or not 0 <= momentum < 1 or weight_decay < 0 or ns_steps < 1 or rms <= 0:
            raise ValueError("Invalid Muon settings")
        explicit = set(qkv_split_names or ())
        parameters, names, splits = [], set(), {}
        for item in params:
            name, param, *split = item if isinstance(item, tuple) else ("", item)
            if param.ndim < 2:
                raise ValueError("Muon requires parameters with at least two dimensions")
            chunks = 3 if name in explicit or _is_qkv(name) else (split[0] if split else 1)
            if chunks not in (1, 3) or (chunks == 3 and (param.ndim != 2 or param.shape[0] % 3)):
                raise ValueError(f"QKV projection must have three equal matrix blocks: {name}")
            if name:
                names.add(name)
            parameters.append(param)
            splits[param] = chunks
        if explicit - names:
            raise ValueError("qkv_split_names must refer to parameters supplied with their names")
        super().__init__(parameters, dict(lr=lr, momentum=momentum, weight_decay=weight_decay,
                                         ns_steps=ns_steps, nesterov=nesterov, rms=rms))
        self._splits = splits

    @torch.no_grad()
    def step(self, closure: Callable[[], Tensor] | None = None, *, ok: Tensor | None = None) -> Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, momentum = group["lr"], group["momentum"]
            decay, steps = group["weight_decay"], group["ns_steps"]
            buckets = {}
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("Muon requires dense gradients")
                state = self.state[param]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(param, dtype=torch.float32)
                buffer = state["momentum_buffer"]
                grad = torch.nan_to_num(grad.float(), nan=0.0, posinf=0.0, neginf=0.0)
                amount = 1 - momentum if ok is None else ok.to(buffer) * (1 - momentum)
                buffer.lerp_(grad, amount)
                update = grad.lerp(buffer, momentum) if group["nesterov"] else buffer
                chunks = self._splits.get(param, 1)
                blocks = update.reshape(chunks, param.shape[0] // chunks, -1)
                key = (param.device, *blocks.shape[-2:])
                buckets.setdefault(key, []).append((param, blocks))
            for (device, rows, cols), bucket in buckets.items():
                scale = -lr * group["rms"] * max(rows, cols) ** 0.5
                if group.get("legacy_small_body"):
                    scale = -lr * max(1.0, rows / cols) ** 0.5
                active = 1.0 if ok is None else ok.to(device=device, dtype=torch.float32)
                if device.type == "cuda":
                    directions = _orthogonalize_batch(torch.cat([blocks for _, blocks in bucket]), steps)
                    directions = directions.split([len(blocks) for _, blocks in bucket])
                elif group.get("legacy_small_body"):
                    directions = (torch.stack([orthogonalize(block, steps) for block in blocks])
                                  for _, blocks in bucket)
                else:
                    directions = (torch.stack([_newton_schulz(block.bfloat16(), steps) for block in blocks])
                                  for _, blocks in bucket)
                for (param, _), direction in zip(bucket, directions, strict=True):
                    if decay:
                        param.mul_(1 - lr * decay * active)
                    param.add_(direction.reshape_as(param).to(param.dtype) * (scale * active))
        return loss

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        legacy_scales = [group.get("legacy_small_body", False) for group in self.param_groups]
        super().load_state_dict(state_dict)
        for group, saved, legacy_scale in zip(self.param_groups, state_dict["param_groups"], legacy_scales, strict=True):
            group.setdefault("nesterov", self.defaults["nesterov"])
            group.setdefault("rms", self.defaults["rms"])
            if legacy_scale:
                group.setdefault("legacy_small_body", True)
            for param, key in zip(group["params"], saved["params"], strict=True):
                buffer = state_dict["state"].get(key, {}).get("momentum_buffer")
                if buffer is not None:
                    self.state[param]["momentum_buffer"] = buffer.to(device=param.device, dtype=torch.float32, copy=True)


class PartitionedOptimizer:
    """Muon and AdamW with a shared learning-rate multiplier and optional warmup."""

    def __init__(self, model: nn.Module, *, adam_lr: float = 0.003, muon_lr: float = 0.014,
                 min_dim: int | None = None, fh_lr: float | None = None, opt_warmup: int = 0,
                 momentum: float = 0.95, nesterov: bool = True, ns_steps: int = 5,
                 rms: float = 0.2, weight_decay: float = 0.0, adam_weight_decay: float = 0.01) -> None:
        if opt_warmup < 0:
            raise ValueError("opt_warmup must be nonnegative")
        hidden = select(model, 64 if min_dim is None else min_dim)
        legacy_small_body = not hidden and min_dim is None
        if legacy_small_body:
            # Keep Muon available in existing small policies with explicit hidden bodies.
            hidden = [item for item in select(model, 1)
                      if any(part.endswith("body") for part in item[0].split("."))]
        hidden_params = {param for _, param, _ in hidden}
        other, future = [], []
        for name, param in model.named_parameters():
            if param.requires_grad and param not in hidden_params:
                (future if fh_lr is not None and _is_future(name) else other).append(param)
        self.optimizers: dict[str, Optimizer] = {}
        if hidden:
            self.optimizers["muon"] = Muon(hidden, lr=muon_lr, momentum=momentum, nesterov=nesterov,
                                           ns_steps=ns_steps, rms=rms, weight_decay=weight_decay)
            if legacy_small_body:
                self.optimizers["muon"].param_groups[0]["legacy_small_body"] = True
        groups = [{"params": weights, "lr": lr, "weight_decay": decay}
                  for weights, lr, decay in ((other, adam_lr, adam_weight_decay), (future, fh_lr, 0.0)) if weights]
        if groups:
            fused = all(param.is_cuda for param in other + future)
            self.optimizers["adamw"] = AdamW(groups, lr=adam_lr, weight_decay=adam_weight_decay,
                                             fused=True if fused else None)
        if not self.optimizers:
            raise ValueError("No trainable parameters")
        self._model = model
        self.opt_warmup = opt_warmup
        self._warmup_step = 0
        self._lr_scale = 1.0
        for group in self._groups():
            group.setdefault("initial_lr", group["lr"])

    def _groups(self):
        for optimizer in self.optimizers.values():
            yield from optimizer.param_groups

    def set_lr_scale(self, scale: float) -> None:
        if scale < 0:
            raise ValueError("Learning-rate scale must be nonnegative")
        self._lr_scale = scale
        for group in self._groups():
            group["lr"] = group["initial_lr"] * scale

    def zero_grad(self, set_to_none: bool = True) -> None:
        for optimizer in self.optimizers.values():
            optimizer.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        if self._warmup_step < self.opt_warmup:
            self._warmup_step += 1
            warmup_scale = 0.1 + 0.9 * self._warmup_step / self.opt_warmup
            for group in self._groups():
                group["lr"] = group["initial_lr"] * self._lr_scale * warmup_scale
        for optimizer in self.optimizers.values():
            optimizer.step()

    def state_dict(self) -> dict[str, Any]:
        state = {name: optimizer.state_dict() for name, optimizer in self.optimizers.items()}
        if self.opt_warmup or self._lr_scale != 1:
            state["lr_schedule"] = dict(step=self._warmup_step, scale=self._lr_scale)
        return state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        partition_names = state.keys() - {"lr_schedule"}
        saved_groups = [group for name in partition_names for group in state[name]["param_groups"]]
        legacy = saved_groups and any("initial_lr" not in group or group.get("legacy_partition")
                                      for group in saved_groups)
        optimizers = self._legacy_partitions() if legacy else self.optimizers
        if partition_names != optimizers.keys():
            raise ValueError("Optimizer partitions do not match")
        for name, optimizer in optimizers.items():
            optimizer.load_state_dict(state[name])
        self.optimizers = optimizers
        for group in self._groups():
            group.setdefault("initial_lr", group["lr"])
            if legacy:
                group["legacy_partition"] = True
        schedule = state.get("lr_schedule", {})
        self._warmup_step = schedule.get("step", 0)
        self._lr_scale = schedule.get("scale", 1.0)

    def _legacy_partitions(self) -> dict[str, Optimizer]:
        # Older checkpoints store positional optimizer IDs. Recreate their
        # parameter order so saved moments stay with the correct weights.
        hidden, other = [], []
        for name, module in self._model.named_modules():
            is_body = isinstance(module, nn.Linear) and any(part.endswith("body") for part in name.split("."))
            for param in module.parameters(recurse=False):
                if param.requires_grad:
                    (hidden if is_body and param.ndim >= 2 else other).append(param)
        optimizers: dict[str, Optimizer] = {}
        if hidden:
            optimizers["muon"] = Muon(hidden)
            optimizers["muon"].param_groups[0]["legacy_small_body"] = True
        if other:
            optimizers["adamw"] = AdamW(other, fused=True if all(p.is_cuda for p in other) else None)
        return optimizers
