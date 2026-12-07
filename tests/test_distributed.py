"""Exercise actual DDP updates without requiring CUDA or multiple GPUs."""

from datetime import timedelta
import os
import socket
import sys

import pytest
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from opensts.algos.masked_ppo import MaskedPPOTrainer, PPOConfig
from opensts.algos.vtrace_impala import VTraceLearner
from opensts.cli import sandbox_model
from test_learning import _rollout


def _worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=10))
    try:
        with pytest.raises(ValueError, match="DistributedDataParallel"):
            MaskedPPOTrainer(sandbox_model())
        model = DistributedDataParallel(sandbox_model())
        ppo = MaskedPPOTrainer(model, PPOConfig(minibatch_size=5, epochs=2, target_kl=None))
        batch = _rollout(model.module)
        assert ppo.update(batch).optimizer_steps == 4
        trace = VTraceLearner(model)
        assert trace.update(batch).optimizer_steps == 1
        for parameter in model.parameters():
            expected = parameter.detach().clone()
            dist.broadcast(expected, 0)
            torch.testing.assert_close(expected, parameter)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="PyTorch was built without Gloo")
def test_two_rank_learner(tmp_path):
    with socket.socket() as server, socket.socket() as client:
        try:
            server.bind(("127.0.0.1", 0))
            server.listen(1)
            client.settimeout(1.0)
            client.connect(server.getsockname())
        except OSError:
            pytest.skip("Local sandbox does not permit loopback sockets needed by Gloo")
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)
