"""IMPALA-style learner for time-ordered, potentially lagged actor batches."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch.nn.parallel import DistributedDataParallel

from ..models.entity_net import EntityActorCritic
from .masked_ppo import LearnerMetrics, PPOConfig, _Learner
from .trajectory import TrajectoryBatch, vtrace_targets


@dataclass(frozen=True, slots=True)
class VTraceConfig(PPOConfig):
    optimizer: Literal["muon", "adamw"] = "adamw"
    learning_rate: float = 0.003
    max_lag: int | None = 32
    rho_clip: float = 1.0
    c_clip: float = 1.0
    pg_rho_clip: float = 1.0

    def __post_init__(self) -> None:
        PPOConfig.__post_init__(self)
        if not 0 < self.c_clip <= self.rho_clip or self.pg_rho_clip <= 0:
            raise ValueError("Invalid V-trace clipping bounds")


class VTraceLearner(_Learner):
    def __init__(self, model: EntityActorCritic | DistributedDataParallel, config: VTraceConfig | None = None,
                 *, device: str | torch.device = "cpu") -> None:
        self.trace_config = config or VTraceConfig()
        super().__init__(model, self.trace_config, device)

    def update(self, batch: TrajectoryBatch) -> LearnerMetrics:
        start = self._now()
        cfg = self.trace_config
        batch, accepted, lag, keep = self._prepare(batch)
        if not keep.numel():
            return self._metrics(batch, accepted, lag, self._now() - start, 0)
        current = batch.flatten(batch.obs)[keep]
        following = batch.flatten(batch.next_obs)[keep]
        self.model.train()
        prepared = self._now()
        self.optimizer.zero_grad()
        with torch.autocast(self.device.type, enabled=cfg.bf16, dtype=torch.bfloat16):
            with torch.no_grad():
                bootstrap = self.raw_model(following).value
            output = self.model(current)
        policy_dist = output.distribution()
        logp = policy_dist.log_prob(batch.actions[accepted])
        with torch.no_grad():
            latest_logp = torch.zeros_like(batch.behavior_logp)
            values = torch.zeros_like(batch.values)
            next_values = torch.zeros_like(batch.next_values)
            latest_logp[accepted], values[accepted], next_values[accepted] = logp, output.value, bootstrap
            targets, advantages = vtrace_targets(batch, latest_logp, values, next_values, accepted, gamma=cfg.gamma,
                                                 rho_clip=cfg.rho_clip, c_clip=cfg.c_clip, pg_rho_clip=cfg.pg_rho_clip)
        policy = -(logp * advantages[accepted]).mean()
        value = (output.value - targets[accepted]).square().mean()
        entropy = policy_dist.entropy().mean()
        norm = self._backward(policy + cfg.value_coef * value - cfg.entropy_coef * entropy)
        log_ratio = (logp.detach() - batch.behavior_logp[accepted]).clamp(-60, 60)
        kl = float((log_ratio.exp() - 1 - log_ratio).mean())
        return self._metrics(batch, accepted, lag, prepared - start, self._now() - prepared,
                             updates=1, grad=norm, policy=float(policy.detach()), value=float(value.detach()),
                             entropy=float(entropy.detach()), kl=kl)
