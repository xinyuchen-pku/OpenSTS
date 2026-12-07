"""Ordered time-by-actor rollouts and return estimators shared by both learners."""

from dataclasses import dataclass, replace
from typing import Sequence

import torch
from torch import Tensor

from ..env.base import TensorObservation


@dataclass(frozen=True, slots=True)
class TrajectoryBatch:
    obs: TensorObservation
    next_obs: TensorObservation
    actions: Tensor
    rewards: Tensor
    terminated: Tensor
    truncated: Tensor
    behavior_logp: Tensor
    policy_version: Tensor
    values: Tensor
    next_values: Tensor
    valid: Tensor
    t_collect: float = 0.0

    def __post_init__(self) -> None:
        shape = self.actions.shape
        if self.actions.ndim != 2 or self.actions.numel() == 0:
            raise ValueError("Trajectory must have nonempty [time, actor] axes")
        scalars = (self.rewards, self.terminated, self.truncated, self.behavior_logp,
                   self.policy_version, self.values, self.next_values, self.valid)
        if any(x.shape != shape for x in scalars) or any(
            x.shape[:2] != shape for x in (*self.obs.as_tuple(), *self.next_obs.as_tuple())
        ):
            raise ValueError("Trajectory fields must share time and actor dimensions")
        if self.actions.dtype != torch.long or self.policy_version.dtype != torch.long or any(
            x.dtype != torch.bool for x in (self.terminated, self.truncated, self.valid)
        ):
            raise ValueError("Expected int64 actions and versions, and boolean flags")
        if self.t_collect < 0:
            raise ValueError("Collection time cannot be negative")

    def to(self, device: torch.device | str) -> "TrajectoryBatch":
        names = ("obs", "next_obs", "actions", "rewards", "terminated", "truncated", "behavior_logp",
                 "policy_version", "values", "next_values", "valid")
        return replace(self, **{name: getattr(self, name).to(device) for name in names})

    def acceptance(self, current_version: int, max_lag: int | None) -> tuple[Tensor, Tensor]:
        if max_lag is not None and max_lag < 0:
            raise ValueError("Policy lag limit must be nonnegative")
        lag = current_version - self.policy_version
        if (self.valid & (lag < 0)).any():
            raise ValueError("Trajectory contains a behavior policy from the future")
        accepted = self.valid if max_lag is None else self.valid & (lag <= max_lag)
        return accepted, lag

    @staticmethod
    def flatten(obs: TensorObservation) -> TensorObservation:
        return TensorObservation(*(x.flatten(0, 1) for x in obs.as_tuple()))


@dataclass(frozen=True, slots=True)
class RolloutStep:
    obs: TensorObservation
    next_obs: TensorObservation
    actions: Tensor
    rewards: Tensor
    terminated: Tensor
    truncated: Tensor
    behavior_logp: Tensor
    policy_version: Tensor
    values: Tensor
    next_values: Tensor
    valid: Tensor


class RolloutBuffer:
    """Copy time slices as they arrive so vector storage can be reused safely."""

    def __init__(self) -> None:
        self._steps: list[RolloutStep] = []

    def append(self, step: RolloutStep) -> None:
        fields = RolloutStep.__dataclass_fields__
        self._steps.append(RolloutStep(*(getattr(step, name).clone() for name in fields)))

    def batch(self, t_collect: float = 0.0) -> TrajectoryBatch:
        if not self._steps:
            raise ValueError("No rollout steps to batch")
        batch = TrajectoryBatch(
            TensorObservation.stack([step.obs for step in self._steps]),
            TensorObservation.stack([step.next_obs for step in self._steps]),
            *(_stack(self._steps, name) for name in tuple(RolloutStep.__dataclass_fields__)[2:]),
            t_collect=t_collect,
        )
        self._steps.clear()
        return batch


def _stack(steps: Sequence[RolloutStep], name: str) -> Tensor:
    return torch.stack([getattr(step, name) for step in steps])


def _trace_masks(batch: TrajectoryBatch, accepted: Tensor) -> tuple[Tensor, Tensor]:
    discount_mask = accepted & ~batch.terminated
    following = torch.cat((accepted[1:], torch.zeros_like(accepted[:1])), dim=0)
    return discount_mask, discount_mask & ~batch.truncated & following


def generalized_advantage(batch: TrajectoryBatch, accepted: Tensor, gamma: float = 0.99,
                          gae_lambda: float = 0.95) -> tuple[Tensor, Tensor]:
    bootstrap, continue_trace = _trace_masks(batch, accepted)
    delta = torch.where(accepted, batch.rewards + gamma * torch.where(bootstrap, batch.next_values, 0) - batch.values, 0)
    advantages = torch.zeros_like(delta)
    trace = torch.zeros_like(delta[0])
    for t in range(len(delta) - 1, -1, -1):
        trace = delta[t] + gamma * gae_lambda * torch.where(continue_trace[t], trace, 0)
        advantages[t] = trace
    return advantages + batch.values, advantages


def vtrace_targets(batch: TrajectoryBatch, current_logp: Tensor, values: Tensor, next_values: Tensor,
                   accepted: Tensor, *, gamma: float = 0.99, rho_clip: float = 1.0,
                   c_clip: float = 1.0, pg_rho_clip: float = 1.0) -> tuple[Tensor, Tensor]:
    if not 0 < c_clip <= rho_clip or pg_rho_clip <= 0:
        raise ValueError("V-trace requires positive clipping bounds and c_clip <= rho_clip")
    mask, continue_trace = _trace_masks(batch, accepted)
    ratio = torch.where(accepted, current_logp - batch.behavior_logp, 0).clamp(-60, 60).exp()
    bootstrapped = torch.where(mask, next_values, 0)
    delta = torch.where(accepted, ratio.clamp(max=rho_clip) * (batch.rewards + gamma * bootstrapped - values), 0)
    targets = torch.zeros_like(values)
    policy_advantage = torch.zeros_like(values)
    correction = torch.zeros_like(values[0])
    for t in range(len(values) - 1, -1, -1):
        future_correction = torch.where(continue_trace[t], correction, 0)
        policy_advantage[t] = torch.where(accepted[t], ratio[t].clamp(max=pg_rho_clip) * (
            batch.rewards[t] + gamma * (bootstrapped[t] + future_correction) - values[t]), 0)
        correction = delta[t] + gamma * ratio[t].clamp(max=c_clip) * future_correction
        targets[t] = values[t] + correction
    return targets, policy_advantage
