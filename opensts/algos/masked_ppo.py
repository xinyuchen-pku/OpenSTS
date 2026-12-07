"""Masked PPO with explicit execution layout and measured learner phases."""

from dataclasses import dataclass
import math
from time import perf_counter
from typing import Literal

import torch
import torch.distributed as dist
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW

from ..models.ema import ExponentialMovingAverage
from ..models.entity_net import EntityActorCritic
from .muon import PartitionedOptimizer
from .teacher_replay import TeacherReplayBuffer, gradient_norm, preference_loss, teacher_observations
from .trajectory import TrajectoryBatch, generalized_advantage


@dataclass(frozen=True, slots=True)
class PPOConfig:
    optimizer: Literal["muon", "adamw"] = "muon"
    learning_rate: float = 0.003
    muon_lr: float = 0.014
    epochs: int = 4
    minibatch_size: int = 128
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.025
    max_grad_norm: float = 1.0
    target_kl: float | None = 0.04
    max_lag: int | None = 0
    ema_decay: float = 0.90
    bf16: bool = False
    teacher_loss: Literal["pairwise", "kl"] = "pairwise"

    def __post_init__(self) -> None:
        if (self.optimizer not in ("muon", "adamw") or min(self.learning_rate, self.muon_lr, self.max_grad_norm) <= 0
                or min(self.epochs, self.minibatch_size) < 1 or not 0 <= self.gamma <= 1
                or not 0 <= self.gae_lambda <= 1 or not 0 < self.clip_ratio < 1
                or min(self.value_coef, self.entropy_coef) < 0
                or (self.target_kl is not None and self.target_kl <= 0)
                or (self.max_lag is not None and self.max_lag < 0)
                or self.teacher_loss not in ("pairwise", "kl")):
            raise ValueError("Invalid learner configuration")


@dataclass(frozen=True, slots=True)
class LearnerMetrics:
    t_collect: float
    t_prep: float
    t_learn: float
    accepted_sps: float
    accepted_rows: int
    stale_rows: int
    mean_lag: float
    max_lag: int
    optimizer_steps: int
    grad_norm: float
    ppo_grad_norm: float
    teacher_grad_norm: float
    teacher_rows: int
    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float
    early_stop: bool
    policy_version: int


class _Learner:
    def __init__(self, model: EntityActorCritic | DistributedDataParallel, config: PPOConfig,
                 device: str | torch.device = "cpu") -> None:
        self.device = torch.device(device)
        self.distributed = isinstance(model, DistributedDataParallel)
        self.process_group = model.process_group if isinstance(model, DistributedDataParallel) else None
        if dist.is_initialized() and dist.get_world_size(self.process_group) > 1 and not self.distributed:
            raise ValueError("For multi-device training, pass a DistributedDataParallel-wrapped model")
        if self.distributed:
            if not dist.is_initialized() or dist.get_world_size(self.process_group) < 2:
                raise ValueError("Use the plain model on one device. DDP requires multiple ranks.")
            if any(p.device != self.device for p in model.parameters()):
                raise ValueError("Move the model to the explicit local device before wrapping it in DDP")
            self.model = model
            self.raw_model = model.module
        else:
            self.model = self.raw_model = model.to(self.device)
        if config.bf16 and (self.device.type not in ("cpu", "cuda") or
                            (self.device.type == "cuda" and not torch.cuda.is_bf16_supported())):
            raise ValueError("bf16 requires a supported CPU or CUDA device")
        self.config = config
        self.optimizer = (PartitionedOptimizer(self.raw_model, adam_lr=config.learning_rate, muon_lr=config.muon_lr)
                          if config.optimizer == "muon" else AdamW(self.raw_model.parameters(), lr=config.learning_rate))
        self.ema = ExponentialMovingAverage(self.raw_model, config.ema_decay)
        self.policy_version = 0
        self.optimizer_steps = 0

    def _now(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()
        return perf_counter()

    def _prepare(self, batch: TrajectoryBatch) -> tuple[TrajectoryBatch, Tensor, Tensor, Tensor]:
        batch = batch.to(self.device)
        accepted, lag = batch.acceptance(self.policy_version, self.config.max_lag)
        keep = accepted.flatten().nonzero().flatten()
        if self.distributed:
            count = accepted.sum()
            counts = [torch.empty_like(count) for _ in range(dist.get_world_size(self.process_group))]
            dist.all_gather(counts, count, group=self.process_group)
            if any(int(row_count) != keep.numel() for row_count in counts):
                raise ValueError("DDP requires equal accepted rows per rank to match optimizer steps")
        actions = batch.actions[accepted]
        legal = batch.obs.legal_mask[accepted]
        valid_data = ((actions < 0) | (actions >= legal.shape[-1])).any()
        safe = actions.clamp(0, legal.shape[-1] - 1)
        valid_data |= ~legal.gather(-1, safe[:, None]).all()
        valid_data |= ~torch.isfinite(batch.behavior_logp[accepted]).all()
        if self.distributed:
            dist.all_reduce(valid_data, op=dist.ReduceOp.MAX, group=self.process_group)
        if valid_data:
            raise ValueError("Accepted trajectory rows need legal actions and finite behavior log probabilities")
        return batch, accepted, lag, keep

    def _backward(self, loss: Tensor) -> float:
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm,
                                                   error_if_nonfinite=True))
        self.optimizer.step()
        self.ema.update(self.raw_model)
        self.optimizer_steps += 1
        return norm

    def _metrics(self, batch: TrajectoryBatch, accepted: Tensor, lag: Tensor, t_prep: float, t_learn: float,
                 *, updates: int = 0, grad: float = 0, ppo_grad: float = 0, teacher_grad: float = 0,
                 teacher_rows: int = 0, policy: float = 0, value: float = 0, entropy: float = 0,
                 kl: float = 0, early_stop: bool = False) -> LearnerMetrics:
        self.policy_version += int(updates > 0)
        rows = int(accepted.sum())
        lags = lag[batch.valid]
        elapsed = batch.t_collect + t_prep + t_learn
        return LearnerMetrics(batch.t_collect, t_prep, t_learn, rows / max(elapsed, 1e-9), rows,
                              int((batch.valid & ~accepted).sum()), float(lags.float().mean()) if lags.numel() else 0,
                              int(lags.max()) if lags.numel() else 0, self.optimizer_steps, grad, ppo_grad,
                              teacher_grad, teacher_rows, policy, value, entropy, kl, early_stop, self.policy_version)


class MaskedPPOTrainer(_Learner):
    def __init__(self, model: EntityActorCritic | DistributedDataParallel, config: PPOConfig | None = None,
                 *, device: str | torch.device = "cpu", teacher: TeacherReplayBuffer | None = None) -> None:
        super().__init__(model, config or PPOConfig(), device)
        if self.distributed and teacher is not None:
            raise ValueError("Teacher loss gradient attribution is supported on a single learner device")
        self.teacher = teacher

    def update(self, batch: TrajectoryBatch) -> LearnerMetrics:
        start = self._now()
        cfg = self.config
        batch, accepted, lag, keep = self._prepare(batch)
        if not keep.numel():
            return self._metrics(batch, accepted, lag, self._now() - start, 0)
        with torch.no_grad():
            targets, advantages = generalized_advantage(batch, accepted, cfg.gamma, cfg.gae_lambda)
            advantages = advantages.flatten()[keep]
            if advantages.numel() > 1:
                advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-5)
        obs = batch.flatten(batch.obs)
        actions = batch.actions.flatten()
        behavior_logp = batch.behavior_logp.flatten()
        targets = targets.flatten()
        prepared = self._now()
        self.model.train()
        totals = [0.0] * 7
        updates = teacher_rows = teacher_updates = 0
        early_stop = False
        last_kl = 0.0
        for _ in range(cfg.epochs):
            perm = torch.randperm(keep.numel(), device=self.device)
            for order in perm.split(cfg.minibatch_size):
                indices = keep[order]
                sub = obs[indices]
                self.optimizer.zero_grad()
                with torch.autocast(self.device.type, enabled=cfg.bf16, dtype=torch.bfloat16):
                    output = self.model(sub)
                dist_policy = output.distribution()
                log_ratio = (dist_policy.log_prob(actions[indices]) - behavior_logp[indices]).clamp(-60, 60)
                ratio = log_ratio.exp()
                kl = ((ratio - 1) - log_ratio).mean().detach()
                if self.distributed:
                    dist.all_reduce(kl, group=self.process_group)
                    kl /= dist.get_world_size(self.process_group)
                last_kl = float(kl)
                if cfg.target_kl is not None and last_kl > cfg.target_kl:
                    # Finish the DDP reducer iteration before leaving this forward.
                    if self.distributed:
                        (output.logits[sub.legal_mask].sum() * 0 + output.value.sum() * 0).backward()
                    early_stop = True
                    break
                adv = advantages[order]
                policy = -torch.minimum(ratio * adv, ratio.clamp(1 - cfg.clip_ratio, 1 + cfg.clip_ratio) * adv).mean()
                value = (output.value - targets[indices]).square().mean()
                entropy = dist_policy.entropy().mean()
                loss = policy + cfg.value_coef * value - cfg.entropy_coef * entropy
                ppo_norm = teacher_norm = 0.0
                records = self.teacher.sample(len(order)) if self.teacher is not None else []
                if records and self.teacher is not None:
                    labels = teacher_observations(records, sub)
                    teacher = preference_loss(self.model(labels).logits, records, cfg.teacher_loss)
                    params = tuple(p for p in self.model.parameters() if p.requires_grad)
                    fraction = self.teacher.mix_ratio
                    ppo_norm = gradient_norm((1 - fraction) * loss, params)
                    teacher_norm = gradient_norm(fraction * teacher, params)
                    loss = (1 - fraction) * loss + fraction * teacher
                    teacher_rows += len(records)
                    teacher_updates += 1
                grad = self._backward(loss)
                totals = [a + b for a, b in zip(totals, (grad, ppo_norm if records else grad, teacher_norm,
                                                        float(policy.detach()), float(value.detach()),
                                                        float(entropy.detach()), last_kl), strict=True)]
                updates += 1
            if early_stop:
                break
        grad, ppo_grad, _, policy, value, entropy, kl = (total / max(updates, 1) for total in totals)
        return self._metrics(batch, accepted, lag, prepared - start, self._now() - prepared,
                             updates=updates, grad=grad, ppo_grad=ppo_grad, teacher_grad=totals[2] / max(teacher_updates, 1),
                             teacher_rows=teacher_rows, policy=policy, value=value, entropy=entropy,
                             kl=last_kl if early_stop else kl, early_stop=early_stop)
