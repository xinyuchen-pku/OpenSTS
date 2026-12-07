"""Supervised warm-start training on legal expert decisions."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.optim import AdamW

from ..env.base import TensorObservation
from ..models.entity_net import EntityActorCritic


@dataclass(frozen=True, slots=True)
class BehaviorCloningMetrics:
    loss: float
    policy_loss: float
    value_loss: float
    legal_accuracy: float


class BehaviorCloningLearner:
    def __init__(self, model: EntityActorCritic, *, learning_rate: float = 1e-3,
                 value_coef: float = 0.0, device: torch.device | str = "cpu") -> None:
        if (not math.isfinite(learning_rate) or learning_rate <= 0
                or not math.isfinite(value_coef) or value_coef < 0):
            raise ValueError("Learning rate must be positive and value_coef must be nonnegative")
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.value_coef = value_coef
        self.optimizer = AdamW(model.parameters(), lr=learning_rate)

    def update(self, obs: TensorObservation, actions: Tensor, *,
               value_targets: Tensor | None = None) -> BehaviorCloningMetrics:
        obs, actions = obs.to(self.device), actions.to(self.device)
        legal = obs.legal_mask
        if (actions.dtype != torch.long or actions.shape != legal.shape[:-1] or actions.numel() == 0
                or ((actions < 0) | (actions >= legal.shape[-1])).any()
                or not legal.gather(-1, actions.unsqueeze(-1)).all()):
            raise ValueError("Provide one legal integer expert action per observation")
        if self.value_coef and value_targets is None:
            raise ValueError("Provide value targets when value regression is enabled")
        if value_targets is not None and (value_targets.shape != actions.shape or not value_targets.isfinite().all()):
            raise ValueError("Value targets must be finite and match the action batch shape")
        self.model.train()
        output = self.model(obs)
        logits = output.logits.masked_fill(~legal, -torch.inf)
        policy_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), actions.reshape(-1))
        value_loss = (F.mse_loss(output.value, value_targets.detach().to(output.value))
                      if self.value_coef and value_targets is not None else policy_loss.new_zeros(()))
        loss = policy_loss + self.value_coef * value_loss
        accuracy = (logits.argmax(dim=-1) == actions).float().mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        return BehaviorCloningMetrics(float(loss.detach()), float(policy_loss.detach()),
                                      float(value_loss.detach()), float(accuracy))
