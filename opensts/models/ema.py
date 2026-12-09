"""Exponential moving averages with explicit weight selection."""

from contextlib import contextmanager
from typing import Any, Iterator, Mapping

import torch
from torch import Tensor, nn


class ExponentialMovingAverage:
    def __init__(self, model: nn.Module, decay: float = 0.95) -> None:
        if not 0 <= decay < 1:
            raise ValueError("EMA decay must be in [0, 1)")
        self.decay = decay
        self.updates = 0
        self._active = False
        self.shadow = {name: value.detach().clone() for name, value in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        if self._active:
            raise RuntimeError("Restore raw weights before updating EMA")
        current = model.state_dict()
        if current.keys() != self.shadow.keys():
            raise ValueError("EMA weights do not match the model")
        shadows, values = [], []
        weight = 1 - self.decay
        for name, value in current.items():
            shadow = self.shadow[name]
            if shadow.is_floating_point():
                shadows.append(shadow)
                values.append(value)
            elif shadow.is_complex():
                shadow.lerp_(value, weight)
            else:
                shadow.copy_(value)
        if shadows:
            torch._foreach_lerp_(shadows, values, weight)
        self.updates += 1

    def state_dict(self) -> dict[str, Any]:
        return {"decay": self.decay, "updates": self.updates,
                "shadow": {name: value.clone() for name, value in self.shadow.items()}}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        decay, updates, weights = float(state["decay"]), int(state["updates"]), state["shadow"]
        if self._active or not 0 <= decay < 1 or updates < 0 or weights.keys() != self.shadow.keys():
            raise ValueError("Incompatible EMA state")
        if any(weights[name].shape != value.shape for name, value in self.shadow.items()):
            raise ValueError("EMA weight shape mismatch")
        self.shadow = {name: weights[name].detach().to(value).clone() for name, value in self.shadow.items()}
        self.decay, self.updates = decay, updates

    @contextmanager
    def average_parameters(self, model: nn.Module) -> Iterator[nn.Module]:
        if self._active:
            raise RuntimeError("EMA weight contexts cannot be nested")
        raw: dict[str, Tensor] = {name: value.detach().clone() for name, value in model.state_dict().items()}
        self._active = True
        try:
            model.load_state_dict(self.shadow)
            yield model
        finally:
            model.load_state_dict(raw)
            self._active = False
