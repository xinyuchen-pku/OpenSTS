"""Momentum orthogonalization for hidden matrices, with AdamW for other weights."""

from collections.abc import Callable, Iterable, Mapping
from typing import Any

import torch
from torch import Tensor, nn
from torch.optim import AdamW, Optimizer


def orthogonalize(update: Tensor, steps: int = 5) -> Tensor:
    matrix = update.reshape(update.shape[0], -1).float()
    transpose = matrix.shape[0] > matrix.shape[1]
    if transpose:
        matrix = matrix.T
    matrix = matrix / matrix.norm().clamp_min(1e-7)
    for _ in range(steps):
        gram = matrix @ matrix.T
        matrix = 3.4445 * matrix + (-4.7750 * gram + 2.0315 * (gram @ gram)) @ matrix
    return (matrix.T if transpose else matrix).reshape_as(update).to(update.dtype)


class Muon(Optimizer):
    def __init__(self, params: Iterable[nn.Parameter], lr: float = 0.014, momentum: float = 0.9,
                 weight_decay: float = 0.01, ns_steps: int = 5) -> None:
        if lr <= 0 or not 0 <= momentum < 1 or weight_decay < 0 or ns_steps < 1:
            raise ValueError("Invalid Muon settings")
        parameters = list(params)
        if any(p.ndim < 2 for p in parameters):
            raise ValueError("Muon requires parameters with at least two dimensions")
        super().__init__(parameters, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, momentum = group["lr"], group["momentum"]
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("Muon requires dense gradients")
                state = self.state[param]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(param)
                buffer = state["momentum_buffer"]
                buffer.lerp_(grad, 1 - momentum)
                update = orthogonalize(grad.lerp(buffer, momentum), group["ns_steps"])
                rows = param.shape[0]
                scale = max(1.0, rows / (param.numel() // rows)) ** 0.5
                param.mul_(1 - lr * group["weight_decay"]).add_(update, alpha=-lr * scale)
        return loss


class PartitionedOptimizer:
    """Two disjoint optimizers with one training and serialization interface."""

    def __init__(self, model: nn.Module, *, adam_lr: float = 0.003, muon_lr: float = 0.014) -> None:
        hidden, other = [], []
        for module_name, module in model.named_modules():
            for param in module.parameters(recurse=False):
                if not param.requires_grad:
                    continue
                eligible = (isinstance(module, nn.Linear) and param.ndim >= 2
                            and any(part.endswith("body") for part in module_name.split(".")))
                (hidden if eligible else other).append(param)
        self.optimizers: dict[str, Optimizer] = {}
        if hidden:
            self.optimizers["muon"] = Muon(hidden, lr=muon_lr)
        if other:
            self.optimizers["adamw"] = AdamW(other, lr=adam_lr)
        if not self.optimizers:
            raise ValueError("No trainable parameters")

    def zero_grad(self, set_to_none: bool = True) -> None:
        for optimizer in self.optimizers.values():
            optimizer.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for optimizer in self.optimizers.values():
            optimizer.step()

    def state_dict(self) -> dict[str, Any]:
        return {name: optimizer.state_dict() for name, optimizer in self.optimizers.items()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.keys() != self.optimizers.keys():
            raise ValueError("Optimizer partitions do not match")
        for name, optimizer in self.optimizers.items():
            optimizer.load_state_dict(state[name])
