"""Backend interface and reusable batched observation storage."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor

from .types import BackendCapabilities, Observation, ReplaySpec, SeedConfig, StateSnapshot, StepResult


class EnvBackend(ABC):
    @abstractmethod
    def reset(self, seeds: SeedConfig) -> Observation: ...

    @abstractmethod
    def step(self, action: int) -> StepResult: ...

    @abstractmethod
    def observe(self) -> Observation: ...

    @property
    @abstractmethod
    def capabilities(self) -> BackendCapabilities: ...

    def checkpoint(self) -> StateSnapshot:
        raise NotImplementedError("Backend does not support checkpointing")

    def rewind(self, snapshot: StateSnapshot) -> Observation:
        raise NotImplementedError("Backend does not support rewind")

    def replay(self, spec: ReplaySpec) -> Observation:
        if not self.capabilities.replay:
            raise NotImplementedError("Backend does not support replay")
        obs = self.rewind(spec.snapshot)
        if spec.hidden_seed is not None:
            self.reseed(spec.hidden_seed)
            obs = self.observe()
        for action in spec.actions:
            obs = self.step(action).obs
        return obs

    def reseed(self, hidden_seed: int) -> None:
        raise NotImplementedError("Backend does not support hidden-state reseeding")

    def resource_dominance(self) -> tuple[object, tuple[float, ...]] | None:
        """Return a comparable state key and monotone resources if supported."""
        return None

    def close(self) -> None:
        """Release backend resources, if any."""

    def __enter__(self) -> "EnvBackend":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


@dataclass(frozen=True, slots=True)
class TensorObservation:
    entities: Tensor
    candidates: Tensor
    legal_mask: Tensor
    context: Tensor
    private: Tensor
    macro_mask: Tensor
    step_id: Tensor

    def as_tuple(self) -> tuple[Tensor, ...]:
        return tuple(getattr(self, field.name) for field in fields(self))

    def __getitem__(self, index: Any) -> "TensorObservation":
        return TensorObservation(*(value[index] for value in self.as_tuple()))

    def clone(self) -> "TensorObservation":
        return TensorObservation(*(value.clone() for value in self.as_tuple()))

    def to(self, device: torch.device | str) -> "TensorObservation":
        return TensorObservation(*(value.to(device) for value in self.as_tuple()))

    @classmethod
    def stack(cls, items: Sequence["TensorObservation"]) -> "TensorObservation":
        return cls(*(torch.stack(values) for values in zip(*(item.as_tuple() for item in items), strict=True)))


def tensor_observation(obs: Observation) -> TensorObservation:
    """Make a writable, single-row tensor batch from an observation of any size."""
    values = (obs.entities, obs.candidates, obs.legal_mask, obs.context,
              obs.private if obs.private is not None else np.empty(0, np.float32))
    tensors = tuple(torch.from_numpy(value.copy()).unsqueeze(0) for value in values)
    return TensorObservation(*tensors, torch.tensor([obs.macro_mask]), torch.from_numpy(np.array([obs.step_id], dtype=np.uint64).view(np.int64)))


class OpenSTSVecEnv:
    """Synchronous vector env. CPU tensor views alias storage until the next write.

    Supply capacities for backends with varying row counts. Feature widths stay
    fixed. Episode reset is explicit so callers can bootstrap truncations correctly.
    """

    def __init__(self, backends: Sequence[EnvBackend], *, max_entities: int | None = None,
                 max_candidates: int | None = None, private_features: int | None = None) -> None:
        if not backends:
            raise ValueError("At least one backend is required")
        self.backends = tuple(backends)
        self.capacities = (max_entities, max_candidates, private_features)
        self._storage: tuple[np.ndarray, ...] | None = None

    def reset(self, seeds: Sequence[SeedConfig]) -> TensorObservation:
        if len(seeds) != len(self.backends):
            raise ValueError("Provide one seed configuration per backend")
        observations = [backend.reset(seed) for backend, seed in zip(self.backends, seeds, strict=True)]
        first = observations[0]
        entities, candidates, private = self.capacities
        n = len(self.backends)
        if self._storage is None:
            self._storage = (
                np.zeros((n, entities if entities is not None else len(first.entities), first.entities.shape[1]), np.float32),
                np.zeros((n, candidates if candidates is not None else len(first.candidates), first.candidates.shape[1]), np.float32),
                np.zeros((n, candidates if candidates is not None else len(first.candidates)), np.bool_),
                np.zeros((n, first.context.size), np.float32),
                np.zeros((n, private if private is not None else (0 if first.private is None else first.private.size)), np.float32),
                np.zeros(n, np.bool_), np.zeros(n, np.int64),
            )
        for index, obs in enumerate(observations):
            self._write(index, obs)
        return self.tensors()

    def _buffers(self) -> tuple[np.ndarray, ...]:
        if self._storage is None:
            raise RuntimeError("Reset the vector environment first")
        return self._storage

    def _write(self, index: int, obs: Observation) -> None:
        entities, candidates, mask, context, private, macro, steps = self._buffers()
        e, c = len(obs.entities), len(obs.candidates)
        if (e > entities.shape[1] or c > candidates.shape[1] or obs.legal_mask.shape != (c,)
                or obs.entities.shape[1:] != entities.shape[2:] or obs.candidates.shape[1:] != candidates.shape[2:]
                or obs.context.shape != context.shape[1:]
                or (obs.private is not None and obs.private.shape != private.shape[1:])):
            raise ValueError("Observation exceeds vector capacity or changes feature widths")
        entities[index, :e] = obs.entities
        entities[index, e:] = 0
        candidates[index, :c] = obs.candidates
        candidates[index, c:] = 0
        mask[index, :c] = obs.legal_mask
        mask[index, c:] = False
        context[index] = obs.context
        private[index] = 0 if obs.private is None else obs.private
        macro[index] = obs.macro_mask
        steps[index] = obs.step_id if obs.step_id < 2**63 else obs.step_id - 2**64

    def reset_at(self, index: int, seed: SeedConfig) -> None:
        self._buffers()
        self._write(index, self.backends[index].reset(seed))

    def tensors(self, device: torch.device | str = "cpu") -> TensorObservation:
        return TensorObservation(*(torch.from_numpy(buffer).to(device) for buffer in self._buffers()))

    def step(self, actions: Sequence[int], *, partial: bool = False) -> list[StepResult]:
        """Step all actors, or the leading actors during a partial final batch."""
        mask = self._buffers()[2]
        count = len(actions)
        if not 0 < count <= len(self.backends) or (not partial and count != len(self.backends)):
            raise ValueError("Provide one action per active backend")
        for row, action in zip(mask[:count], actions, strict=True):
            if not isinstance(action, (int, np.integer)) or not 0 <= action < len(row) or not row[action]:
                raise ValueError(f"Illegal vector action: {action}")
        results = [backend.step(action) for backend, action in zip(self.backends[:count], actions, strict=True)]
        for index, result in enumerate(results):
            self._write(index, result.obs)
        return results
