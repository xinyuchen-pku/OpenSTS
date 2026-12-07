"""Backend, observation, and replay contracts."""

from dataclasses import dataclass, field
from typing import Mapping, TypeAlias

import numpy as np
from numpy.typing import NDArray

FloatArray: TypeAlias = NDArray[np.float32]
BoolArray: TypeAlias = NDArray[np.bool_]
InfoValue: TypeAlias = str | int | float | bool | None


@dataclass(frozen=True, slots=True)
class BackendCapabilities:
    schema_version: int = 1
    checkpoint: bool = False
    rewind: bool = False
    replay: bool = False
    reseed: bool = False
    compact_observation: bool = False


@dataclass(frozen=True, slots=True)
class Observation:
    entities: FloatArray
    candidates: FloatArray
    legal_mask: BoolArray
    context: FloatArray
    private: FloatArray | None = None
    schema_version: int = 1
    macro_mask: bool = False
    step_id: int = 0


@dataclass(frozen=True, slots=True)
class StepResult:
    obs: Observation
    reward: float
    terminated: bool
    truncated: bool
    info: Mapping[str, InfoValue] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class StateSnapshot:
    """Opaque backend-owned state at a particular decision boundary."""

    payload: object
    step_id: int


@dataclass(frozen=True, slots=True)
class ReplaySpec:
    snapshot: StateSnapshot
    actions: tuple[int, ...] = ()
    hidden_seed: int | None = None


@dataclass(frozen=True, slots=True)
class SeedConfig:
    scenario_seed: int
    action_seed: int = 0
    search_seed: int = 0
