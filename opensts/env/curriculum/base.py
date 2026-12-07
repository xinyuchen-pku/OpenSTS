"""Episode selection and outcome reporting independent of learner updates."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from weakref import ReferenceType

import numpy as np

from ..base import EnvBackend
from ..types import Observation, ReplaySpec, SeedConfig, StateSnapshot


@dataclass(frozen=True, slots=True)
class CurriculumSpec:
    """Reset recipe. An action tape starts at reset and ends before a decision."""

    seeds: SeedConfig
    tape: tuple[int, ...] = ()
    replay: ReplaySpec | None = None
    _owner: ReferenceType[EnvBackend] | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class EpisodeStart:
    spec: CurriculumSpec
    restarted: bool = False
    _backend: ReferenceType[EnvBackend] | None = field(default=None, repr=False, compare=False)


class Curriculum(ABC):
    @abstractmethod
    def prepare_episode(self, backend: EnvBackend, rng: np.random.Generator) -> tuple[Observation, EpisodeStart]: ...

    @abstractmethod
    def record_outcome(self, start: EpisodeStart, *, won: bool, floor: int,
                       failure_snapshot: StateSnapshot | None = None, failure_tape: tuple[int, ...] = ()) -> None:
        """Report a completed episode. A failure tape is relative to its start and excludes the losing action.

        A failure snapshot, if supplied, must also precede the losing action.
        Report true wins and losses, and omit time-limit truncations.
        """

    @abstractmethod
    def stats(self) -> dict[str, int | float]: ...
