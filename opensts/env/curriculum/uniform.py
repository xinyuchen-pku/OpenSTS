"""Fresh episode starts using one reproducible scenario seed per reset."""

from weakref import ref

import numpy as np

from ..base import EnvBackend
from ..types import Observation, SeedConfig, StateSnapshot
from .base import Curriculum, CurriculumSpec, EpisodeStart


class UniformCurriculum(Curriculum):
    def __init__(self) -> None:
        self._fresh_episodes = 0

    def prepare_episode(self, backend: EnvBackend, rng: np.random.Generator) -> tuple[Observation, EpisodeStart]:
        seeds = SeedConfig(int(rng.integers(0, 2**63)))
        obs = backend.reset(seeds)
        self._fresh_episodes += 1
        return obs, EpisodeStart(CurriculumSpec(seeds), _backend=ref(backend))

    def record_outcome(self, start: EpisodeStart, *, won: bool, floor: int,
                       failure_snapshot: StateSnapshot | None = None, failure_tape: tuple[int, ...] = ()) -> None:
        pass

    def stats(self) -> dict[str, int | float]:
        return {"fresh_episodes": self._fresh_episodes}
