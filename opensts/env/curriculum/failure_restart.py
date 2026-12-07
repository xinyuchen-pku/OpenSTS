"""Replay the decision before a loss using a bounded FIFO pool."""

from collections import deque
from weakref import ref

import numpy as np

from ..base import EnvBackend
from ..types import Observation, ReplaySpec, StateSnapshot
from .base import CurriculumSpec, EpisodeStart
from .uniform import UniformCurriculum


class FailureDrivenRestartCurriculum(UniformCurriculum):
    """Share tapes across equivalent backend instances, and snapshots with their original backend.

    Use one curriculum per set of backend instances with matching rules and configuration.
    """

    def __init__(self, *, capacity: int = 256, restart_prob: float = 0.25) -> None:
        super().__init__()
        if capacity < 1 or not 0 <= restart_prob <= 1:
            raise ValueError("Capacity must be positive and restart_prob must be between zero and one")
        self.restart_prob = restart_prob
        self._pool: deque[CurriculumSpec] = deque(maxlen=capacity)
        self._restarts_served = 0
        self._restart_outcomes = 0
        self._restart_wins = 0

    def prepare_episode(self, backend: EnvBackend, rng: np.random.Generator) -> tuple[Observation, EpisodeStart]:
        if self._pool and rng.random() < self.restart_prob:
            eligible = [spec for spec in self._pool if spec.replay is None or (
                spec._owner is not None and spec._owner() is backend and backend.capabilities.rewind)]
            while eligible:
                spec = eligible.pop(int(rng.integers(len(eligible))))
                if spec.replay is None:
                    obs = backend.reset(spec.seeds)
                else:
                    # Some subprocess hosts invalidate their checkpoint handles on reset.
                    try:
                        obs = backend.rewind(spec.replay.snapshot)
                    except ValueError:
                        self._pool = deque((entry for entry in self._pool if entry is not spec),
                                           maxlen=self._pool.maxlen)
                        continue
                for action in spec.tape:
                    if not 0 <= action < len(obs.legal_mask) or not obs.legal_mask[action]:
                        raise ValueError("Restart tape contains an illegal action on this backend")
                    result = backend.step(action)
                    if result.terminated or result.truncated:
                        raise ValueError("Restart tape must end before a terminal or truncated state")
                    obs = result.obs
                if not obs.legal_mask.any():
                    raise ValueError("Restart must provide a legal decision")
                self._restarts_served += 1
                return obs, EpisodeStart(spec, restarted=True, _backend=ref(backend))
        return super().prepare_episode(backend, rng)

    def record_outcome(self, start: EpisodeStart, *, won: bool, floor: int,
                       failure_snapshot: StateSnapshot | None = None, failure_tape: tuple[int, ...] = ()) -> None:
        if start.restarted:
            self._restart_outcomes += 1
            self._restart_wins += int(won)
        if won:
            return
        spec = start.spec
        if failure_snapshot is not None and start._backend is not None and not failure_tape:
            self._pool.append(CurriculumSpec(spec.seeds, replay=ReplaySpec(failure_snapshot), _owner=start._backend))
        else:
            self._pool.append(CurriculumSpec(spec.seeds, spec.tape + failure_tape, spec.replay, spec._owner))

    def stats(self) -> dict[str, int | float]:
        return {**super().stats(), "pool_size": len(self._pool), "restarts_served": self._restarts_served,
                "restart_wins": self._restart_wins,
                "restart_win_rate": self._restart_wins / max(1, self._restart_outcomes)}
