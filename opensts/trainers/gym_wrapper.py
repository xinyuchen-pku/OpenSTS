"""Gymnasium and MaskablePPO conventions over a single OpenSTS backend."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..env.base import EnvBackend
from ..env.curriculum import Curriculum, EpisodeStart
from ..env.types import BoolArray, Observation, SeedConfig

try:
    import gymnasium as gym
except ModuleNotFoundError as error:
    if error.name != "gymnasium":
        raise
    gym = None

_GymEnv = gym.Env if gym is not None else object
GymObservation = dict[str, NDArray[np.float32] | BoolArray]


class GymMaskableEnv(_GymEnv):
    """Single environment with fixed-size public observation fields and explicit resets.

    For variable-row backends, supply the maximum entity and candidate counts.
    When installed, Gymnasium supplies the action and observation spaces.
    """

    metadata = {"render_modes": []}
    render_mode = None

    def __init__(self, backend: EnvBackend, *, curriculum: Curriculum | None = None,
                 max_entities: int | None = None, max_candidates: int | None = None) -> None:
        if (max_entities is not None and max_entities < 0) or (max_candidates is not None and max_candidates < 1):
            raise ValueError("Invalid observation capacities")
        self.backend, self.curriculum = backend, curriculum
        self._max_entities, self._max_candidates = max_entities, max_candidates
        self._shape: tuple[int, int, int, int, int] | None = None
        self._active = False
        self._mask: BoolArray | None = None
        self._start: EpisodeStart | None = None
        self._tape: list[int] = []
        if gym is None:
            self.np_random = np.random.default_rng()

    def _pack(self, obs: Observation) -> GymObservation:
        entities, entity_width = obs.entities.shape
        candidates, candidate_width = obs.candidates.shape
        if self._shape is None:
            self._shape = (self._max_entities if self._max_entities is not None else entities, entity_width,
                           self._max_candidates if self._max_candidates is not None else candidates,
                           candidate_width, obs.context.size)
        max_entities, ew, max_candidates, cw, ctx = self._shape
        if (entities > max_entities or candidates > max_candidates or ew != entity_width or cw != candidate_width
                or obs.context.shape != (ctx,) or obs.legal_mask.shape != (candidates,)):
            raise ValueError("Observation exceeds adapter capacity or changes feature widths")
        entity_buffer = np.zeros((max_entities, ew), dtype=np.float32)
        candidate_buffer = np.zeros((max_candidates, cw), dtype=np.float32)
        mask = np.zeros(max_candidates, dtype=np.bool_)
        entity_buffer[:entities] = obs.entities
        candidate_buffer[:candidates] = obs.candidates
        mask[:candidates] = obs.legal_mask
        return {"entities": entity_buffer.ravel(), "candidates": candidate_buffer.ravel(), "legal_mask": mask,
                "context": obs.context.copy(), "macro_mask": np.array([obs.macro_mask], dtype=np.bool_)}

    def _make_spaces(self, observation: GymObservation) -> None:
        if gym is not None and not hasattr(self, "_action_space"):
            self._action_space = gym.spaces.Discrete(observation["legal_mask"].size)
            self._observation_space = gym.spaces.Dict({
                name: (gym.spaces.Box(0, 1, shape=value.shape, dtype=np.bool_) if value.dtype == np.bool_
                       else gym.spaces.Box(-np.inf, np.inf, shape=value.shape, dtype=np.float32))
                for name, value in observation.items()
            })

    def _ensure_spaces(self) -> None:
        if gym is None:
            raise AttributeError("Install Gymnasium to use Gymnasium spaces")
        if not hasattr(self, "_action_space"):
            # Frameworks often inspect spaces before their first reset.
            self._make_spaces(self._pack(self.backend.reset(SeedConfig(0))))

    @property
    def action_space(self) -> Any:
        self._ensure_spaces()
        return self._action_space

    @property
    def observation_space(self) -> Any:
        self._ensure_spaces()
        return self._observation_space

    def reset(self, *, seed: int | None = None,
              options: dict[str, Any] | None = None) -> tuple[GymObservation, dict[str, Any]]:
        if gym is not None:
            super().reset(seed=seed)
        elif seed is not None:
            self.np_random = np.random.default_rng(seed)
        self._active = False
        self._tape.clear()
        info: dict[str, Any] = {}
        if self.curriculum is None:
            scenario_seed = int(self.np_random.integers(0, 2**63)) if seed is None else seed
            obs = self.backend.reset(SeedConfig(scenario_seed))
        else:
            obs, self._start = self.curriculum.prepare_episode(self.backend, self.np_random)
            scenario_seed = self._start.spec.seeds.scenario_seed
            info["restarted"] = self._start.restarted
        packed = self._pack(obs)
        self._make_spaces(packed)
        self._mask = packed["legal_mask"].copy()
        self._active = True
        info["scenario_seed"] = scenario_seed
        return packed, info

    def action_masks(self) -> NDArray[np.bool_]:
        if self._mask is None:
            raise RuntimeError("Reset the environment before requesting action masks")
        return self._mask.copy()

    def step(self, action: int) -> tuple[GymObservation, float, bool, bool, dict[str, Any]]:
        if not self._active or self._mask is None:
            raise RuntimeError("Reset the environment before stepping")
        if not isinstance(action, (int, np.integer)) or not 0 <= action < len(self._mask) or not self._mask[action]:
            raise ValueError(f"Illegal environment action: {action}")
        result = self.backend.step(int(action))
        self._active = not (result.terminated or result.truncated)
        if self.curriculum is not None and self._start is not None:
            if result.terminated and "win" in result.info:
                self.curriculum.record_outcome(self._start, won=bool(result.info["win"]),
                                               floor=int(result.info.get("floor") or 0), failure_tape=tuple(self._tape))
            elif self._active:
                self._tape.append(int(action))
        packed = self._pack(result.obs)
        self._mask = packed["legal_mask"].copy()
        return packed, result.reward, result.terminated, result.truncated, dict(result.info)

    def close(self) -> None:
        self._active = False
        self._mask = None
        self.backend.close()
