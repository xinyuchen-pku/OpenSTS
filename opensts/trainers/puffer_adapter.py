"""Reusable NumPy buffers for vectorized external rollout loops."""

from typing import Any, Sequence, cast

import numpy as np
from numpy.typing import NDArray

from ..env.backends.native_sandbox import NativeStepBatch, NativeVecEnv
from ..env.base import PipelinedVecEnv, TensorObservation
from ..env.types import BoolArray, FloatArray, SeedConfig


class PufferVecAdapter:
    """Same-step auto-reset with the pre-reset observation and mask in terminal info.

    Public features are packed in the order entities, candidates, context, macro flag.
    Returned arrays alias reusable storage. Copy rows that must survive another step.
    """

    def __init__(self, env: NativeVecEnv | PipelinedVecEnv, *, seed: int | None = None) -> None:
        self.env = env
        self.num_envs = len(env) if isinstance(env, NativeVecEnv) else len(env.backends)
        self._rng = np.random.default_rng(seed)
        self._features: tuple[np.ndarray, ...] = ()
        self.observations: FloatArray
        self.action_masks: BoolArray
        self.rewards = np.zeros(self.num_envs, dtype=np.float32)
        self.terminals = np.zeros(self.num_envs, dtype=np.bool_)
        self.truncations = np.zeros(self.num_envs, dtype=np.bool_)

    def _seeds(self, count: int) -> list[SeedConfig]:
        return [SeedConfig(int(seed)) for seed in self._rng.integers(0, 2**63, size=count)]

    def _pack(self, rows: slice) -> None:
        offset = 0
        for feature in self._features:
            width = feature.shape[1]
            self.observations[rows, offset:offset + width] = feature[rows]
            offset += width

    def reset(self, seeds: Sequence[SeedConfig] | None = None, *,
              seed: int | None = None) -> tuple[FloatArray, list[dict[str, Any]]]:
        if seeds is not None and seed is not None:
            raise ValueError("Set either the seed generator or one explicit seed per environment")
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        seeds = self._seeds(self.num_envs) if seeds is None else seeds
        obs: TensorObservation = self.env.reset(seeds)
        self._features = tuple(field.numpy().reshape(self.num_envs, -1) for field in
                               (obs.entities, obs.candidates, obs.context, obs.macro_mask))
        self.action_masks = obs.legal_mask.numpy()
        if not hasattr(self, "observations"):
            self.observations = np.empty((self.num_envs, sum(x.shape[1] for x in self._features)), dtype=np.float32)
        self._pack(slice(None))
        self.rewards.fill(0)
        self.terminals.fill(False)
        self.truncations.fill(False)
        return self.observations, [{"scenario_seed": config.scenario_seed} for config in seeds]

    def step(self, actions: Sequence[int] | NDArray[np.signedinteger[Any]]) -> tuple[
            FloatArray, FloatArray, BoolArray, BoolArray, list[dict[str, Any]]]:
        if not self._features:
            raise RuntimeError("Reset the adapter before stepping")
        # An ndarray is accepted and can be passed directly to the native vector.
        results = self.env.step(cast(Sequence[int], actions))
        if isinstance(results, NativeStepBatch):
            np.copyto(self.rewards, results.rewards, casting="same_kind")
            np.copyto(self.terminals, results.terminated)
            np.copyto(self.truncations, results.truncated)
        else:
            for i, result in enumerate(results):
                self.rewards[i] = result.reward
                self.terminals[i] = result.terminated
                self.truncations[i] = result.truncated
        self._pack(slice(None))
        infos: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        done = np.flatnonzero(self.terminals | self.truncations)
        for row, seed in zip(done.tolist(), self._seeds(len(done)), strict=True):
            infos[row] = {"final_observation": self.observations[row].copy(),
                          "final_action_mask": self.action_masks[row].copy(),
                          "final_info": dict(results[row].info), "scenario_seed": seed.scenario_seed}
            self.env.reset_at(row, seed)
            self._pack(slice(row, row + 1))
        return self.observations, self.rewards, self.terminals, self.truncations, infos

    def close(self) -> None:
        self._features = ()
        if isinstance(self.env, NativeVecEnv):
            self.env.close()
        else:
            for backend in self.env.backends:
                backend.close()
