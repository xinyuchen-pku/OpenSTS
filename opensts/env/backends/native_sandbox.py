"""Native sandbox using caller-owned NumPy storage and a C++17 simulation core."""

from collections.abc import Sequence
import ctypes as ct
from functools import lru_cache
from operator import index as as_index
from pathlib import Path
from weakref import finalize

import numpy as np
import torch

from ..base import EnvBackend, TensorObservation
from ..native.build import build_native_library
from ..types import BackendCapabilities, Observation, SeedConfig, StateSnapshot, StepResult
from .sandbox import Action, CARDS, FLOORS, SandboxBackend, Tier

_UINT64_MASK = (1 << 64) - 1
_CAPABILITIES = BackendCapabilities(checkpoint=True, rewind=True, replay=True, reseed=True, compact_observation=True)
_CHOICES = tuple(action.name.lower() for action in Action)


class _ObservationPointers(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ("entities", "candidates", "legal", "context", "private", "macro", "steps")]


class _OutcomePointers(ct.Structure):
    _fields_ = [("rewards", ct.c_void_p), ("info", ct.c_void_p)]


@lru_cache(maxsize=None)
def _load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    ptr, size, u64 = ct.c_void_p, ct.c_size_t, ct.c_uint64
    observations, outcomes = ct.POINTER(_ObservationPointers), ct.POINTER(_OutcomePointers)
    signatures = {
        "vec_create": (ptr, (size, ct.c_int, ct.c_int, u64)),
        "vec_destroy": (None, (ptr,)),
        "vec_reset": (None, (ptr, size, size, ptr, observations)),
        "vec_step": (size, (ptr, size, ptr, observations, outcomes)),
        "vec_observe": (None, (ptr, size, observations)),
        "snapshot_size": (size, ()),
        "checkpoint": (None, (ptr, size, ptr)),
        "rewind": (None, (ptr, size, ptr)),
        "reseed": (None, (ptr, size, u64)),
        "search_key": (None, (ptr, size, u64, ptr, ptr)),
    }
    for name, (result, args) in signatures.items():
        fn = getattr(lib, f"opensts_{name}")
        fn.restype, fn.argtypes = result, args
    return lib


class NativeStepBatch(Sequence[StepResult]):
    """Views into the active rows, valid until the vector's next write."""

    def __init__(self, env: "NativeVecEnv", count: int) -> None:
        self._env, self._count = env, count
        self.rewards = env._rewards[:count]
        self.terminated = env._booleans[:count, 0]
        self.truncated = env._booleans[:count, 1]

    def __len__(self) -> int:
        return self._count

    def __getitem__(self, index: int | slice) -> StepResult | list[StepResult]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self._count))]
        row = as_index(index)
        if row < 0:
            row += self._count
        if not 0 <= row < self._count:
            raise IndexError(index)
        return self._env._result(row)


class NativeVecEnv:
    """Homogeneous sandbox vector. CPU tensors and batch results alias its storage."""

    def __init__(self, num_envs: int, tier: Tier = "tier1", *, stratum: int | None = None,
                 max_steps: int = 600, library: Path | None = None) -> None:
        if (as_index(num_envs) <= 0 or tier not in FLOORS or stratum not in (None, 0, 1, 2)
                or not 0 < as_index(max_steps) <= _UINT64_MASK):
            raise ValueError("Invalid sandbox vector size, tier, stratum or decision limit")
        self.num_envs = n = as_index(num_envs)
        self._lib = lib = _load(library or build_native_library())
        self._state = lib.opensts_vec_create(n, FLOORS[tier], -1 if stratum is None else stratum, max_steps)
        if not self._state:
            raise MemoryError("Could not allocate the native sandbox vector")
        self._destroy = finalize(self, lib.opensts_vec_destroy, self._state)
        self._owner = object()
        self._ready = False
        self.snapshot_size = lib.opensts_snapshot_size()
        self._storage = (np.empty((n, 12, 12), np.float32), np.empty((n, 12, 22), np.float32),
                         np.empty((n, 12), np.bool_), np.empty((n, 10), np.float32),
                         np.empty((n, 2), np.float32), np.empty(n, np.bool_), np.empty(n, np.int64))
        self._tensor_views = TensorObservation(*(torch.from_numpy(array) for array in self._storage))
        self._observations = _ObservationPointers(*(array.ctypes.data for array in self._storage))
        self._rewards = np.empty(n, np.float64)
        self._flags = np.empty((n, 7), np.int32)
        low_byte = 0 if np.little_endian else 3
        self._booleans = self._flags.view(np.bool_).reshape(n, 7, 4)[:, :, low_byte]
        self._outcomes = _OutcomePointers(self._rewards.ctypes.data, self._flags.ctypes.data)

    def __len__(self) -> int:
        return self.num_envs

    def __enter__(self) -> "NativeVecEnv":
        self._check_open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._destroy()
        self._state = None

    def _check_open(self) -> None:
        if self._state is None:
            raise RuntimeError("Native sandbox is closed")

    def _check_ready(self) -> None:
        self._check_open()
        if not self._ready:
            raise RuntimeError("Reset the native sandbox vector first")

    def _row(self, row: int) -> int:
        self._check_ready()
        row = as_index(row)
        if not 0 <= row < self.num_envs:
            raise IndexError(row)
        return row

    def _reset(self, first: int, seeds: Sequence[SeedConfig]) -> None:
        values = np.fromiter((seed.scenario_seed & _UINT64_MASK for seed in seeds), np.uint64, count=len(seeds))
        self._lib.opensts_vec_reset(self._state, first, len(seeds), values.ctypes.data, self._observations)

    def reset(self, seeds: Sequence[SeedConfig]) -> TensorObservation:
        self._check_open()
        if len(seeds) != self.num_envs:
            raise ValueError("Provide one seed configuration per backend")
        self._reset(0, seeds)
        self._ready = True
        return self._tensor_views

    def reset_at(self, row: int, seed: SeedConfig) -> None:
        self._reset(self._row(row), (seed,))

    def tensors(self, device: torch.device | str = "cpu") -> TensorObservation:
        self._check_ready()
        return self._tensor_views if torch.device(device).type == "cpu" else self._tensor_views.to(device)

    def step(self, actions: Sequence[int], *, partial: bool = False) -> NativeStepBatch:
        self._check_ready()
        count = len(actions)
        if not 0 < count <= self.num_envs or (not partial and count != self.num_envs):
            raise ValueError("Provide one action per active backend")
        if (isinstance(actions, np.ndarray) and actions.shape == (count,) and actions.dtype == np.int32
                and actions.flags.c_contiguous and actions.flags.aligned):
            values = actions
        else:
            try:
                values = np.fromiter((as_index(action) for action in actions), np.int32, count=count)
            except (TypeError, OverflowError, ValueError) as error:
                raise ValueError("Native sandbox actions must be integer candidate indices") from error
        self._step(values)
        return NativeStepBatch(self, count)

    def _step(self, actions: np.ndarray) -> None:
        invalid = self._lib.opensts_vec_step(self._state, len(actions), actions.ctypes.data,
                                            self._observations, self._outcomes)
        if invalid:
            raise ValueError(f"Illegal sandbox action in vector row {invalid - 1}: {actions[invalid - 1]}")

    def _observation(self, row: int, *, copy: bool = False) -> Observation:
        entities, candidates, mask, context, private, macro, steps = self._storage
        arrays = tuple(array[row] for array in (entities, candidates, mask, context, private))
        if copy:
            arrays = tuple(array.copy() for array in arrays)
            for array in arrays:
                array.setflags(write=False)
        return Observation(*arrays, macro_mask=bool(macro[row]), step_id=int(steps[row]) & _UINT64_MASK)

    def observe(self, row: int = 0) -> Observation:
        return self._observation(self._row(row))

    def _result(self, row: int, *, obs: Observation | None = None) -> StepResult:
        term, trunc, win, floor, hp, choice, card = self._flags[row].tolist()
        info = {"win": bool(win), "floor": floor, "hp": hp, "choice": _CHOICES[choice]}
        if card >= 0:
            info["card"] = CARDS[card].name
        return StepResult(self._observation(row) if obs is None else obs, float(self._rewards[row]), bool(term), bool(trunc), info)

    def checkpoint(self, row: int = 0) -> StateSnapshot:
        row = self._row(row)
        buffer = ct.create_string_buffer(self.snapshot_size)
        self._lib.opensts_checkpoint(self._state, row, buffer)
        step = int(self._storage[-1][row]) & _UINT64_MASK
        return StateSnapshot((self._owner, row, buffer.raw, step), step)

    def rewind(self, snapshot: StateSnapshot, row: int = 0) -> Observation:
        row = self._row(row)
        payload = snapshot.payload
        if (not isinstance(payload, tuple) or len(payload) != 4 or payload[0] is not self._owner
                or payload[1] != row or payload[3] != snapshot.step_id
                or not isinstance(payload[2], bytes) or len(payload[2]) != self.snapshot_size):
            raise ValueError("Snapshot does not match this native sandbox row and decision count")
        self._lib.opensts_rewind(self._state, row, payload[2])
        self._lib.opensts_vec_observe(self._state, row, self._observations)
        return self._observation(row)

    def reseed(self, hidden_seed: int, row: int = 0) -> None:
        row = self._row(row)
        self._lib.opensts_reseed(self._state, row, as_index(hidden_seed) & _UINT64_MASK)
        self._lib.opensts_vec_observe(self._state, row, self._observations)


class NativeSandboxBackend(EnvBackend):
    """Single-environment C++ sandbox, using the shared SplitMix64 random streams."""

    entity_features = SandboxBackend.entity_features
    candidate_features = SandboxBackend.candidate_features
    context_features = SandboxBackend.context_features
    private_features = SandboxBackend.private_features
    max_entities = SandboxBackend.max_entities
    max_candidates = SandboxBackend.max_candidates
    max_hp = SandboxBackend.max_hp

    def __init__(self, tier: Tier = "tier1", *, stratum: int | None = None, max_steps: int = 600,
                 library: Path | None = None) -> None:
        self.tier, self.stratum, self.max_steps = tier, stratum, max_steps
        self._vec = NativeVecEnv(1, tier, stratum=stratum, max_steps=max_steps, library=library)
        self._obs: Observation | None = None
        self._action = np.empty(1, np.int32)

    @property
    def capabilities(self) -> BackendCapabilities:
        return _CAPABILITIES

    def reset(self, seeds: SeedConfig) -> Observation:
        self._vec.reset((seeds,))
        self._obs = None
        return self.observe()

    def observe(self) -> Observation:
        self._vec._check_ready()
        if self._obs is None:
            self._obs = self._vec._observation(0, copy=True)
        return self._obs

    def step(self, action: int) -> StepResult:
        self._vec._check_ready()
        try:
            action = as_index(action)
        except TypeError as error:
            raise ValueError(f"Illegal sandbox action: {action}") from error
        if not 0 <= action < self.max_candidates:
            raise ValueError(f"Illegal sandbox action: {action}")
        self._action[0] = action
        self._vec._step(self._action)
        self._obs = None
        return self._vec._result(0, obs=self.observe())

    def checkpoint(self) -> StateSnapshot:
        return self._vec.checkpoint()

    def rewind(self, snapshot: StateSnapshot) -> Observation:
        self._vec.rewind(snapshot)
        self._obs = None
        return self.observe()

    def reseed(self, hidden_seed: int) -> None:
        self._vec.reseed(hidden_seed)
        self._obs = None

    def search_state(self, remaining: int, *, canonical: bool = True
                     ) -> tuple[object | None, tuple[object, tuple[float, ...]]]:
        self._vec._check_ready()
        buffer = ct.create_string_buffer(self._vec.snapshot_size)
        resources = (ct.c_int32 * 2)()
        self._vec._lib.opensts_search_key(self._vec._state, 0, remaining if canonical else _UINT64_MASK,
                                         buffer, resources)
        key, point = buffer.raw, (float(resources[0]), float(resources[1]))
        return (self.tier, self.max_steps, key, point) if canonical else None, (key, point)

    def resource_dominance(self) -> tuple[object, tuple[float, ...]]:
        return self.search_state(0, canonical=False)[1]

    def close(self) -> None:
        self._vec.close()
