"""Shared rollout storage. One owner per slot at any instant, signalled over pipes."""

from dataclasses import dataclass
from math import prod
from multiprocessing import shared_memory
import struct

import numpy as np

from .backends.sts2_protocol import CAND_FEATS, CAND_INTS, HEADER_DIM, TOK_FEATS, TOK_INTS, pack_frame_into

OBS_FIELDS = ("header", "tok_ints", "tok_feats", "tok_mask", "cand_ints", "cand_feats", "cand_mask")
# The last word carries fixed numeric metadata (the collection generation).
ROLLOUT_TOKEN = struct.Struct("<IIQ")


def observation_fields(max_tokens, max_actions):
    return {
        "header": ("<i4", (HEADER_DIM,)), "tok_ints": ("<i4", (max_tokens, TOK_INTS)),
        "tok_feats": ("<f4", (max_tokens, TOK_FEATS)), "tok_mask": ("?", (max_tokens,)),
        "cand_ints": ("<i4", (max_actions, CAND_INTS)), "cand_feats": ("<f4", (max_actions, CAND_FEATS)),
        "cand_mask": ("?", (max_actions,)),
    }


def rollout_fields(max_tokens, max_actions):
    return observation_fields(max_tokens, max_actions) | {
        "action": ("<i4", ()), "logp": ("<f4", ()), "value": ("<f4", ()), "reward": ("<f4", ()),
        "done": ("?", ()), "episode_end": ("?", ()), "version": ("<i8", ()), "next_value": ("<f4", ()),
        "lane_id": ("<i4", ()),
        "combat": ("?", ()), "run_end": ("?", ()), "act": ("<i4", ()), "floor": ("<i4", ()),
        "win": ("?", ()), "practice_end": ("?", ()), "practice_win": ("?", ()), "restart": ("?", ()),
        "advantage": ("<f4", ()), "returns": ("<f4", ()),
        "fh_target": ("<f4", (5,)), "fh_valid": ("?", ()),
        "mode": ("<i4", ()), "stuck": ("?", ()), "run_return": ("<f4", ()), "hp_delta": ("<f4", ()),
        "combat_end": ("?", ()), "combat_win": ("?", ()), "combat_room": ("<i4", ()),
        "decision_kind": ("<i4", ()), "combat_act": ("<i4", ()), "combat_encounter": ("<i4", ()),
    }


@dataclass(frozen=True, slots=True)
class RingSpec:
    name: str
    num_slots: int
    chunk_steps: int
    max_tokens: int
    max_actions: int


def _rollout_layout(num_slots, chunk_steps, max_tokens, max_actions):
    offset = 0
    layout = {}
    for field, (dtype, dimensions) in rollout_fields(max_tokens, max_actions).items():
        dtype = np.dtype(dtype)
        shape = (num_slots, chunk_steps, *dimensions)
        offset = (offset + 63) & ~63
        layout[field] = dtype, shape, offset
        offset += prod(shape) * dtype.itemsize
    return layout, offset


class RolloutShmRing:
    """Allocate or attach shared arrays. The creating process owns the unlink.

    The learner owns free slots. Sending a request grants the producer exclusive
    write access; its 16-byte reply returns read ownership to the learner. Each
    producer has one assigned slot in the trainer, so no shared lock is needed.
    """

    def __init__(self, num_slots, chunk_steps, max_tokens=192, max_actions=48, *, name=None):
        if min(num_slots, chunk_steps, max_tokens, max_actions) < 1:
            raise ValueError("Shared-memory dimensions must be positive")
        layout, offset = _rollout_layout(num_slots, chunk_steps, max_tokens, max_actions)
        self._owner = name is None
        self._memory = shared_memory.SharedMemory(name=name, create=self._owner, size=offset if self._owner else 0)
        self.spec = RingSpec(self._memory.name, num_slots, chunk_steps, max_tokens, max_actions)
        self.arrays = {}
        try:
            if self._memory.size < offset:
                raise ValueError("Shared-memory block is smaller than the rollout layout")
            self.arrays.update({field: np.ndarray(shape, dtype=dtype, buffer=self._memory.buf, offset=start)
                                for field, (dtype, shape, start) in layout.items()})
        except BaseException:
            self.close()
            raise

    @staticmethod
    def storage_bytes(num_slots, chunk_steps, max_tokens, max_actions):
        return _rollout_layout(num_slots, chunk_steps, max_tokens, max_actions)[1]

    @classmethod
    def attach(cls, spec):
        return cls(spec.num_slots, spec.chunk_steps, spec.max_tokens, spec.max_actions, name=spec.name)

    def slot(self, slot_id, steps=None):
        if not 0 <= slot_id < self.spec.num_slots or steps is not None and not 0 <= steps <= self.spec.chunk_steps:
            raise ValueError("Invalid rollout slot or step count")
        return {field: rows[slot_id, :steps] for field, rows in self.arrays.items()}

    def close(self):
        self.arrays.clear()
        try:
            if self._owner:
                try:
                    self._memory.unlink()
                except FileNotFoundError:
                    pass
        finally:
            self._memory.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def pack_observation(frame, arrays, row, model):
    pack_frame_into(frame, *(arrays[field][row] for field in OBS_FIELDS), model.max_tokens,
                    model.max_actions, vocab_size=model.vocab_size)
