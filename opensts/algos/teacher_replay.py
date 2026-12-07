"""Off-path search labels with an explicit sampling and loss budget."""

from collections import deque
from dataclasses import dataclass
import math
import random
from typing import Literal, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from ..env.base import TensorObservation
from ..env.types import FloatArray, Observation


@dataclass(frozen=True, slots=True)
class TeacherPreferenceRecord:
    observation: Observation
    legal_candidates: FloatArray
    preferred_idx: int
    rejected_idx: int
    comparison_type: Literal["strict", "critic"] = "strict"
    source_policy_version: int = 0
    confidence: float = 1.0


class TeacherReplayBuffer:
    def __init__(self, capacity: int = 4096, mix_ratio: float = 0.25,
                 critic_fraction: float = 0.0, seed: int = 0) -> None:
        if capacity < 1 or not 0 < mix_ratio < 1 or not 0 <= critic_fraction <= 1:
            raise ValueError("Invalid teacher replay capacity or sampling fractions")
        self._records: deque[TeacherPreferenceRecord] = deque(maxlen=capacity)
        self.mix_ratio, self.critic_fraction = mix_ratio, critic_fraction
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self._records)

    def add(self, record: TeacherPreferenceRecord) -> None:
        obs = record.observation
        indices = (record.preferred_idx, record.rejected_idx)
        if (record.comparison_type not in ("strict", "critic") or not 0.5 <= record.confidence <= 1
                or record.source_policy_version < 0 or indices[0] == indices[1]
                or any(not 0 <= i < len(obs.legal_mask) or not obs.legal_mask[i] for i in indices)
                or not np.array_equal(obs.candidates, record.legal_candidates)):
            raise ValueError("Invalid teacher pair or candidate ordering")
        frozen = Observation(obs.entities.copy(), obs.candidates.copy(), obs.legal_mask.copy(), obs.context.copy(),
                             None if obs.private is None else obs.private.copy(), obs.schema_version,
                             obs.macro_mask, obs.step_id)
        for array in (frozen.entities, frozen.candidates, frozen.legal_mask, frozen.context, frozen.private):
            if array is not None:
                array.setflags(write=False)
        self._records.append(TeacherPreferenceRecord(frozen, frozen.candidates, *indices,
                                                     record.comparison_type, record.source_policy_version,
                                                     record.confidence))

    def sample(self, rl_rows: int) -> list[TeacherPreferenceRecord]:
        if rl_rows < 1:
            raise ValueError("RL batch must have at least one row")
        count = max(1, round(rl_rows * self.mix_ratio / (1 - self.mix_ratio)))
        critic_count = round(count * self.critic_fraction)
        strict = [record for record in self._records if record.comparison_type == "strict"]
        critic = [record for record in self._records if record.comparison_type == "critic"]
        if (critic_count and not critic) or (count > critic_count and not strict):
            return []
        rows = self._rng.choices(strict, k=count - critic_count) + self._rng.choices(critic, k=critic_count)
        self._rng.shuffle(rows)
        return rows


def teacher_observations(records: Sequence[TeacherPreferenceRecord], template: TensorObservation) -> TensorObservation:
    """Pad variable label payloads to the learner's observation dimensions."""
    n = len(records)
    entities, candidates, legal, context, private, macro, steps = (
        value.new_zeros((n, *value.shape[1:]), device="cpu") for value in template.as_tuple()
    )
    for index, record in enumerate(records):
        obs = record.observation
        e, c = len(obs.entities), len(obs.candidates)
        if e > entities.shape[1] or c > candidates.shape[1]:
            raise ValueError("Teacher observation exceeds learner capacity")
        entities[index, :e] = torch.from_numpy(obs.entities.copy())
        candidates[index, :c] = torch.from_numpy(obs.candidates.copy())
        legal[index, :c] = torch.from_numpy(obs.legal_mask.copy())
        context[index] = torch.from_numpy(obs.context.copy())
        if obs.private is not None and private.shape[-1]:
            private[index] = torch.from_numpy(obs.private.copy())
        macro[index] = obs.macro_mask
        step = obs.step_id
        steps[index] = step if step < 2**63 else step - 2**64
    return TensorObservation(entities, candidates, legal, context, private, macro, steps).to(template.context.device)


def preference_loss(logits: Tensor, records: Sequence[TeacherPreferenceRecord],
                    method: Literal["pairwise", "kl"] = "pairwise") -> Tensor:
    if len(records) != len(logits) or not records:
        raise ValueError("Provide one preference for each logit row")
    indices = torch.tensor([(r.preferred_idx, r.rejected_idx) for r in records], device=logits.device)
    pairs = logits.gather(-1, indices)
    confidence = torch.tensor([r.confidence for r in records], device=logits.device, dtype=logits.dtype)
    if method == "pairwise":
        return (confidence * F.softplus(pairs[:, 1] - pairs[:, 0])).mean()
    if method != "kl":
        raise ValueError("Unknown teacher loss")
    targets = torch.stack((confidence, 1 - confidence), dim=-1)
    return F.kl_div(pairs.log_softmax(-1), targets, reduction="batchmean")


def gradient_norm(loss: Tensor, parameters: Sequence[Tensor]) -> float:
    gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    squared = [grad.detach().float().square().sum() for grad in gradients if grad is not None]
    return math.sqrt(float(torch.stack(squared).sum())) if squared else 0.0
