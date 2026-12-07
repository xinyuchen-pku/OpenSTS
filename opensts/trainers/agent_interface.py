"""Adapt public observations to text agents and decision agents to benchmarks."""

from dataclasses import dataclass, replace
import json
import math
from typing import Callable, Protocol, TypedDict

import numpy as np

from ..bench.runner import Mode, Weights
from ..env.types import FloatArray, Observation


class DecisionAgent(Protocol):
    def decide(self, obs: Observation, rng: np.random.Generator) -> int: ...


class _LegalAction(TypedDict):
    index: int
    features: list[float | None]


class _DecisionSummary(TypedDict):
    schema_version: int
    step_id: int
    phase: str
    legal_actions: list[_LegalAction]
    context: list[float | None]
    entities: list[list[float | None]]
    truncated: bool


def _numbers(row: FloatArray) -> list[float | None]:
    return [float(format(value, ".7g")) if math.isfinite(value) else None for value in row.tolist()]


class StructuredTextSerializer:
    """Deterministic JSON that always retains the original indices of legal actions.

    Supply the receiving model's token counter for its exact text budget. By
    default, each ASCII byte counts as one unit, a conservative budget for
    byte-based tokenizers. Reserve any message framing tokens in the caller.
    """

    def __init__(self, max_tokens: int = 4096, *, token_counter: Callable[[str], int] | None = None) -> None:
        if max_tokens < 1:
            raise ValueError("Token budget must be positive")
        self.max_tokens = max_tokens
        self._count = len if token_counter is None else token_counter

    def serialize(self, obs: Observation) -> str:
        indices = np.flatnonzero(obs.legal_mask).tolist()
        summary: _DecisionSummary = {
            "schema_version": obs.schema_version, "step_id": obs.step_id,
            "phase": "macro" if obs.macro_mask else "combat", "truncated": False,
            "legal_actions": [{"index": index, "features": _numbers(obs.candidates[index])} for index in indices],
            "context": _numbers(obs.context), "entities": [_numbers(row) for row in obs.entities if np.any(row)],
        }

        def render() -> str:
            return json.dumps(summary, ensure_ascii=True, allow_nan=False, separators=(",", ":"))

        text = render()
        if self._count(text) <= self.max_tokens:
            return text
        full_actions, full_context, full_entities = summary["legal_actions"], summary["context"], summary["entities"]
        summary["truncated"] = True
        summary["legal_actions"] = [{"index": index, "features": []} for index in indices]
        summary["context"], summary["entities"] = [], []
        text = render()
        if self._count(text) > self.max_tokens:
            raise ValueError("Token budget cannot fit all legal action indices")
        summary["context"] = full_context
        if self._count(render()) > self.max_tokens:
            summary["context"] = []
        for action, full_action in zip(summary["legal_actions"], full_actions, strict=True):
            action["features"] = full_action["features"]
            if self._count(render()) > self.max_tokens:
                action["features"] = []
        for row in full_entities:
            summary["entities"].append(row)
            if self._count(render()) > self.max_tokens:
                summary["entities"].pop()
                break
        return render()


@dataclass(slots=True)
class _AgentPolicy:
    agent: DecisionAgent
    name: str
    mode: Mode
    weights: Weights | None = None

    def choose(self, obs: Observation, rng: np.random.Generator) -> int:
        # Keep privileged critic inputs out of the external agent interface.
        action = self.agent.decide(replace(obs, private=None), rng)
        if (not isinstance(action, (int, np.integer)) or isinstance(action, (bool, np.bool_))
                or not 0 <= action < len(obs.legal_mask) or not obs.legal_mask[action]):
            raise ValueError(f"Agent returned an illegal action: {action}")
        return int(action)

    __call__ = choose


def agent_to_policy_fn(agent: DecisionAgent, *, name: str | None = None, mode: Mode = "greedy") -> _AgentPolicy:
    """Return a callable that also implements BenchmarkRunner's policy interface."""
    if mode not in ("greedy", "sampled"):
        raise ValueError("Policy mode must be greedy or sampled")
    return _AgentPolicy(agent, name if name is not None else type(agent).__name__, mode)
