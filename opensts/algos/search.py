"""Bounded search over reversible backends, with policy fallback."""

from dataclasses import dataclass
import heapq
from itertools import count
import math
import random
from time import perf_counter
from typing import Callable, Protocol

import numpy as np
from numpy.typing import NDArray

from ..env.base import EnvBackend
from ..env.types import Observation, StateSnapshot, StepResult


class SearchPolicy(Protocol):
    def __call__(self, observation: Observation) -> tuple[NDArray[np.floating], float]: ...


@dataclass(frozen=True, slots=True)
class SearchBudget:
    max_steps: int = 96
    horizon: int = 6
    particles: int = 2
    capture_every: int = 4
    beam_width: int = 3
    max_seconds: float | None = None
    gamma: float = 0.99

    def __post_init__(self) -> None:
        if (self.max_steps < 0 or min(self.horizon, self.particles, self.capture_every, self.beam_width) < 1
                or (self.max_seconds is not None and self.max_seconds <= 0) or not 0 <= self.gamma <= 1):
            raise ValueError("Invalid search budget")


@dataclass(frozen=True, slots=True)
class SearchResult:
    action: int
    scores: dict[int, float]
    steps: int
    captures: int
    replay_steps: int
    fallback: bool
    pruned: int = 0


def _rank(obs: Observation, policy: SearchPolicy) -> tuple[list[int], float]:
    scores, value = policy(obs)
    legal = np.flatnonzero(obs.legal_mask)
    if scores.shape != obs.legal_mask.shape or not np.isfinite(scores[legal]).all() or not math.isfinite(value):
        raise ValueError("Search policy must supply finite legal scores and a finite value")
    return legal[np.argsort(-scores[legal], kind="stable")].tolist(), float(value)


class _OutOfBudget(Exception):
    pass


@dataclass(frozen=True, slots=True)
class _Location:
    capture: StateSnapshot
    prefix: tuple[int, ...] = ()


class _Simulation:
    def __init__(self, env: EnvBackend, budget: SearchBudget) -> None:
        self.env, self.budget = env, budget
        self.start = perf_counter()
        self.steps = self.captures = self.replay_steps = 0

    def take(self, action: int, *, replay: bool = False) -> StepResult:
        if self.steps >= self.budget.max_steps or (
            self.budget.max_seconds is not None and perf_counter() - self.start >= self.budget.max_seconds
        ):
            raise _OutOfBudget
        result = self.env.step(action)
        self.steps += 1
        self.replay_steps += int(replay)
        return result

    def capture(self) -> StateSnapshot:
        snapshot = self.env.checkpoint()
        self.captures += 1
        return snapshot

    def restore(self, location: _Location) -> Observation:
        obs = self.env.rewind(location.capture)
        for action in location.prefix:
            obs = self.take(action, replay=True).obs
        return obs

    def child(self, parent: _Location, action: int, depth: int) -> _Location:
        if depth % self.budget.capture_every == 0:
            return _Location(self.capture())
        return _Location(parent.capture, (*parent.prefix, action))


def _particle_count(env: EnvBackend, budget: SearchBudget) -> int:
    return budget.particles if env.capabilities.reseed else 1


def _fallback_or_rank(env: EnvBackend, policy: SearchPolicy, budget: SearchBudget) -> list[int]:
    ordered, _ = _rank(env.observe(), policy)
    if not ordered:
        raise ValueError("Cannot search a terminal observation")
    return ordered[:budget.beam_width] if budget.max_steps and env.capabilities.checkpoint and env.capabilities.rewind else ordered[:1]


class ValueGuidedRolloutSearch:
    """Compare root actions on shared hidden draws with greedy value-guided tails."""

    def search(self, env: EnvBackend, policy: SearchPolicy, budget: SearchBudget = SearchBudget(),
               *, search_seed: int = 0) -> SearchResult:
        roots = _fallback_or_rank(env, policy, budget)
        if len(roots) == 1:
            return SearchResult(roots[0], {}, 0, 0, 0, True)
        sim = _Simulation(env, budget)
        original = sim.capture()
        scores = dict.fromkeys(roots, 0.0)
        complete = 0
        rng = random.Random(search_seed)
        try:
            for _ in range(_particle_count(env, budget)):
                env.rewind(original)
                if env.capabilities.reseed:
                    env.reseed(rng.getrandbits(63))
                    particle = _Location(sim.capture())
                else:
                    particle = _Location(original)
                trial = {}
                for root in roots:
                    sim.restore(particle)
                    current, total, discount = root, 0.0, 1.0
                    for depth in range(1, budget.horizon + 1):
                        result = sim.take(current)
                        total += discount * result.reward
                        discount *= budget.gamma
                        if result.terminated:
                            break
                        actions, value = _rank(result.obs, policy)
                        if result.truncated or not actions or depth == budget.horizon:
                            total += discount * value
                            break
                        current = actions[0]
                    trial[root] = total
                for root, value in trial.items():
                    scores[root] += value
                complete += 1
        except _OutOfBudget:
            pass
        finally:
            env.rewind(original)
        values = {root: total / complete for root, total in scores.items()} if complete else {}
        action = max(values, key=values.__getitem__) if values else roots[0]
        return SearchResult(action, values, sim.steps, sim.captures, sim.replay_steps, not values)


@dataclass(frozen=True, slots=True)
class _Node:
    location: _Location
    actions: list[int]
    depth: int
    root: int
    reward: float


# A backend may declare which states are comparable after excluding monotone resources.
DominanceKey = Callable[[EnvBackend], tuple[object, tuple[float, ...]]]


class AnytimeFrontierSearch:
    """Best-first expansion with sparse snapshots and optional safe resource pruning."""

    def __init__(self, dominance_key: DominanceKey | None = None) -> None:
        self.dominance_key = dominance_key

    def search(self, env: EnvBackend, policy: SearchPolicy, budget: SearchBudget = SearchBudget(),
               *, search_seed: int = 0) -> SearchResult:
        roots = _fallback_or_rank(env, policy, budget)
        if len(roots) == 1:
            return SearchResult(roots[0], {}, 0, 0, 0, True)
        sim = _Simulation(env, budget)
        original = sim.capture()
        scores = dict.fromkeys(roots, 0.0)
        complete = pruned = 0
        rng = random.Random(search_seed)
        try:
            for particle in range(_particle_count(env, budget)):
                env.rewind(original)
                if env.capabilities.reseed:
                    env.reseed(rng.getrandbits(63))
                location = _Location(sim.capture() if env.capabilities.reseed else original)
                frontier: list[tuple[float, int, _Node]] = []
                pareto: dict[tuple[int, int, object], list[tuple[float, ...]]] = {}
                sequence = count()
                trial: dict[int, float] = {}
                particle_limit = (particle + 1) * budget.max_steps // _particle_count(env, budget)

                def expand(node: _Node) -> None:
                    nonlocal pruned
                    depth = node.depth + 1
                    for action in node.actions:
                        if sim.steps + len(node.location.prefix) >= particle_limit:
                            raise _OutOfBudget
                        sim.restore(node.location)
                        result = sim.take(action)
                        root = node.root if node.depth else action
                        reward = node.reward + budget.gamma**node.depth * result.reward
                        actions, value = _rank(result.obs, policy) if not result.terminated else ([], 0.0)
                        estimate = reward + budget.gamma**depth * value
                        trial[root] = max(trial.get(root, -math.inf), estimate)
                        if depth >= budget.horizon or result.terminated or result.truncated or not actions:
                            continue
                        signature = (self.dominance_key(env) if self.dominance_key is not None
                                     else env.resource_dominance())
                        if signature is not None:
                            key, resources = signature
                            point = (*resources, reward)
                            previous = pareto.setdefault((root, depth, key), [])
                            if any(all(a >= b for a, b in zip(other, point, strict=True)) for other in previous):
                                pruned += 1
                                continue
                            previous[:] = [other for other in previous if not all(
                                a >= b for a, b in zip(point, other, strict=True))]
                            previous.append(point)
                        child = sim.child(node.location, action, depth)
                        heapq.heappush(frontier, (-estimate, next(sequence),
                                                  _Node(child, actions[:budget.beam_width], depth, root, reward)))

                try:
                    expand(_Node(location, roots, 0, roots[0], 0.0))
                    while frontier:
                        expand(heapq.heappop(frontier)[2])
                except _OutOfBudget:
                    pass
                if len(trial) == len(roots):
                    for root, value in trial.items():
                        scores[root] += value
                    complete += 1
        finally:
            env.rewind(original)
        values = {root: total / complete for root, total in scores.items()} if complete else {}
        action = max(values, key=values.__getitem__) if values else roots[0]
        return SearchResult(action, values, sim.steps, sim.captures, sim.replay_steps, not values, pruned)
