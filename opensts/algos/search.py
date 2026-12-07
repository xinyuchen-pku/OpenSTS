"""Bounded search over reversible backends, with policy fallback."""

from dataclasses import dataclass, replace
import heapq
from itertools import count
import math
import random
from time import perf_counter
from typing import Callable, Protocol, Sequence

import numpy as np
from numpy.typing import NDArray
import torch

from ..env.base import EnvBackend, TensorObservation
from ..env.types import Observation, StateSnapshot, StepResult
from ..models.entity_net import EntityActorCritic


class SearchPolicy(Protocol):
    def __call__(self, observation: Observation) -> tuple[NDArray[np.floating], float]: ...


class BatchSearchPolicy(SearchPolicy, Protocol):
    def batch_policy(self, observations: Sequence[Observation]) -> tuple[NDArray, NDArray]: ...


class _ModelSearchPolicy:
    def __init__(self, model: EntityActorCritic) -> None:
        self.model = model

    def __call__(self, observation: Observation) -> tuple[NDArray, float]:
        scores, values = self.batch_policy((observation,))
        return scores[0], float(values[0])

    @torch.inference_mode()
    def batch_policy(self, observations: Sequence[Observation]) -> tuple[NDArray, NDArray]:
        if not observations:
            return np.empty((0, 0), np.float32), np.empty(0, np.float32)
        config = self.model.config
        n = len(observations)
        entities = np.zeros((n, max(len(obs.entities) for obs in observations), config.entity_features), np.float32)
        candidates = np.zeros((n, max(len(obs.candidates) for obs in observations), config.candidate_features), np.float32)
        mask = np.zeros(candidates.shape[:2], np.bool_)
        context = np.stack([obs.context for obs in observations])
        private = np.zeros((n, config.private_features), np.float32)
        macro = np.fromiter((obs.macro_mask for obs in observations), np.bool_, count=n)
        steps = np.fromiter((obs.step_id for obs in observations), np.uint64, count=n).view(np.int64)
        for row, obs in enumerate(observations):
            entities[row, :len(obs.entities)] = obs.entities
            # Padded entity rows must not make formerly out-of-range references valid.
            current = candidates[row, :len(obs.candidates)]
            current[:] = obs.candidates
            current[current[:, 0] >= len(obs.entities), 0] = -1
            mask[row, :len(obs.candidates)] = obs.legal_mask
            if config.private_features and obs.private is not None:
                private[row] = obs.private
        tensors = TensorObservation(*(torch.from_numpy(a) for a in (entities, candidates, mask, context, private, macro, steps)))
        outputs = self.model(tensors.to(next(self.model.parameters()).device))
        return outputs.logits.cpu().numpy(), outputs.value.cpu().numpy()


def batched_policy_adapter(model: EntityActorCritic) -> BatchSearchPolicy:
    """Wrap an entity actor-critic for both single and padded batched inference."""
    return _ModelSearchPolicy(model)


@dataclass(frozen=True, slots=True)
class SearchBudget:
    max_steps: int = 96
    horizon: int = 6
    particles: int = 2
    capture_every: int = 4
    beam_width: int = 3
    max_seconds: float | None = None
    gamma: float = 0.99
    deduplicate: bool = True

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
    deduplicated: int = 0
    expanded: int = 0


def _rank(obs: Observation, policy: SearchPolicy) -> tuple[list[int], float]:
    return _rank_scores(obs, *policy(obs))


def _rank_scores(obs: Observation, scores: NDArray, value: float) -> tuple[list[int], float]:
    legal = np.flatnonzero(obs.legal_mask)
    if scores.shape != obs.legal_mask.shape or not np.isfinite(scores[legal]).all() or not math.isfinite(value):
        raise ValueError("Search policy must supply finite legal scores and a finite value")
    return legal[np.argsort(-scores[legal], kind="stable")].tolist(), float(value)


def _rank_many(observations: Sequence[Observation], policy: SearchPolicy) -> list[tuple[list[int], float]]:
    batch_policy = getattr(policy, "batch_policy", None)
    if batch_policy is None or len(observations) < 2:
        return [_rank(obs, policy) for obs in observations]
    scores, values = batch_policy(observations)
    if scores.shape != (len(observations), max(len(obs.legal_mask) for obs in observations)) or values.shape != (len(observations),):
        raise ValueError("Batched search policy returned invalid score or value shape")
    return [_rank_scores(obs, row[:len(obs.legal_mask)], value)
            for obs, row, value in zip(observations, scores, values, strict=True)]


def _retain_observation(obs: Observation) -> Observation:
    """Keep buffered policy inputs stable if a backend reuses writable arrays."""
    copies = {}
    for name in ("entities", "candidates", "legal_mask", "context", "private"):
        array = getattr(obs, name)
        if array is not None and array.flags.writeable:
            copies[name] = array.copy()
    return replace(obs, **copies) if copies else obs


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
                if (getattr(policy, "batch_policy", None) is not None
                        and sim.steps + len(roots) * budget.horizon <= budget.max_steps):
                    trial = self._batch_rollouts(sim, policy, roots, particle)
                    for root, value in trial.items():
                        scores[root] += value
                    complete += 1
                    continue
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


    @staticmethod
    def _batch_rollouts(sim: _Simulation, policy: SearchPolicy, roots: list[int], particle: _Location
                        ) -> dict[int, float]:
        totals = dict.fromkeys(roots, 0.0)
        active = [(root, root, particle) for root in roots]
        discount = 1.0
        for depth in range(1, sim.budget.horizon + 1):
            pending = []
            for root, action, location in active:
                sim.restore(location)
                result = sim.take(action)
                totals[root] += discount * result.reward
                if not result.terminated:
                    tail = None
                    if not result.truncated and depth < sim.budget.horizon and result.obs.legal_mask.any():
                        tail = _Location(sim.capture())
                    pending.append((root, _retain_observation(result.obs), tail))
            discount *= sim.budget.gamma
            active = []
            ranks = _rank_many([obs for _, obs, _ in pending], policy)
            for (root, _, location), (actions, value) in zip(pending, ranks, strict=True):
                if actions and location is not None:
                    active.append((root, actions[0], location))
                else:
                    totals[root] += discount * value
            if not active:
                break
        return totals


@dataclass(frozen=True, slots=True)
class _Node:
    location: _Location
    actions: tuple[int, ...]
    depth: int
    root: int
    reward: float
    key: object | None = None


@dataclass(frozen=True, slots=True)
class _Child:
    action: int
    reward: float
    value: float
    actions: tuple[int, ...]
    location: _Location | None
    key: object | None
    dominance: tuple[object, tuple[float, ...]] | None


# A backend may declare which states are comparable after excluding monotone resources.
DominanceKey = Callable[[EnvBackend], tuple[object, tuple[float, ...]]]


class _Frontier:
    def __init__(self, sim: _Simulation, policy: SearchPolicy, dominance_key: DominanceKey | None,
                 particle_limit: int, second_partition: tuple[int, int] | None) -> None:
        self.sim, self.policy, self.dominance_key = sim, policy, dominance_key
        self.limit, self.second_partition = particle_limit, second_partition
        self.heap: list[tuple[float, int, _Node]] = []
        self.sequence = count()
        self.scores: dict[int, float] = {}
        self.pareto: dict[tuple[int, int, object], list[tuple[float, ...]]] = {}
        self.best: dict[tuple[int, int, object], float] = {}
        self.children: dict[tuple[int, object, tuple[int, ...]], list[_Child]] = {}
        self.pruned = self.deduplicated = self.expanded = 0

    def _children(self, node: _Node) -> tuple[list[_Child], bool]:
        sim, budget = self.sim, self.sim.budget
        depth = node.depth + 1
        actions = node.actions
        if depth == 2 and self.second_partition is not None:
            partition, width = self.second_partition
            actions = actions[partition::width]
        if not actions:
            return [], True
        # Sharing successors across roots keeps separate accumulated rewards and root scores.
        cache_key = (node.depth, node.key, actions) if node.key is not None else None
        if cache_key is not None and cache_key in self.children:
            self.deduplicated += 1
            return self.children[cache_key], True
        pending = []
        complete = True
        batched = getattr(self.policy, "batch_policy", None) is not None
        for action in actions:
            try:
                if sim.steps + len(node.location.prefix) >= self.limit:
                    raise _OutOfBudget
                sim.restore(node.location)
                result = sim.take(action)
            except _OutOfBudget:
                complete = False
                break
            obs, ranking = None, None
            if result.terminated:
                ranking = [], 0.0
            elif batched:
                obs = _retain_observation(result.obs)
            else:
                ranking = _rank(result.obs, self.policy)
            location = key = dominance = None
            if depth < budget.horizon and not (result.terminated or result.truncated) and result.obs.legal_mask.any():
                key, dominance = sim.env.search_state(budget.horizon - depth, canonical=budget.deduplicate)
                if self.dominance_key is not None:
                    dominance = self.dominance_key(sim.env)
                location = sim.child(node.location, action, depth)
            pending.append((action, result.reward, obs, ranking, location, key, dominance))
        self.expanded += bool(pending)
        ranks = iter(_rank_many([obs for _, _, obs, *_ in pending if obs is not None], self.policy))
        children = []
        for action, reward, _, ranking, location, key, dominance in pending:
            ordered, value = next(ranks) if ranking is None else ranking
            children.append(_Child(action, reward, value, tuple(ordered[:budget.beam_width]), location, key, dominance))
        if complete and cache_key is not None:
            self.children[cache_key] = children
        return children, complete

    def _dominated(self, child: _Child, root: int, depth: int, reward: float) -> bool:
        if child.key is not None:
            prior = self.best.get((root, depth, child.key), -math.inf)
            if prior >= reward:
                self.deduplicated += 1
                return True
        if child.dominance is not None:
            key, resources = child.dominance
            point = (*resources, reward)
            previous = self.pareto.setdefault((root, depth, key), [])
            if any(all(a >= b for a, b in zip(other, point, strict=True)) for other in previous):
                self.pruned += 1
                return True
            previous[:] = [other for other in previous if not all(a >= b for a, b in zip(point, other, strict=True))]
            previous.append(point)
        if child.key is not None:
            self.best[root, depth, child.key] = reward
        return False

    def expand(self, node: _Node) -> bool:
        if node.key is not None and node.reward < self.best.get((node.root, node.depth, node.key), -math.inf):
            self.deduplicated += 1
            return True
        children, complete = self._children(node)
        depth = node.depth + 1
        gamma = self.sim.budget.gamma
        for child in children:
            root = node.root if node.depth else child.action
            reward = node.reward + gamma**node.depth * child.reward
            estimate = reward + gamma**depth * child.value
            self.scores[root] = max(self.scores.get(root, -math.inf), estimate)
            if child.location is None or not child.actions or self._dominated(child, root, depth, reward):
                continue
            successor = _Node(child.location, child.actions, depth, root, reward, child.key)
            heapq.heappush(self.heap, (-estimate, next(self.sequence), successor))
        return complete


class AnytimeFrontierSearch:
    """Best-first expansion with sparse snapshots and exact transposition reuse."""

    def __init__(self, dominance_key: DominanceKey | None = None) -> None:
        self.dominance_key = dominance_key

    def search(self, env: EnvBackend, policy: SearchPolicy, budget: SearchBudget = SearchBudget(),
               *, search_seed: int = 0) -> SearchResult:
        roots = _fallback_or_rank(env, policy, budget)
        if len(roots) == 1:
            return SearchResult(roots[0], {}, 0, 0, 0, True)
        result, _ = self._search(env, policy, budget, roots, search_seed)
        return result

    def _search(self, env: EnvBackend, policy: SearchPolicy, budget: SearchBudget, roots: list[int],
                search_seed: int, second_partition: tuple[int, int] | None = None
                ) -> tuple[SearchResult, list[dict[int, float]]]:
        sim = _Simulation(env, budget)
        original = sim.capture()
        trials = []
        pruned = deduplicated = expanded = 0
        rng = random.Random(search_seed)
        particles = _particle_count(env, budget)
        try:
            for particle in range(particles):
                env.rewind(original)
                if env.capabilities.reseed:
                    env.reseed(rng.getrandbits(63))
                location = _Location(sim.capture() if env.capabilities.reseed else original)
                limit = (particle + 1) * budget.max_steps // particles
                frontier = _Frontier(sim, policy, self.dominance_key, limit, second_partition)
                keep_going = frontier.expand(_Node(location, tuple(roots), 0, roots[0], 0.0))
                while keep_going and frontier.heap:
                    keep_going = frontier.expand(heapq.heappop(frontier.heap)[2])
                trials.append(frontier.scores)
                pruned += frontier.pruned
                deduplicated += frontier.deduplicated
                expanded += frontier.expanded
        finally:
            env.rewind(original)
        values = _mean_scores(roots, trials)
        action = max(values, key=values.__getitem__) if values else roots[0]
        return SearchResult(action, values, sim.steps, sim.captures, sim.replay_steps, not values,
                            pruned, deduplicated, expanded), trials


def _mean_scores(roots: list[int], trials: Sequence[dict[int, float]]) -> dict[int, float]:
    complete = [trial for trial in trials if len(trial) == len(roots)]
    return {root: sum(trial[root] for trial in complete) / len(complete) for root in roots} if complete else {}
