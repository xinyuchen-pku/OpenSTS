"""Persistent backend workers for repeated searches along the same action tape."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from queue import Empty, SimpleQueue
from time import perf_counter
from typing import Callable, Sequence

from ..env.base import EnvBackend
from ..env.protocol import encode_observation
from ..env.types import SeedConfig, StateSnapshot
from .search import AnytimeFrontierSearch, SearchBudget, SearchPolicy, SearchResult, _fallback_or_rank, _mean_scores


@dataclass(frozen=True, slots=True)
class SearchTimings:
    setup_ms: float
    incremental_hits: int
    full_replays: int
    search_ms: float
    total_ms: float
    transitions: int
    partitions: int
    setup_transitions: int


@dataclass(frozen=True, slots=True, kw_only=True)
class ParallelSearchResult(SearchResult):
    timing: SearchTimings


@dataclass(frozen=True, slots=True)
class _Cursor:
    scenario_seed: int
    action_tape: tuple[int, ...]
    root_snapshot: StateSnapshot


@dataclass(slots=True)
class _Worker:
    backend: EnvBackend | None = None
    cursor: _Cursor | None = None


class WarmSearchPool:
    """Reuse reversible backends and distribute partitions among available workers.

    Calls must be sequential. The policy must support concurrent inference when
    multiple partitions run at once. A fixed transition budget is divided among
    partitions, so capped searches can explore a different tree from serial best-first search.
    """

    def __init__(self, backend_factory: Callable[[], EnvBackend], workers: int = 4, *,
                 planner: AnytimeFrontierSearch | None = None) -> None:
        if workers < 1:
            raise ValueError("A search pool needs at least one worker")
        self._factory = backend_factory
        self._workers = [_Worker() for _ in range(workers)]
        self._executor: ThreadPoolExecutor | None = None
        self._planner = planner or AnytimeFrontierSearch()

    def __enter__(self) -> "WarmSearchPool":
        if self._executor is not None:
            raise RuntimeError("Search pool is already open")
        self._executor = ThreadPoolExecutor(max_workers=len(self._workers), thread_name_prefix="opensts-search")
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._executor is None:
            return
        self._executor.shutdown(wait=True)
        self._executor = None
        errors = []
        for worker in self._workers:
            if worker.backend is not None:
                try:
                    worker.backend.close()
                except Exception as error:
                    errors.append(error)
                finally:
                    worker.backend = worker.cursor = None
        if errors:
            raise errors[0]

    def _prepare(self, worker: _Worker, seeds: SeedConfig, tape: tuple[int, ...]
                 ) -> tuple[bytes, object | None, bool, int]:
        if worker.backend is None:
            worker.backend = self._factory()
        env = worker.backend
        if not (env.capabilities.checkpoint and env.capabilities.rewind):
            raise ValueError("Warm search workers require checkpoint and rewind support")
        cached = worker.cursor
        worker.cursor = None
        incremental = (cached is not None and cached.scenario_seed == seeds.scenario_seed
                       and tape[:len(cached.action_tape)] == cached.action_tape)
        if incremental:
            env.rewind(cached.root_snapshot)
            tail = tape[len(cached.action_tape):]
        else:
            env.reset(seeds)
            tail = tape
        for action in tail:
            env.step(action)
        obs = env.observe()
        snapshot = cached.root_snapshot if incremental and not tail else env.checkpoint()
        exact, _ = env.search_state(1 << 60)
        worker.cursor = _Cursor(seeds.scenario_seed, tape, snapshot)
        return encode_observation(obs), exact, incremental, len(tail)

    def search_parallel(self, seeds: SeedConfig | int, action_tape: Sequence[int], policy: SearchPolicy,
                        budget: SearchBudget = SearchBudget(), *, search_seed: int | None = None,
                        partition_depth: int = 1) -> ParallelSearchResult:
        if self._executor is None:
            raise RuntimeError("Open the search pool with a context manager before searching")
        if partition_depth not in (1, 2):
            raise ValueError("Partition depth must be one or two")
        start = perf_counter()
        seeds = SeedConfig(seeds) if isinstance(seeds, int) else seeds
        tape = tuple(action_tape)
        search_seed = seeds.search_seed if search_seed is None else search_seed
        setup_jobs = [self._executor.submit(self._prepare, worker, seeds, tape) for worker in self._workers]
        prepared = self._collect(setup_jobs)
        if any(row[:2] != prepared[0][:2] for row in prepared[1:]):
            for worker in self._workers:
                worker.cursor = None
            raise ValueError("Warm search workers disagree on the root state")
        hits = sum(row[2] for row in prepared)
        setup_transitions = sum(row[3] for row in prepared)
        env = self._workers[0].backend
        assert env is not None
        roots = _fallback_or_rank(env, policy, budget)
        started_search = perf_counter()
        parts = []
        if len(roots) > 1:
            split = min(budget.beam_width, 2) if partition_depth == 2 and budget.horizon >= 2 else 1
            parts = [(root, (index, split) if split > 1 else None) for root in roots for index in range(split)]
            # Keep the serial traversal when splitting would leave fewer than one step per partition.
            if len(self._workers) == 1 or budget.max_steps < len(parts):
                parts = [(None, None)]
        pending = SimpleQueue()
        for i, partition in enumerate(parts):
            limit = (i + 1) * budget.max_steps // len(parts) - i * budget.max_steps // len(parts)
            pending.put((i, partition, limit))
        deadline = None if budget.max_seconds is None else started_search + budget.max_seconds

        def work(worker: _Worker) -> list[tuple[int, SearchResult, list[dict[int, float]]]]:
            backend = worker.backend
            assert backend is not None
            results = []
            while True:
                try:
                    i, (root, second), limit = pending.get_nowait()
                except Empty:
                    return results
                seconds = None if deadline is None else deadline - perf_counter()
                if seconds is not None and seconds <= 0:
                    return results
                part_budget = replace(budget, max_steps=limit, max_seconds=seconds)
                result, trials = self._planner._search(backend, policy, part_budget, roots if root is None else [root],
                                                       search_seed, second)
                results.append((i, result, trials))

        jobs = [self._executor.submit(work, worker) for worker in self._workers[:len(parts)]]
        completed = sorted(item for group in self._collect(jobs) for item in group)
        merged: list[dict[int, float]] = []
        for _, _, trials in completed:
            for particle, trial in enumerate(trials):
                if particle == len(merged):
                    merged.append({})
                for root, value in trial.items():
                    previous = merged[particle].get(root)
                    if previous is None or value > previous:
                        merged[particle][root] = value
        values = _mean_scores(roots, merged)
        action = max(values, key=values.__getitem__) if values else roots[0]
        steps = sum(result.steps for _, result, _ in completed)
        end = perf_counter()
        timing = SearchTimings((started_search - start) * 1000, hits, len(self._workers) - hits,
                               (end - started_search) * 1000, (end - start) * 1000,
                               steps + setup_transitions, len(completed), setup_transitions)
        return ParallelSearchResult(action, values, steps,
                                    sum(result.captures for _, result, _ in completed),
                                    sum(result.replay_steps for _, result, _ in completed), not values,
                                    sum(result.pruned for _, result, _ in completed),
                                    sum(result.deduplicated for _, result, _ in completed),
                                    sum(result.expanded for _, result, _ in completed), timing=timing)

    @staticmethod
    def _collect(jobs):
        # Drain every submitted task before surfacing an error so later calls never race old work.
        results, errors = [], []
        for job in jobs:
            try:
                results.append(job.result())
            except Exception as error:
                errors.append(error)
        if errors:
            raise errors[0]
        return results
