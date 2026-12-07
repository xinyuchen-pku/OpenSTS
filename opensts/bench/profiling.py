"""Matched local workloads for comparing environment and search pipelines."""

from contextlib import ExitStack
import ctypes as ct
from dataclasses import asdict, replace
import sys
from time import perf_counter

import numpy as np
import torch

from ..algos.search import AnytimeFrontierSearch, SearchBudget, SearchPolicy, batched_policy_adapter
from ..algos.search_pool import WarmSearchPool
from ..env.backends._stdio import StdioBackend
from ..env.backends.native_sandbox import NativeSandboxBackend, NativeVecEnv
from ..env.backends.sandbox import SandboxBackend
from ..env.base import EnvBackend, OpenSTSVecEnv, PipelinedVecEnv
from ..env.types import SeedConfig
from ..models.entity_net import EntityActorCritic
from .runner import HeuristicPolicy, ModelPolicy


def _check_steps(steps: int) -> None:
    if steps < 1:
        raise ValueError("Profiling requires at least one step")


def _throughput(env, steps: int, n: int) -> dict[str, float]:
    actions = np.zeros(n, np.int32)
    start = perf_counter()
    for batch, offset in enumerate(range(0, steps, n)):
        if batch % 3 == 0:
            env.reset(tuple(SeedConfig(batch + i) for i in range(n)))
        count = min(n, steps - offset)
        env.step(actions[:count], partial=count != n)
    elapsed = perf_counter() - start
    return {"elapsed_ms": elapsed * 1000, "steps_per_s": steps / elapsed}


def _single_throughput(env: EnvBackend, steps: int) -> dict[str, float]:
    start = perf_counter()
    for step in range(steps):
        if step % 3 == 0:
            env.reset(SeedConfig(step))
        env.step(0)
    elapsed = perf_counter() - start
    return {"elapsed_ms": elapsed * 1000, "steps_per_s": steps / elapsed}


def _snapshot_latency(env: EnvBackend, repetitions: int) -> dict[str, float]:
    env.reset(SeedConfig(0))
    snapshot = env.checkpoint()
    start = perf_counter()
    for _ in range(repetitions):
        env.checkpoint()
    middle = perf_counter()
    for _ in range(repetitions):
        env.rewind(snapshot)
    end = perf_counter()
    return {"capture_us": (middle - start) * 1e6 / repetitions,
            "rewind_and_observe_us": (end - middle) * 1e6 / repetitions}


def _raw_snapshot_latency(env: NativeVecEnv, repetitions: int) -> dict[str, float]:
    env.reset([SeedConfig(0)] * len(env))
    snapshot = ct.create_string_buffer(env.snapshot_size)
    capture, rewind = env._lib.opensts_checkpoint, env._lib.opensts_rewind
    capture(env._state, 0, snapshot)
    start = perf_counter()
    for _ in range(repetitions):
        capture(env._state, 0, snapshot)
    middle = perf_counter()
    for _ in range(repetitions):
        rewind(env._state, 0, snapshot)
    end = perf_counter()
    return {"capture_us": (middle - start) * 1e6 / repetitions,
            "rewind_us": (end - middle) * 1e6 / repetitions, "snapshot_bytes": env.snapshot_size}


def _verify_vectors(left, right, n: int) -> None:
    seeds = [SeedConfig(i) for i in range(n)]
    left_rows, right_rows = left.reset(seeds), right.reset(seeds)
    for actions in (None, np.ones(n, np.int32), np.zeros(n, np.int32), np.zeros(n - 1, np.int32)):
        if actions is not None:
            left_steps = left.step(actions, partial=len(actions) != n)
            right_steps = right.step(actions, partial=len(actions) != n)
            for a, b in zip(left_steps, right_steps, strict=True):
                assert (a.reward, a.terminated, a.truncated, a.info) == (b.reward, b.terminated, b.truncated, b.info)
        for a, b in zip(left_rows.as_tuple(), right_rows.as_tuple(), strict=True):
            assert torch.equal(a, b), "Vector observation mismatch"


def profile_environment(steps: int) -> dict[str, object]:
    _check_steps(steps)
    n = 32
    python = SandboxBackend(rng="splitmix64")
    python_vec = OpenSTSVecEnv([SandboxBackend(rng="splitmix64") for _ in range(n)])
    repetitions = min(steps, 10_000)
    with NativeSandboxBackend() as native, NativeVecEnv(n) as native_vec:
        _verify_vectors(python_vec, native_vec, n)
        python_many = _throughput(python_vec, steps, n)
        native_many = _throughput(native_vec, steps, n)
        python_one = _single_throughput(python, steps) | _snapshot_latency(python, repetitions)
        native_one = _single_throughput(native, steps) | _snapshot_latency(native, repetitions)
        raw = _raw_snapshot_latency(native_vec, repetitions)
    delay = 0.001
    host_count = 4
    with ExitStack() as stack:
        command = (sys.executable, "-m", "opensts.bench._profile_host", str(delay))
        hosts = [stack.enter_context(StdioBackend(command)) for _ in range(host_count)]
        serial, pipelined = OpenSTSVecEnv(hosts), PipelinedVecEnv(hosts)
        # Use independent vectors in the parity pass before timing both with the same four hosts.
        reference = OpenSTSVecEnv([SandboxBackend(rng="splitmix64") for _ in range(host_count)])
        _verify_vectors(reference, serial, host_count)
        _verify_vectors(reference, pipelined, host_count)
        serial_metrics = _throughput(serial, steps, host_count)
        pipelined_metrics = _throughput(pipelined, steps, host_count)
    return {"steps": steps, "snapshot_iterations": repetitions,
            "sandbox_batch": {"environments": n, "python": python_many, "native": native_many,
                              "speedup": native_many["steps_per_s"] / python_many["steps_per_s"]},
            "sandbox_single": {"python": python_one, "native": native_one, "native_memcpy": raw,
                               "speedup": native_one["steps_per_s"] / python_one["steps_per_s"]},
            "stdio": {"hosts": host_count, "host_delay_ms": delay * 1000, "serial": serial_metrics,
                      "pipelined": pipelined_metrics,
                      "speedup": pipelined_metrics["steps_per_s"] / serial_metrics["steps_per_s"]}}


def _search_metrics(result, forwards: int, elapsed_ms: float) -> dict[str, float | int]:
    return {"elapsed_ms": elapsed_ms, "expanded": result.expanded, "transitions": result.steps,
            "deduplicated": result.deduplicated, "neural_forwards": forwards}


def profile_search(steps: int, model: EntityActorCritic) -> dict[str, object]:
    _check_steps(steps)
    torch.set_num_threads(1)
    model.eval()
    planner = AnytimeFrontierSearch()
    policy = batched_policy_adapter(model)
    single = ModelPolicy(model).scores
    budget = SearchBudget(max_steps=steps, horizon=4, particles=2, beam_width=5, capture_every=1)
    baseline_budget = replace(budget, deduplicate=False)
    seeds = SeedConfig(14, search_seed=23)
    env = SandboxBackend("tier3", rng="splitmix64")
    tape = []
    obs = env.reset(seeds)
    heuristic = HeuristicPolicy()
    for _ in range(42):
        action = heuristic.choose(obs, None)
        tape.append(action)
        obs = env.step(action).obs
    # Warm up this model before measuring either evaluator.
    policy(obs)
    forwards: list[None] = []
    with model.register_forward_hook(lambda *_: forwards.append(None)):
        def direct(evaluator: SearchPolicy, limit: SearchBudget):
            forwards.clear()
            start = perf_counter()
            result = planner.search(env, evaluator, limit, search_seed=seeds.search_seed)
            elapsed = (perf_counter() - start) * 1000
            return result, _search_metrics(result, len(forwards), elapsed)

        before, baseline = direct(single, baseline_budget)
        after, accelerated = direct(policy, budget)
        # Charge worker construction plus the full tape to the cold baseline. The
        # warm run starts one decision earlier and advances each worker once.
        def create() -> SandboxBackend:
            return SandboxBackend("tier3", rng="splitmix64")

        workers = 4
        with WarmSearchPool(create, workers) as cold:
            forwards.clear()
            old = cold.search_parallel(seeds, tape, single, baseline_budget)
            old_metrics = _search_metrics(old, len(forwards), old.timing.total_ms) | asdict(old.timing)
        with WarmSearchPool(create, workers) as warm:
            warm.search_parallel(seeds, tape[:-1], policy, budget)
            forwards.clear()
            new = warm.search_parallel(seeds, tape, policy, budget)
            new_metrics = _search_metrics(new, len(forwards), new.timing.total_ms) | asdict(new.timing)

    def compare(a, b) -> dict[str, object]:
        return {"before": a, "after": b, "speedup": a["elapsed_ms"] / b["elapsed_ms"],
                "expanded_reduction": a["expanded"] - b["expanded"]}

    def outcomes_agree(a, b) -> bool:
        return (a.action == b.action and a.scores.keys() == b.scores.keys() and
                np.allclose(list(a.scores.values()), list(b.scores.values()), atol=1e-6, rtol=1e-6))

    assert new.timing.incremental_hits == workers and not new.timing.full_replays
    return {"max_transitions": steps, "horizon": budget.horizon, "particles": budget.particles,
            "action_tape_length": len(tape), "frontier": compare(baseline, accelerated),
            "parallel_cold_vs_warm": compare(old_metrics, new_metrics) | {"workers": workers},
            "frontier_outcomes_agree": outcomes_agree(before, after),
            "parallel_outcomes_agree": outcomes_agree(old, new),
            "serial_and_parallel_agree": outcomes_agree(after, new)}
