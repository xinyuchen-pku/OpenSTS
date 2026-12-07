from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
import pytest
import torch

from opensts.algos.search import AnytimeFrontierSearch, SearchBudget, ValueGuidedRolloutSearch, batched_policy_adapter
from opensts.algos.search_pool import WarmSearchPool
from opensts.bench.runner import HeuristicPolicy, ModelPolicy
from opensts.cli import sandbox_model
from opensts.env.backends._stdio import StdioBackend
from opensts.env.backends.native_sandbox import NativeSandboxBackend, NativeVecEnv
from opensts.env.backends.rust_core import ReplayEquivalenceHarness
from opensts.env.backends.sandbox import SandboxBackend
from opensts.env.backends.sts2_csharp import STS2CSharpBackend, STS2Config
from opensts.env.base import OpenSTSVecEnv, PipelinedVecEnv
from opensts.env.native import build_native_library
from opensts.env.protocol import RemoteError, encode_observation
from opensts.env.types import ReplaySpec, SeedConfig


def assert_tensors_equal(a, b):
    for left, right in zip(a.as_tuple(), b.as_tuple(), strict=True):
        assert torch.equal(left, right)


def assert_results_equal(a, b):
    assert encode_observation(a.obs) == encode_observation(b.obs)
    assert (a.reward, a.terminated, a.truncated, a.info) == (b.reward, b.terminated, b.truncated, b.info)


def test_pipelined_subprocess_parity_and_wall_clock_speedup():
    command = (sys.executable, "-m", "opensts.bench._profile_host", "0.012")
    seeds = [SeedConfig(i) for i in range(4)]
    with ExitStack() as stack:
        hosts = [stack.enter_context(StdioBackend(command, short_step=i % 2 == 0)) for i in range(4)]
        serial, pipelined = OpenSTSVecEnv(hosts), PipelinedVecEnv(hosts)

        def run(vec):
            rows, timings, results = [], [], []
            for _ in range(3):
                view = vec.reset(seeds)
                rows.append(view.clone())
                for actions in ([1, 1, 0, 0], [0, 0, 0, 0], [0, 0]):
                    start = perf_counter()
                    replies = vec.step(actions, partial=len(actions) != 4)
                    if len(actions) == 4:
                        timings.append(perf_counter() - start)
                    results.extend(replies)
                    rows.append(view.clone())
            return rows, results, float(np.median(timings))

        slow_rows, slow_results, serial_seconds = run(serial)
        fast_rows, fast_results, pipelined_seconds = run(pipelined)
        for a, b in zip(slow_rows, fast_rows, strict=True):
            assert_tensors_equal(a, b)
        for a, b in zip(slow_results, fast_results, strict=True):
            assert_results_equal(a, b)
        assert serial_seconds / pipelined_seconds > 2.2, (serial_seconds, pipelined_seconds)


def test_nonblocking_framed_receive_and_recover_after_remote_error(tmp_path):
    fixture = Path(__file__).with_name("fake_host.py")
    # Delay between header/body chunks guarantees a readable fd can hold only part of the reply.
    source = fixture.read_text().replace(
        "        sys.stdout.buffer.write(json.dumps(meta).encode() + b\"\\n\" + frame)",
        "        import time\n"
        "        sys.stdout.buffer.write(json.dumps(meta).encode() + b'\\n' + frame[:2])\n"
        "        sys.stdout.buffer.flush()\n"
        "        time.sleep(0.015)\n"
        "        sys.stdout.buffer.write(frame[2:])",
    )
    script = tmp_path / "fragmented.py"
    script.write_text(source)
    with ExitStack() as stack:
        hosts = [stack.enter_context(StdioBackend((sys.executable, str(script)))) for _ in range(2)]
        env = PipelinedVecEnv(hosts)
        with pytest.raises(RemoteError, match="fixture seed"):
            env.reset((SeedConfig(-1), SeedConfig(0)))
        view = env.reset((SeedConfig(1), SeedConfig(2)))
        assert view.step_id.tolist() == [0, 0]
        hosts[0].send_step(0)
        with pytest.raises(RuntimeError, match="pending"):
            hosts[0].send_reset(SeedConfig(3))
        assert hosts[0].recv_step().obs.step_id == 1
        assert hosts[1].observe().step_id == 0


def test_in_process_fallback_and_compact_v3_host_environment(tmp_path):
    seeds = (SeedConfig(1), SeedConfig(2))
    plain = OpenSTSVecEnv([SandboxBackend(), SandboxBackend()])
    fallback = PipelinedVecEnv([SandboxBackend(), SandboxBackend()])
    a, b = plain.reset(seeds), fallback.reset(seeds)
    for left, right in zip(plain.step([0, 0]), fallback.step([0, 0]), strict=True):
        assert_results_equal(left, right)
    assert_tensors_equal(a, b)

    fixture = Path(__file__).with_name("fake_host.py")
    script = tmp_path / "flags.py"
    script.write_text("import os, runpy, sys\n"
                      "names = ('CREATURE_CACHE', 'MAP_CACHE', 'COMPACT_OBSERVATION', 'SHORT_STEP')\n"
                      "assert [os.environ['OPENSTS_' + name] for name in names] == ['0', '1', '0', '0']\n"
                      "runpy.run_path(sys.argv[1], run_name='__main__')\n")
    cfg = STS2Config(game_dir=tmp_path, host=Path(sys.executable), host_args=(str(script), str(fixture)),
                     creature_cache=False, map_cache=True, compact_observation=False, short_step=False)
    with STS2CSharpBackend(cfg) as host:
        assert host.reset(seeds[0]).step_id == 0
        assert host.step(0).obs.step_id == 1


@pytest.fixture(scope="module")
def native_library(tmp_path_factory):
    if not (shutil.which("clang++") or shutil.which("g++")):
        pytest.skip("A C++17 compiler is required for native acceleration tests")
    directory = tmp_path_factory.mktemp("native-library")
    library = build_native_library(directory)
    original_time = library.stat().st_mtime_ns
    assert build_native_library(directory) == library
    assert library.stat().st_mtime_ns == original_time
    return library


@pytest.mark.parametrize("tier,seed,floors", [("tier1", 1, 1), ("tier2", 14, 5), ("tier3", 14, 15)])
def test_native_exact_rules_on_complete_tiers_and_replay(native_library, tier, seed, floors):
    seeds = SeedConfig(seed, 6, 22)
    reference = SandboxBackend(tier, rng="splitmix64")
    obs = reference.reset(seeds)
    tape = []
    heuristic = HeuristicPolicy()
    while obs.legal_mask.any():
        tape.append(heuristic.choose(obs, None))
        result = reference.step(tape[-1])
        obs = result.obs
    assert result.terminated and not result.truncated and result.info["win"] and result.info["floor"] == floors
    with NativeSandboxBackend(tier, library=native_library) as native:
        report = ReplayEquivalenceHarness().verify(reference, native, seeds, tape, capture_every=5)
        assert report.decisions == len(tape)
        assert report.outcomes[-1] == (result.reward, True, False, True, floors)
        reference.reset(seeds)
        native.reset(seeds)
        choices, cards = set(), set()
        for action in tape:
            a, b = reference.step(action), native.step(action)
            assert_results_equal(a, b)
            choices.add(b.info["choice"])
            cards.add(b.info.get("card"))
        if tier == "tier3":
            assert {"card", "end", "potion", "reward", "rest", "upgrade"} <= choices
            assert {"Glass Lance", "Tempered Arc", "Mirror Guard", "Spark Knot"} <= cards


@pytest.mark.parametrize("stratum", [None, 0, 1, 2])
def test_native_reseed_and_truncation(native_library, stratum):
    seed = SeedConfig(-7)
    python = SandboxBackend("tier3", stratum=stratum, max_steps=2, rng="splitmix64")
    with NativeSandboxBackend("tier3", stratum=stratum, max_steps=2, library=native_library) as native:
        assert encode_observation(native.reset(seed)) == encode_observation(python.reset(seed))
        a, b = python.checkpoint(), native.checkpoint()
        with pytest.raises(ValueError, match="Snapshot"):
            native.rewind(a)
        for hidden in (3, 184, 2**66 + 17):
            assert encode_observation(python.replay(ReplaySpec(a, (0,), hidden))) == encode_observation(
                native.replay(ReplaySpec(b, (0,), hidden)))
            one = native.observe()
            p, n = python.step(0), native.step(0)
            assert_results_equal(p, n)
            assert n.truncated and not n.terminated and not n.obs.legal_mask.any()
            assert one.step_id == 1 and one.legal_mask.any() and not one.entities.flags.writeable
        native.rewind(b)
        assert native.observe().step_id == 0


def test_native_batch_zero_copy_guards_and_throughput(native_library):
    n = 32
    seeds = [SeedConfig(row) for row in range(n)]
    reference = OpenSTSVecEnv([SandboxBackend(rng="splitmix64") for _ in range(n)])
    with NativeVecEnv(n, library=native_library) as native:
        with pytest.raises(RuntimeError, match="Reset"):
            native.step([0] * n)
        a, b = reference.reset(seeds), native.reset(seeds)
        assert_tensors_equal(a, b)
        assert b.entities.data_ptr() == native.observe().entities.ctypes.data
        original = native.checkpoint(1)
        assert 0 < native.snapshot_size <= 2048
        with pytest.raises(ValueError, match="Illegal"):
            native.step([0] * (n - 1) + [499])
        assert_tensors_equal(a, b)
        for ra, rb in zip(reference.step([0, 0], partial=True), native.step(np.zeros(2, np.int32), partial=True), strict=True):
            assert_results_equal(ra, rb)
        assert_tensors_equal(a, b)
        with pytest.raises(ValueError, match="Snapshot"):
            native.rewind(original, 2)
        native.reseed(4, 1)
        native.rewind(original, 1)
        assert encode_observation(native.observe(1)) == encode_observation(SandboxBackend(rng="splitmix64").reset(seeds[1]))
        native.reset_at(0, seeds[0])
        assert b.step_id.tolist() == [0] * n
        actions = np.zeros(n, np.int32)
        start = perf_counter()
        for batch in range(2400):
            if batch % 3 == 0:
                native.reset(seeds)
            native.step(actions)
        assert 2400 * n / (perf_counter() - start) > 300_000
    with NativeSandboxBackend(library=native_library) as single:
        start = perf_counter()
        for step in range(15_000):
            if step % 3 == 0:
                single.reset(seeds[0])
            single.step(0)
        assert 15_000 / (perf_counter() - start) > 100_000


def test_warm_pool_incremental_prefix_and_exact_partition_reduction():
    class TrackedSandbox(SandboxBackend):
        def __init__(self):
            super().__init__(rng="splitmix64")
            self.resets = 0
            self.closed = False

        def reset(self, seeds):
            self.resets += 1
            return super().reset(seeds)

        def close(self):
            self.closed = True

    created = []

    def factory():
        env = TrackedSandbox()
        created.append(env)
        return env

    seeds = SeedConfig(8, search_seed=17)
    budget = SearchBudget(max_steps=4000, horizon=3, particles=2, beam_width=5, capture_every=1)
    policy = HeuristicPolicy().scores
    with WarmSearchPool(factory, 4) as pool, WarmSearchPool(lambda: SandboxBackend(rng="splitmix64"), 1) as serial:
        first = pool.search_parallel(seeds, [1], policy, budget, partition_depth=2)
        assert first.timing.full_replays == 4 and first.timing.setup_transitions == 4
        assert first.timing.partitions >= 4
        next_seeds = replace(seeds, action_seed=7, search_seed=18)
        second = pool.search_parallel(next_seeds, [1, 0], policy, budget, partition_depth=2)
        assert second.timing.incremental_hits == 4 and second.timing.full_replays == 0
        assert second.timing.setup_transitions == 4 and second.timing.transitions == second.steps + 4
        assert second.timing.setup_ms + second.timing.search_ms == pytest.approx(second.timing.total_ms)
        assert {env.resets for env in created} == {1}
        expected = serial.search_parallel(next_seeds, [1, 0], policy, budget)
        assert second.action == expected.action and second.scores == expected.scores
        changed = pool.search_parallel(seeds, [0], policy, budget)
        assert changed.timing.incremental_hits == 0 and changed.timing.full_replays == 4
        assert {env.resets for env in created} == {2}
    assert len(created) == 4 and all(env.closed for env in created)


def test_warm_pool_checks_root_agreement():
    envs = iter([SandboxBackend(stratum=0), SandboxBackend(stratum=2)])
    with WarmSearchPool(lambda: next(envs), 2) as pool:
        with pytest.raises(ValueError, match="disagree on the root state"):
            pool.search_parallel(11, (), HeuristicPolicy().scores)


def test_transposition_reduces_expansions_without_losing_a_root_score():
    env = SandboxBackend(rng="splitmix64")
    initial = encode_observation(env.reset(SeedConfig(1)))
    planner = AnytimeFrontierSearch()
    budget = SearchBudget(max_steps=1500, horizon=3, particles=2, gamma=1, beam_width=6, capture_every=1)
    policy = HeuristicPolicy().scores
    baseline = planner.search(env, policy, replace(budget, deduplicate=False))
    accelerated = planner.search(env, policy, budget)
    assert accelerated.action == baseline.action and accelerated.scores == baseline.scores
    assert accelerated.deduplicated > 0 and baseline.deduplicated == 0
    assert accelerated.expanded < baseline.expanded and accelerated.steps < baseline.steps
    assert encode_observation(env.observe()) == initial


def test_transposition_only_ignores_discard_order_outside_the_shuffle_horizon():
    env = SandboxBackend(rng="splitmix64")
    env.reset(SeedConfig(1))
    env.state.discard = [0, 1]
    near, distant = env.search_state(1)[0], env.search_state(2)[0]
    env.state.discard.reverse()
    assert env.search_state(1)[0] == near
    assert env.search_state(2)[0] != distant


@pytest.mark.parametrize("planner", [AnytimeFrontierSearch(), ValueGuidedRolloutSearch()])
def test_batched_model_policy_matches_single_inference_and_uses_fewer_forwards(planner):
    torch.manual_seed(77)
    model = sandbox_model().eval()
    batch = batched_policy_adapter(model)
    single = ModelPolicy(model).scores
    env = SandboxBackend(rng="splitmix64")
    first = env.reset(SeedConfig(1))
    second = env.step(1).obs
    compact_second = replace(second, entities=second.entities[:5], candidates=second.candidates[:5],
                             legal_mask=second.legal_mask[:5])
    logits, values = batch.batch_policy([first, compact_second])
    for i, obs in enumerate((first, compact_second)):
        expected_logits, expected_value = single(obs)
        np.testing.assert_allclose(logits[i, :len(expected_logits)], expected_logits, atol=1e-6)
        assert values[i] == pytest.approx(expected_value, abs=1e-6)
    assert np.isneginf(logits[1, 5:]).all()

    initial = encode_observation(env.reset(SeedConfig(1)))
    budget = SearchBudget(max_steps=1000, horizon=3, particles=2, beam_width=5, capture_every=1)
    forwards = []
    with model.register_forward_hook(lambda _model, args, _out: forwards.append(len(args[0].step_id))):
        expected = planner.search(env, single, budget, search_seed=8)
        assert max(forwards) == 1
        count = len(forwards)
        forwards.clear()
        actual = planner.search(env, batch, budget, search_seed=8)
    assert max(forwards) > 1 and len(forwards) < count
    assert actual.action == expected.action and actual.scores == pytest.approx(expected.scores, abs=1e-6)
    assert encode_observation(env.observe()) == initial


def test_warm_pool_keeps_subprocesses_open_across_calls():
    command = (sys.executable, str(Path(__file__).with_name("fake_host.py")))
    processes = []

    def create():
        backend = StdioBackend(command)
        processes.append(backend._process)
        return backend

    seeds = SeedConfig(8, search_seed=21)
    policy = HeuristicPolicy().scores
    budget = SearchBudget(max_steps=300, horizon=2, particles=2, beam_width=3, capture_every=1)
    with WarmSearchPool(create, 2) as pool:
        pool.search_parallel(seeds, [1], policy, budget)
        result = pool.search_parallel(seeds, [1, 0], policy, budget)
        assert len(processes) == 2 and all(process.poll() is None for process in processes)
        assert result.timing.incremental_hits == 2 and result.timing.full_replays == 0
        reference = SandboxBackend()
        reference.reset(seeds)
        reference.step(1)
        reference.step(0)
        expected = AnytimeFrontierSearch().search(reference, policy, budget, search_seed=seeds.search_seed)
        assert (result.action, result.scores) == (expected.action, expected.scores)
    assert all(process.poll() is not None for process in processes)
