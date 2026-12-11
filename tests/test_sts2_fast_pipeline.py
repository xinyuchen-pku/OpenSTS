import hashlib
import json
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from multiprocessing import shared_memory
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
from time import monotonic
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch

from fake_sts2_binary_host import PLAYER_SNAPSHOT, frame
from opensts.algos.muon import Muon, PartitionedOptimizer, _orthogonalize_batch, orthogonalize
from opensts.env.backends.sts2_csharp import (TURBO_FLAGS, STS2BinaryConfig, STS2BinaryHost,
                                               STS2LaneError, STS2PipelinedVecEnv, STS2Runtime)
from opensts.env.backends.sts2_protocol import STS2HostError, pack_frame_into, parse_sts2_frame
from opensts.env.shm_ring import OBS_FIELDS, ROLLOUT_TOKEN, RolloutShmRing, observation_fields, rollout_fields
from opensts.models.ema import ExponentialMovingAverage
from opensts.models.sts2_entity_transformer import STS2EntityTransformer, STS2ModelConfig, STS2PolicyOutput
from opensts.trainers.fast_ddp_trainer import (FastSTS2Config, LocalActors, RolloutStagingCache, _minibatch_counts,
                                              _tensor_batch, _warmup_compiled_learner, archive_checkpoint,
                                              collect_statistics, evaluate, masked_ppo_loss, ppo_update)
from opensts.trainers.gpu_policy_server import GPUInferenceServer
from opensts.trainers.sts2_rollout import (MAP, MODE_COMBAT, MODE_RUN, ActorSettings, CPUInference, INFER,
                                           MAX_CONSECUTIVE_LANE_FAILURES, RECOVER, RolloutActor,
                                           encounter_weight, gaussian_advantage, rollout_advantages)
from opensts.viz.web.server import Dashboard


@pytest.fixture
def runtime(tmp_path):
    manifest = tmp_path / "runtime.json"
    manifest.write_text(json.dumps({"dotnet": sys.executable, "dll": str(Path(__file__).with_name("fake_sts2_binary_host.py")),
                                    "game_dir": "."}))
    return manifest, STS2Runtime.resolve(manifest)


def test_runtime_manifest_arguments(runtime, tmp_path):
    manifest, script = runtime
    assert script.args == () and script.command == (script.dotnet, script.dll)
    assembly = tmp_path / "Fixture.DlL"
    assembly.touch()
    resolved = STS2Runtime.resolve(dotnet=sys.executable, dll=assembly)
    assert resolved.command == (resolved.dotnet, str(assembly.resolve()), "serve")
    config = json.loads(manifest.read_text()) | {"dll": assembly.name}
    for args, expected in (([], ()), (["serve", "--test"], ("serve", "--test"))):
        manifest.write_text(json.dumps(config | {"args": args}))
        assert STS2Runtime.resolve(manifest).command[2:] == expected
    for args in ("serve", [1], None):
        manifest.write_text(json.dumps(config | {"args": args}))
        with pytest.raises(ValueError, match="args must be a list of strings"):
            STS2Runtime.resolve(manifest)


@pytest.mark.parametrize("version", range(12, 24))
def test_binary_versions_and_pack(version):
    data = bytearray(frame(version, snapshots=True))
    observation = parse_sts2_frame(data)
    assert observation.header.shape == (34,)
    assert (observation.decision_kind, observation.num_actions, observation.done, observation.victory,
            observation.act, observation.floor, observation.hp, observation.max_hp, observation.gold,
            observation.in_combat, observation.combats_won, observation.steps, observation.stuck) == (
                4, 3, False, False, 1, 7, 11, 15, 25, True, 0, 0, False)
    backing = np.frombuffer(data, dtype="u1")
    assert all(np.shares_memory(backing, column) for column in
               (observation.tok_ints, observation.tok_feats, observation.tok_priv, observation.cand_ints))
    assert np.shares_memory(backing, observation.cand_feats) == (version >= 19)
    if version <= 18:
        assert (observation.cand_feats[:, 8:] == 0).all()
    assert observation.labels[2] == "third" and observation.extra["combat"] == {"room": "Boss"}
    outputs = [np.empty(width, dtype=dtype) for width, dtype in
               ((34, "i4"), (10, "i4"), (40, "f4"), (2, "?"), (20, "i4"), (48, "f4"), (4, "?"))]
    pack_frame_into(observation, *outputs, 2, 4, vocab_size=9)
    assert outputs[0][2:4].tolist() == [2, 3]
    assert outputs[1].reshape(2, 5)[:, 1].tolist() == [0, 8]
    assert outputs[4].reshape(4, 5)[:, 3].tolist() == [0, 8, 4, 0]
    assert outputs[6].tolist() == [True, True, True, False]
    assert not outputs[5].reshape(4, 12)[3].any()
    with pytest.raises(STS2HostError):
        parse_sts2_frame(data[:-1])
    with pytest.raises(STS2HostError, match="bad"):
        parse_sts2_frame(b"\xff\xff\xff\xffbad")


def test_binary_requests(runtime, monkeypatch):
    monkeypatch.setenv("FAKE_STS2_SPLIT", "1")
    monkeypatch.delenv("DOTNET_TieredPGO", raising=False)
    monkeypatch.delenv("DOTNET_TC_QuickJitForLoops", raising=False)
    config = STS2BinaryConfig(snapshots=True, allow_checkpoints=True, compact_observation=False)
    with STS2BinaryHost(runtime[1], config) as host:
        first = host.reset("EVAL000")
        assert not first.in_combat and first.extra == {"snapshot": PLAYER_SNAPSHOT}
        combat = host.step(0)
        assert combat.in_combat and combat.steps == 1
        assert combat.extra == {"combat": {"room": "Boss", "encounter": "fixture", "act": 0, "floor": 8}}
        timing = host.timing(clear=True, observe_phases=True)
        assert timing["short"] and timing["clear"] and timing["observe_phases"]
        assert all(timing["reset"][key] is True for key in TURBO_FLAGS)
        assert timing["reset"]["compact_observation"] is False
        assert [timing["reset"][key] for key in ("mode", "character", "ascension")] == ["run", "IRONCLAD", 10]
        assert timing["environment"] == {"STS2_CREATURE_CACHE": "1", "STS2_MAP_CACHE": "1",
            "STS2_GAME_DIR": runtime[1].game_dir, "STS2_NO_PERF": "1", "DOTNET_PROCESSOR_COUNT": "1",
            "DOTNET_GCServer": "0", "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
            "DOTNET_TieredPGO": "1", "DOTNET_TC_QuickJitForLoops": "1", "OPENSTS_FAST_RESET_REUSE": "1"}
        assert "fast_reset_reuse" not in timing["reset"]
        snapshot = host.checkpoint()
        assert host.step(1).steps == 2
        assert host.rewind(snapshot).steps == 1
        with pytest.raises(STS2HostError, match="illegal action"):
            host.step(20)
        assert host.step(1).steps == 2
    monkeypatch.setenv("DOTNET_TieredPGO", "0")
    with STS2BinaryHost(runtime[1], replace(config.stock(), character="SILENT", ascension=5, fast_reset_reuse=3)) as host:
        host.request("reset", seed="EVAL000", ascension=2)
        host.step(0)
        timing = host.timing()
        assert not timing["short"] and all(timing["reset"][key] is False for key in TURBO_FLAGS)
        assert timing["reset"]["character"] == "SILENT" and timing["reset"]["ascension"] == 2
        assert timing["environment"]["DOTNET_TieredPGO"] == "0"
        assert timing["environment"]["OPENSTS_FAST_RESET_REUSE"] == "3"
        assert timing["reset"]["fast_reset_reuse"] == 3


def test_four_subprocesses_step_concurrently(runtime, monkeypatch):
    monkeypatch.setenv("FAKE_STS2_DELAY", "0.15")
    with STS2PipelinedVecEnv(runtime[1], num_envs=4) as env:
        assert len(env.reset(["a", "b", "c", "d"])) == 4
        started = monotonic()
        assert [frame.steps for frame in env.step([0, 1, 0, 2])] == [1] * 4
        parallel = monotonic() - started
        started = monotonic()
        assert [host.step(1).steps for host in env.hosts] == [2] * 4
        serial = monotonic() - started
        assert parallel < serial * 0.7


def test_pipeline_reads_a_queued_reset_after_learner_pause(runtime):
    with STS2PipelinedVecEnv(runtime[1]) as env:
        env.send(0, "reset", {"seed": "EVAL000"})
        assert env._selector.select(5)  # Leave the complete fixture response queued.
        env.hosts[0]._deadline = monotonic() - 1
        assert env.poll_ready(0)[0].num_actions == 3


def test_exchange_reports_failed_lane_without_losing_sibling_reply(runtime):
    with STS2PipelinedVecEnv(runtime[1], num_envs=2) as env:
        broken, sibling = env.hosts
        env.reset(["a", "b"])
        with pytest.raises(STS2HostError, match="illegal action") as failure:
            env.exchange({0: ("step", {"action": 99}), 1: ("step", {"action": 0})})
        assert isinstance(failure.value, STS2LaneError) and failure.value.lane == 0
        assert 0 not in env._pending
        env.respawn_lane(0)
        assert env.hosts[0] is not broken and broken._process.poll() is not None
        assert env.hosts[1] is sibling and sibling._process.poll() is None
        replies = failure.value.replies.copy()
        while env._pending:
            replies.update(env.poll_ready())
        assert list(replies) == [1] and replies[1].steps == 1
        assert env.exchange({0: ("reset", {"seed": "fresh"}), 1: ("step", {"action": 0})})[1].steps == 2


def test_ring_storage_cleanup_and_gae():
    assert ROLLOUT_TOKEN.size == 16
    with RolloutShmRing(2, 5, max_tokens=4, max_actions=3) as ring:
        name = ring.spec.name
        with RolloutShmRing.attach(ring.spec) as writer:
            rows = writer.slot(1, 3)
            rows["action"][:] = [1, 2, 2]
            rows["reward"][:] = [2, 1, 3]
            rows["done"][:] = [False, True, False]
            rows["episode_end"][:] = [False, True, True]
            rows["lane_id"][:] = [0, 1, 0]
            rows["value"][:] = [0, 0, 1]
            rows["next_value"][:] = [1, 20, 4]
            reader = ring.slot(1, 3)
            assert reader["action"].tolist() == [1, 2, 2]
            assert np.shares_memory(reader["action"], ring.arrays["action"])
            gaussian_advantage(reader, 3, 2, 0.5, 1.0)
            np.testing.assert_allclose(reader["advantage"], [4.5, 1, 4])
            del rows, reader
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=name)


@pytest.mark.parametrize("bins", (0, 9))
def test_static_policy_ppo_optimizer_ema_and_retention(tmp_path, bins):
    torch.set_num_threads(1)
    config = STS2ModelConfig(d_model=16, n_layers=1, n_heads=2, max_tokens=4, max_actions=3, value_bins=bins)
    model = STS2EntityTransformer(config)
    optimizer = PartitionedOptimizer(model)
    assert set(optimizer.optimizers) == {"muon", "adamw"}
    ema = ExponentialMovingAverage(model, 0.999)
    before = model.action_head.weight.detach().clone()
    rows = {key: np.empty((2, *shape), dtype=dtype) for key, (dtype, shape)
            in observation_fields(config.max_tokens, config.max_actions).items()}
    obs = parse_sts2_frame(frame(23))
    for row in range(2):
        pack_frame_into(obs, *(rows[key][row] for key in OBS_FIELDS), 4, 3)
    rows["cand_mask"][0, 1:] = False
    rows["cand_mask"][1] = False
    compiled = torch.compile(model, backend="eager", fullgraph=True, dynamic=False)
    output = compiled(*(torch.from_numpy(rows[field]) for field in OBS_FIELDS))
    assert output.logits.shape == (2, 3) and output.value.shape == (2,)
    assert (output.logits.softmax(-1)[:, 1:] == 0).all()
    returns = torch.tensor([1.0, -1.0])
    cfg = FastSTS2Config(str(tmp_path), minibatch=2, model=config)
    loss, _ = masked_ppo_loss(output, torch.tensor([0, 0]), torch.zeros(2), returns, returns,
                              torch.tensor([True, False]), cfg, model.value_targets(returns) if bins else None)
    loss.backward()
    optimizer.step()
    ema.update(model)
    assert not torch.equal(before, model.action_head.weight)
    assert ema.updates == 1
    old = archive_checkpoint(tmp_path, 1, {"raw": model.state_dict(), "ema": ema.state_dict(),
                                           "optimizer": optimizer.state_dict(), "rng": torch.get_rng_state()})
    original = hashlib.sha256(old.read_bytes()).digest()
    with pytest.raises(FileExistsError):
        archive_checkpoint(tmp_path, 1, {})
    new = archive_checkpoint(tmp_path, 2, {})
    with pytest.raises((AttributeError, TypeError)):
        archive_checkpoint(tmp_path, 3, {"invalid": lambda: None})
    assert not (tmp_path / "checkpoints" / "ckpt-v000003.pt").exists()
    assert (tmp_path / "latest.pt").resolve() == new
    assert hashlib.sha256(old.read_bytes()).digest() == original
    assert set(torch.load(old, weights_only=True)) == {"raw", "ema", "optimizer", "rng"}


@pytest.mark.parametrize("overlap", (False, True))
def test_train_cli_and_dashboard(runtime, tmp_path, overlap):
    run = tmp_path / "arm-baseline"
    config = tmp_path / "train.json"
    versions = 4 if overlap else 2
    config.write_text(json.dumps({"runtime_manifest": runtime[0].name, "run_dir": str(run), "actors": 2,
        "envs_per_actor": 2, "batch_steps": 64, "minibatch": 16, "epochs": 1, "total_steps": 64 * versions,
        "overlap_collect": overlap,
        "failure_restart_frac": 0.25, "worker_timeout": 15, "eval_every_s": 0, "eval_runs": 48,
        "model": {"vocab_size": 128, "d_model": 16, "n_layers": 1, "n_heads": 2, "max_tokens": 8, "max_actions": 4}}))
    result = subprocess.run([sys.executable, "-m", "opensts.cli", "train-sts2", "--config", str(config),
                             "--clip-high", "0.28", "--value-bins", "51", "--value-min", "-4",
                             "--value-max", "8", "--value-sigma", "0.25"], capture_output=True, text=True, timeout=45)
    assert result.returncode == 0, result.stdout + result.stderr
    logs = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [row["total_steps"] for row in logs] == [64 * v for v in range(1, versions + 1)]
    assert all(row["local_steps"] == 64 and row["remote_used"] == 0 for row in logs)
    assert [row["lag"] for row in logs] == [0] + [int(overlap)] * (versions - 1)
    assert [row["stale_steps"] for row in logs] == [0] + [64 * overlap] * (versions - 1)
    assert logs[-1]["optimizer_steps"] > logs[0]["optimizer_steps"] > 0
    assert logs[-1]["failure_pool_size"] and logs[-1]["failure_restarts"] and logs[-1]["failure_restart_win_rate"] > 0
    assert all(row["run_episodes"] > 0 and row["floor_p90"] == row["run_floor_max"] == 11 for row in logs)
    evaluation = json.loads((run / "eval.jsonl").read_text())
    assert set(evaluation) == {"version", "total_steps", "time", "runs", "win_rate", "stuck", "floor_mean", "floor_median",
                               "floor_p90", "floor_max", "reach_act1_boss", "reach_act2_boss", "reach_act2",
                               "reach_act3", "seed_results", "cards", "relics", "events", "rest", "shop",
                               "encounters", "bosses", "deaths", "deck_at"}
    assert [row["seed"] for row in evaluation["seed_results"]] == [f"EVAL{i:03d}" for i in range(48)]
    assert evaluation["runs"] == 48 and evaluation["stuck"] == 0
    assert evaluation["win_rate"] == evaluation["reach_act2"] == 0.5
    assert evaluation["reach_act3"] == 0
    assert evaluation["floor_median"] == evaluation["floor_p90"] == evaluation["floor_max"] == 11
    assert json.loads((run / "status.json").read_text())["state"] == "completed"
    recorded = json.loads((run / "config.json").read_text())
    assert recorded["per_device_minibatch"] == 16
    assert recorded["clip_high"] == 0.28
    assert [recorded["model"][key] for key in ("value_bins", "value_min", "value_max", "value_sigma")] == [51, -4, 8, .25]
    files = sorted((run / "checkpoints").glob("*.pt"))
    assert [file.name for file in files] == [f"ckpt-v{v:06d}.pt" for v in range(1, versions + 1)]
    assert all(torch.load(file, weights_only=True)["optimizer"]["muon"]["state"] for file in files)
    dashboard = Dashboard(run)
    series = dashboard.api("/api/series", {})["arms"][0]["series"]
    assert series["sps"][-1][0] == 64 * versions and series["win_rate"][-1] == (64 * versions, 0.5)
    assert dashboard.api("/api/overview", {})["arms"]


def test_profile_cli(runtime):
    result = subprocess.run([sys.executable, "-m", "opensts.cli", "profile-sts2", "--runtime-manifest",
                             str(runtime[0]), "--steps", "12"], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["matched_trace"] and report["steps_per_trial"] == 12
    assert len(report["trials"]["stock"]) == len(report["trials"]["turbo"]) == 2
    assert report["observe_phases"]["turbo"]["timing"]["observe_phases"]


def test_remote_collector_rank_ports_and_worker_round_robin(monkeypatch, tmp_path):
    from unittest.mock import Mock

    from opensts.trainers import sts2_remote

    config = FastSTS2Config(str(tmp_path), devices="0,1,2,3", remote_port=24000,
                            remote_token_file="unused", remote_actors=5)
    listener = Mock()
    create_server = Mock(return_value=listener)
    monkeypatch.setattr(sts2_remote.socket, "create_server", create_server)
    monkeypatch.setattr(sts2_remote, "read_token", lambda _: b"test-token")
    monkeypatch.setattr(sts2_remote.RemoteCollectorServer, "_accept", lambda self: None)
    for rank in range(4):
        options = {"rank": rank} if rank else {}
        with sts2_remote.RemoteCollectorServer(config, **options) as server:
            create_server.assert_called_with((config.remote_bind, 24000 + rank))
            assert server.capacity == 2
            first_remote = config.actors * 4
            assert list(server.seat_range) == [first_remote + rank * 2, first_remote + rank * 2 + 1]
            assert server.next_id == first_remote + rank and server.world == 4

    @contextmanager
    def pool(actors):
        assert actors == 6
        yield SimpleNamespace(starmap=lambda worker, args: [worker(*row) for row in args])

    worker = Mock()
    monkeypatch.setattr(sts2_remote.mp, "get_context", lambda _: SimpleNamespace(Pool=pool))
    monkeypatch.setattr(sts2_remote, "_collector_worker", worker)
    sts2_remote.run_collector("localhost", 24000, "unused", None, actors=6, world_size=4)
    assert [call.args[1] for call in worker.call_args_list] == [24000, 24001, 24002, 24003, 24000, 24001]


def test_remote_collects_flat_rows_and_training_uses_them(runtime, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import asdict
    import hmac
    import socket

    from opensts.trainers.fast_ddp_trainer import append_json
    from opensts.trainers.sts2_remote import _MAGIC, _collector_session, _read, _send_json, RemoteCollectorServer

    torch.set_num_threads(1)
    left, right = socket.socketpair()
    token = b"fixture-remote-token-32-bytes-long"
    challenge = bytes(range(32))
    settings = STS2ModelConfig(vocab_size=32, d_model=16, n_layers=1, n_heads=2, max_tokens=8, max_actions=4)
    config = FastSTS2Config(str(tmp_path), model=settings, envs_per_actor=2, minibatch=8, eval_runs=48, epochs=1,
                            failure_restart_frac=0.25)
    model = STS2EntityTransformer(settings)
    server = RemoteCollectorServer.__new__(RemoteCollectorServer)
    server.config = config
    with ThreadPoolExecutor(max_workers=1) as threads, left, right:
        left.settimeout(10)
        right.settimeout(10)
        actor = threads.submit(_collector_session, right, token, runtime[1], 2)
        left.sendall(_MAGIC + challenge)
        assert _read(left, 32) == hmac.digest(token, challenge, "sha256")
        left.sendall(hmac.digest(token, b"learner:" + challenge, "sha256"))
        _send_json(left, {"model": asdict(settings), "binary": asdict(config.actor_binary),
                          "actor": asdict(config.actor_settings(2)), "capacity": 32})
        weights = [value.detach().numpy() for value in model.state_dict().values()]
        rows, count, lanes, pool = server._request(2, left, weights, 0, 32)
        left.shutdown(socket.SHUT_RDWR)
        actor.result(timeout=10)
    assert count == 32 and lanes == 2 and pool > 0
    assert rows["restart"].any() and rows["practice_win"].any()
    assert rows["run_end"].any()
    gaussian_advantage(rows, count, lanes, config.gamma, config.gae_lambda)
    ema = ExponentialMovingAverage(model, config.ema_decay)
    opt = PartitionedOptimizer(model, adam_lr=config.adam_lr, muon_lr=config.muon_lr)
    device = torch.device("cpu")
    stats = collect_statistics([(rows, count, lanes, pool)], device, count)
    assert stats["local_steps"] == 0 and stats["remote_used"] == 32
    assert stats["failure_restart_win_rate"] > 0
    assert stats["run_episodes"] == rows["run_end"].sum()
    assert stats["run_floor_max"] == stats["floor_p90"] == 11
    baseline = evaluate(model, ema, runtime[1], config, device, False, 0, 0)
    losses, updates = ppo_update(model, model, opt, ema, [rows], config, device, 1, False)
    assert updates == 4 and all(np.isfinite(value) for value in losses.values())
    assert losses["grad_norm"] > 0 and 0 <= losses["grad_clip"] <= 1
    assert losses["lr_now"] == config.adam_lr and losses["muon_lr"] == config.muon_lr and losses["epochs"] == 1
    result = evaluate(model, ema, runtime[1], config, device, False, 1, 32)
    assert result["win_rate"] == 0.5 and [row["seed"] for row in result["seed_results"]] == list(config.seeds)
    assert result["runs"] == 48 and result["stuck"] == 0
    assert result["reach_act2"] == 0.5 and result["reach_act3"] == 0
    assert result["floor_median"] == result["floor_p90"] == result["floor_max"] == 11
    for arm, evaluation in (("arm-baseline", baseline), ("arm-updated", result)):
        directory = tmp_path / arm
        directory.mkdir()
        append_json(directory / "eval.jsonl", evaluation)
    comparison = Dashboard(tmp_path).api("/api/overview", {})["comparison"]
    assert comparison["matched_seeds"] == 48
    assert comparison["mcnemar_p_value"] == 1.0 and comparison["win_rate_ci_95"] == (0.0, 0.0)


def test_remote_adaptive_actor_reports_progress(runtime, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import asdict
    import hmac
    import socket

    from opensts.trainers.sts2_remote import _MAGIC, _collector_session, _read, _send_json, RemoteCollectorServer

    options = STS2ModelConfig(d_model=16, n_layers=1, n_heads=2, max_tokens=8, max_actions=4)
    config = FastSTS2Config(str(tmp_path), model=options, envs_per_actor=1, seed=0, adaptive_curriculum=True)
    model = STS2EntityTransformer(options)
    server = RemoteCollectorServer.__new__(RemoteCollectorServer)
    server.config = config
    weights = [value.detach().numpy() for value in model.state_dict().values()]
    token = b"fixture-remote-token-32-bytes-long"
    challenge = bytes(range(32))
    left, right = socket.socketpair()
    with ThreadPoolExecutor(max_workers=1) as threads, left, right:
        left.settimeout(10)
        actor = threads.submit(_collector_session, right, token, runtime[1], 1)
        left.sendall(_MAGIC + challenge)
        assert _read(left, 32) == hmac.digest(token, challenge, "sha256")
        left.sendall(hmac.digest(token, b"learner:" + challenge, "sha256"))
        _send_json(left, {"model": asdict(options), "binary": asdict(config.actor_binary),
                          "actor": asdict(config.actor_settings(0)), "capacity": 8})
        chunks = [server._request(0, left, weights, version, 8) for version in range(2)]
        left.shutdown(socket.SHUT_RDWR)
        actor.result(timeout=10)
    assert [collect_statistics([chunk], torch.device("cpu"), 8, version)["progress"]
            for version, chunk in enumerate(chunks)] == pytest.approx([0, .02])


@pytest.mark.parametrize("two_clock", [False, True])
def test_remote_gpu_inference_over_socketpair(runtime, tmp_path, monkeypatch, two_clock):
    from concurrent.futures import ThreadPoolExecutor
    import socket
    from unittest.mock import Mock

    from opensts.trainers import fast_ddp_trainer, sts2_remote

    def forbidden(*args, **kwargs):
        pytest.fail("GPU collection must never construct a CPU policy or fetch model weights")

    left, right = socket.socketpair()
    learner, collector = (Mock(wraps=connection) for connection in (left, right))
    # Unix socketpairs carry the protocol, but TCP options belong to TCP sockets.
    learner.setsockopt = Mock()
    collector.setsockopt = Mock()
    listener = Mock()
    listener.accept.side_effect = [(learner, None), OSError()]
    monkeypatch.setattr(sts2_remote.socket, "create_server", lambda *_: listener)
    monkeypatch.setattr(sts2_remote.socket, "create_connection", lambda *_, **__: collector)
    monkeypatch.setattr(sts2_remote, "STS2EntityTransformer", forbidden)
    monkeypatch.setattr(sts2_remote, "CPUInference", forbidden)
    token_path = tmp_path / "token"
    token_path.write_bytes(b"fixture-remote-gpu-token")
    options = STS2ModelConfig(vocab_size=32, d_model=16, n_layers=1, n_heads=2, max_tokens=8, max_actions=4)
    config = FastSTS2Config(str(tmp_path), model=options, actors=1, envs_per_actor=2, batch_steps=24,
                            remote_port=24000, remote_token_file=str(token_path), remote_inference="gpu",
                            async_collect=False, gamma=0.72, gae_lambda=0.61, worker_timeout=10, macro_lam=0.3,
                            two_clock_gae=two_clock, combat_fight_boot=two_clock, combat_fight_boot_map=two_clock)
    seen = []

    def model(header, *fields):
        assert len(fields) == 6 and len(header) == 1
        mask = fields[-1]
        logits = torch.zeros_like(mask, dtype=torch.float32).masked_fill(~mask, -torch.inf)
        return STS2PolicyOutput(logits, header[:, 13].float() / 4, None)

    policy = GPUInferenceServer(model, options, 1, 1, torch.device("cpu"), False, 17, remote_workers=1)

    def remote_infer(slot, scratch, start, size, bootstrap):
        seen.append((slot, start, size, bootstrap, id(scratch)))
        policy.serve_remote(slot, scratch, start, size, bootstrap)

    with ThreadPoolExecutor(1) as threads, left, right:
        with sts2_remote.RemoteCollectorServer(config, remote_infer=remote_infer) as server:
            actor = threads.submit(sts2_remote._collector_worker, "localhost", 24000, token_path, runtime[1], 2, 10)
            server.thread.join(timeout=10)
            monkeypatch.setattr(fast_ddp_trainer, "rollout_advantages",
                                Mock(side_effect=AssertionError("learner recomputed remote GAE")))
            actors = LocalActors.__new__(LocalActors)
            actors.config, actors.stream = config, None
            actors.inference_model = SimpleNamespace(state_dict=forbidden)
            actors.collect = Mock(return_value=[])
            batches, remote_steps = actors.collect_rollouts(22, 7, 0, server)
            actors.collect.assert_called_once_with(11, 7, 0)
        actor.result(timeout=10)

    for endpoint in (learner, collector):
        endpoint.setsockopt.assert_called_once_with(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    assert remote_steps == 11
    [(rows, count, lanes, _)] = batches
    assert (count, lanes) == (11, 2) and (rows["version"] == 7).all()
    assert {bootstrap for _, _, _, bootstrap, _ in seen} == {False, True}
    assert any(size == 2 for _, _, size, _, _ in seen)
    assert len({scratch_id for *_, scratch_id in seen}) == 1
    assert all(slot == start == 0 and 0 < size <= lanes for slot, start, size, _, _ in seen)
    assert rows["cand_mask"][np.arange(count), rows["action"]].all()
    np.testing.assert_allclose(rows["logp"], -np.log(rows["cand_mask"].sum(axis=1)), atol=1e-6)
    np.testing.assert_allclose(rows["value"], rows["header"][:, 13] / 4)
    assert np.any(rows["next_value"])
    expected = {key: row.copy() for key, row in rows.items()}
    rollout_advantages(expected, count, lanes, config)
    assert np.any(expected["advantage"])
    for key in ("advantage", "returns"):
        np.testing.assert_array_equal(rows[key], expected[key])


def rollout_arrays(model, count):
    return {field: np.zeros((count, *shape), dtype=dtype) for field, (dtype, shape) in
            rollout_fields(model.max_tokens, model.max_actions).items()}


def _fight_center_fixture(acts, last_advantage, mode=MODE_RUN):
    # Three combat decisions, a reward decision, and the map decision at the cut.
    count = 5 * len(acts)
    rows = rollout_arrays(STS2ModelConfig(max_tokens=2, max_actions=2), count)
    rows["combat"][:] = np.tile([True, True, True, False, False], len(acts))
    rows["mode"][:] = mode
    rows["header"][:, 6] = np.repeat(acts, 5)
    rows["header"][::5, 6] = 2  # Act is read from the last combat row.
    rows["header"][:, 7] = np.repeat(np.arange(len(acts)), 5)
    rows["decision_kind"][4::5] = MAP
    rows["advantage"][:] = np.repeat(last_advantage, 5) + np.tile([4, 2, 0, 10, 20], len(acts))
    rows["returns"][:] = rows["advantage"] + np.arange(count)
    return rows


def test_fight_end_center_combines_actors_and_ranks_before_correcting_targets(monkeypatch):
    from opensts.trainers import fast_ddp_trainer as trainer

    first = _fight_center_fixture([0] * 8 + [1] * 8, [2.0] * 8 + [14.0] * 8)
    second = _fight_center_fixture([0] * 8 + [1] * 7 + [2] * 2, [6.0] * 8 + [14.0] * 7 + [10.0] * 2)
    practice = _fight_center_fixture([0], [100.0], mode=MODE_COMBAT)
    incomplete = _fight_center_fixture([1], [100.0])
    incomplete["episode_end"][3] = True  # Map is in the next episode.
    discount = 0.5
    batches = [first, second, practice, incomplete]
    for rows in batches[:2]:  # Match the collector path for some batches.
        rows["_fight_center"] = trainer._fight_center_rows(rows, discount)
    adv, ret = (torch.from_numpy(np.concatenate([rows[key] for rows in batches]))
                for key in ("advantage", "returns"))
    original_adv, original_ret = adv.clone(), ret.clone()

    def sum_over_ranks(local):
        # Act 0 has exactly 32 fights globally, act 1 has 31, and
        # act 2 clears the threshold with most fights on a different rank.
        torch.testing.assert_close(local, torch.tensor([[64., 210., 20.], [16., 15., 2.]]))
        return local + torch.tensor([[192., 224., 300.], [16., 16., 30.]])

    reducer = Mock(side_effect=sum_over_ranks)
    monkeypatch.setattr(trainer, "_global_sum", reducer)
    trainer.fight_end_center(adv, ret, batches, discount)
    expected = torch.zeros_like(adv).view(-1, 5)
    expected[:8, :3] = torch.tensor([2., 4., 8.])
    expected[16:24, :3] = torch.tensor([2., 4., 8.])
    expected[31:33, :3] = torch.tensor([2.5, 5., 10.])
    torch.testing.assert_close(adv, original_adv - expected.flatten())
    torch.testing.assert_close(ret, original_ret - expected.flatten())
    reducer.assert_called_once()


@pytest.mark.parametrize("split", [False, True])
def test_ppo_normalizes_globally_with_optional_separate_combat_and_macro_groups(tmp_path, monkeypatch, split):
    from opensts.trainers import fast_ddp_trainer as trainer

    options = STS2ModelConfig(vocab_size=16, d_model=8, n_layers=1, n_heads=1, max_tokens=2, max_actions=2)
    model = STS2EntityTransformer(options)
    cfg = FastSTS2Config(str(tmp_path), model=options, split_adv_norm=split, batch_steps=8,
                         minibatch=8, epochs=1, target_kl=0)
    rows = rollout_arrays(options, 4)
    rows["advantage"][:] = [100, 0, 102, 2]
    rows["combat"][:] = [True, False, True, False]
    # The other rank has different moments. Normalizing locally would fail.
    remote = torch.tensor([108., 110., 6., 8.])
    remote_combat = torch.tensor([True, True, False, False])
    combined = torch.cat((torch.from_numpy(rows["advantage"].copy()), remote))
    combat = torch.cat((torch.from_numpy(rows["combat"]), remote_combat))
    expected = combined.clone()
    for group in (combat, ~combat) if split else (torch.ones_like(combat),):
        values = combined[group]
        expected[group] = (values - values.mean()) / values.std(unbiased=False)
        assert expected[group].mean().item() == pytest.approx(0, abs=1e-6)
        assert expected[group].std(unbiased=False).item() == pytest.approx(1)

    global_sum = trainer._global_sum
    reductions = []

    def reduce_moments(value):
        reductions.append(value.shape)
        if len(reductions) > 1:
            return global_sum(value)
        if split:
            macro, fight = remote[~remote_combat], remote[remote_combat]
            return value + value.new_tensor([[macro.sum(), fight.sum()],
                                             [macro.square().sum(), fight.square().sum()], [2, 2]])
        return value + value.new_tensor([remote.sum(), remote.square().sum(), 4])

    loss = trainer.masked_ppo_loss

    def check_advantage(output, actions, logp, advantage, returns, valid, *args, **kwargs):
        torch.testing.assert_close(advantage[valid].sort().values, expected[:4].sort().values)
        return loss(output, actions, logp, advantage, returns, valid, *args, **kwargs)

    monkeypatch.setattr(trainer, "_global_sum", reduce_moments)
    monkeypatch.setattr(trainer, "masked_ppo_loss", check_advantage)
    optimizer = trainer._optimizer_for(model, cfg)
    _, steps = ppo_update(model, model, optimizer, ExponentialMovingAverage(model), [rows],
                          cfg, torch.device("cpu"), 2, False)
    assert steps == 1 and reductions[0] == ((3, 2) if split else (3,))


@pytest.mark.parametrize("all_combat", [False, True])
def test_split_advantage_normalization_handles_an_absent_group(all_combat):
    from opensts.trainers.fast_ddp_trainer import _normalize_advantages

    adv = torch.tensor([99_998., 100_000., 100_002.])
    count = _normalize_advantages(adv, torch.full((3,), all_combat))
    assert count.item() == 3
    assert adv.mean().item() == pytest.approx(0)
    assert adv.std(unbiased=False).item() == pytest.approx(1)


def _fight_center_ddp_rank(rank, directory, rendezvous):
    from datetime import timedelta
    from unittest.mock import patch

    from opensts.trainers import fast_ddp_trainer as trainer

    torch.set_num_threads(1)
    torch.distributed.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                                         timeout=timedelta(seconds=15))
    try:
        options = STS2ModelConfig(d_model=8, n_layers=1, n_heads=1, max_tokens=2, max_actions=2)
        model = STS2EntityTransformer(options)
        learner = torch.nn.parallel.DistributedDataParallel(model)
        cfg = FastSTS2Config(directory, model=options, batch_steps=160, minibatch=160, epochs=1,
                             target_kl=0, gamma=0.8, gae_lambda=0.625, combat_fight_boot=True,
                             combat_fight_boot_map=True, combat_fight_center=True, split_adv_norm=True)
        batches = [_fight_center_fixture([0] * 8, [2. + 4 * rank] * 8) for _ in range(2)]
        for rows in batches:
            rows["cand_mask"].fill(True)
        correction = torch.tensor([1., 2., 4., 0., 0.])
        # The global mean of the fight-end advantages is 4, even though
        # neither rank by itself meets the 32-fight threshold.
        corrected = torch.tensor([6., 4., 2., 12., 22.]) - correction
        expected = corrected + 4 * rank
        for group in (slice(0, 3), slice(3, 5)):
            values = torch.cat((corrected[group], corrected[group] + 4))
            expected[group] = (expected[group] - values.mean()) / values.std(unbiased=False)
        expected_returns = torch.cat([torch.from_numpy(rows["returns"]) - correction.repeat(8)
                                      for rows in batches])
        loss = trainer.masked_ppo_loss

        def check_targets(output, actions, logp, advantage, returns, valid, *args, **kwargs):
            torch.testing.assert_close(advantage[valid].sort().values, expected.repeat(16).sort().values)
            torch.testing.assert_close(returns[valid].sort().values, expected_returns.sort().values)
            return loss(output, actions, logp, advantage, returns, valid, *args, **kwargs)

        optimizer = trainer._optimizer_for(model, cfg)
        with patch.object(trainer, "masked_ppo_loss", check_targets):
            _, steps = ppo_update(model, learner, optimizer, ExponentialMovingAverage(model), batches, cfg,
                                  torch.device("cpu"), 2, False)
        assert steps == 1
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="PyTorch Gloo is unavailable")
def test_ppo_centers_and_normalizes_before_loss_on_two_ranks(tmp_path):
    import socket

    with socket.socket() as listener:
        try:
            listener.bind(("127.0.0.1", 0))
        except PermissionError:
            pytest.skip("Loopback sockets are disabled by the test sandbox")
    torch.multiprocessing.spawn(_fight_center_ddp_rank,
                                args=(str(tmp_path), (tmp_path / "rendezvous").as_uri()), nprocs=2)


@pytest.mark.parametrize("act_offset, train_reach, eval_reach", [(0, (5, 2), (5, 2)), (1, (4, 1), (7, 4))])
def test_episode_summaries_handle_both_act_numberings(tmp_path, monkeypatch, act_offset, train_reach, eval_reach):
    from opensts.trainers import fast_ddp_trainer as trainer

    acts = np.array([0, 0, 0, 1, 1, 1, 2]) + act_offset
    floors = [15, 16, 18, 17, 33, 35, 34]
    runs = len(floors)
    config = FastSTS2Config(str(tmp_path), eval_runs=runs)
    device = torch.device("cpu")
    rows = rollout_arrays(config.model, runs + 1)
    rows["run_end"][:-1] = True
    rows["act"][:-1] = acts
    rows["floor"][:] = floors + [51]
    stats = collect_statistics([(rows, runs + 1, 1, 0)], device, 0)
    assert type(stats["run_episodes"]) is int and stats["run_episodes"] == runs
    assert (stats["run_reach_act2"], stats["run_reach_act3"]) == tuple(count / runs for count in train_reach)
    assert stats["run_floor_max"] == 35
    assert stats["floor_p90"] == pytest.approx(34.4)
    rows["run_end"][:] = False
    empty = collect_statistics([(rows, runs + 1, 1, 0)], device, 0)
    assert empty["run_episodes"] == empty["run_floor_max"] == empty["floor_p90"] == 0

    frames = {}
    for index, (seed, act, floor) in enumerate(zip(config.seeds, acts, floors, strict=True)):
        obs = parse_sts2_frame(bytearray(frame(23, terminal=index != 0)))
        obs.header[6:8] = act, floor
        obs.header[15] = index == 0
        frames[seed] = obs

    def exchange(requests):
        return {lane: frames[args["seed"]] for lane, (_, args) in requests.items()}

    monkeypatch.setattr(trainer, "STS2PipelinedVecEnv", lambda *_: nullcontext(SimpleNamespace(exchange=exchange)))
    model = Mock(return_value=SimpleNamespace(logits=torch.zeros(config.eval_envs, 1)))
    ema = SimpleNamespace(average_parameters=lambda _: nullcontext())
    evaluation = evaluate(model, ema, None, config, device, False, 2, 64)
    assert evaluation["runs"] == runs and evaluation["stuck"] == 1
    # Eval treats act 1 at floor 18 or act 2 at floor 35 as zero-indexed, even in an ambiguous trace.
    assert (evaluation["reach_act2"], evaluation["reach_act3"]) == tuple(count / runs for count in eval_reach)
    assert evaluation["reach_act1_boss"] == 6 / runs
    assert evaluation["reach_act2_boss"] == 3 / runs
    assert evaluation["floor_median"] == 18
    assert evaluation["floor_p90"] == pytest.approx(34.4)
    assert evaluation["floor_max"] == 35
    assert [row["act"] for row in evaluation["seed_results"]] == acts.tolist()


@pytest.mark.parametrize("observations, expected", [
    ([(1, 18), (1, 27), (2, 37)], (1.0, 1 / 3)),
    ([(1, 17), (2, 35), (2, 40)], (1.0, 2 / 3)),
    ([(1, 17), (2, 30), (3, 35)], (2 / 3, 1 / 3)),
])
def test_evaluation_act_numbering_when_no_episode_ends_in_act_zero(tmp_path, monkeypatch, observations, expected):
    from opensts.trainers import fast_ddp_trainer as trainer

    config = FastSTS2Config(str(tmp_path), eval_runs=len(observations), eval_envs=len(observations))
    frames = {}
    for seed, (act, floor) in zip(config.seeds, observations, strict=True):
        obs = parse_sts2_frame(bytearray(frame(23, terminal=True)))
        obs.header[6:8] = act, floor
        frames[seed] = obs

    def exchange(requests):
        return {lane: frames[args["seed"]] for lane, (_, args) in requests.items()}

    monkeypatch.setattr(trainer, "STS2PipelinedVecEnv", lambda *_: nullcontext(SimpleNamespace(exchange=exchange)))
    model = Mock(return_value=SimpleNamespace(logits=torch.zeros(config.eval_envs, 1)))
    ema = SimpleNamespace(average_parameters=lambda _: nullcontext())
    result = evaluate(model, ema, None, config, torch.device("cpu"), False, 0, 0)
    assert result["runs"] == len(observations)
    assert (result["reach_act2"], result["reach_act3"]) == expected


@pytest.mark.parametrize("last_floor, p90", [(35, 31.6), (60, 51.6)])
def test_collect_statistics_combines_episode_floors_and_act_numbering_across_ranks(monkeypatch, last_floor, p90):
    from opensts.trainers import fast_ddp_trainer as trainer

    model = STS2ModelConfig(max_tokens=4, max_actions=3)
    first, second = rollout_arrays(model, 2), rollout_arrays(model, 1)
    first["run_end"][:] = second["run_end"][:] = True
    first["act"][:] = [0, 1]
    first["floor"][:] = [16, 18]
    second["act"][:] = 1
    second["floor"][:] = last_floor
    device = torch.device("cpu")
    reduce = Mock(side_effect=lambda tensor: tensor)
    monkeypatch.setattr(trainer, "_global_sum", reduce)
    collect_statistics([(first, 2, 1, 0)], device, 0)
    first_totals = reduce.call_args.args[0]

    def gather_floors(output, local):
        output[:] = [first["floor"], local]

    gather = Mock(side_effect=gather_floors)
    monkeypatch.setattr(trainer, "_global_sum", lambda tensor: tensor + first_totals)
    monkeypatch.setattr(trainer.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(trainer.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(trainer.dist, "all_gather_object", gather)
    stats = collect_statistics([(second, 1, 1, 0)], device, 1)
    assert stats["run_episodes"] == 3
    assert stats["run_reach_act2"] == 2 / 3 and stats["run_reach_act3"] == 1 / 3
    assert stats["run_floor_mean"] == (34 + last_floor) / 3
    assert stats["run_floor_max"] == last_floor
    assert stats["floor_p90"] == pytest.approx(p90)
    assert stats["local_steps"] == 2 and stats["remote_used"] == 1
    assert gather.call_count == int(last_floor > 51)


@pytest.mark.parametrize("single_frame", [False, True])
def test_practice_reset_sends_combat_with_saved_player(runtime, monkeypatch, single_frame):
    if single_frame:
        monkeypatch.setenv("FAKE_STS2_SINGLE_FRAME", "1")
    model = STS2ModelConfig(max_tokens=4, max_actions=3)
    rows = rollout_arrays(model, 6)
    settings = ActorSettings(1, 7, 8, 1.0, 4, 1.0, 10, 5)
    binary = STS2BinaryConfig(snapshots=True, character="SILENT", ascension=5)
    with STS2PipelinedVecEnv(runtime[1], binary) as env:
        actor = RolloutActor(env, rows, model, settings, lambda *_args, **_kwargs: None)
        seeds = iter(("lose-1", "practice-seed"))
        monkeypatch.setattr(actor, "seed", lambda lane: next(seeds))
        actor.collect(5, 3)
        reset = env.hosts[0].timing()["reset"]
    floor = 7 if single_frame else 8
    assert list(actor.pool) == [(PLAYER_SNAPSHOT, {"room": "Boss", "encounter": "fixture", "act": 0, "floor": floor})]
    assert reset["mode"] == "combat" and "seed" not in reset
    assert reset["spec"] == {"room": "Boss", "encounter": "fixture", "act": 0, "floor": floor,
                             "player_snapshot": PLAYER_SNAPSHOT, "character": "SILENT", "ascension": 5,
                             "seed": "practice-seed"}
    assert rows["restart"][4] and rows["version"][4] == 3


def test_practice_reset_preserves_elite_metadata(runtime):
    model = STS2ModelConfig(max_tokens=4, max_actions=3)
    settings = ActorSettings(1, 7, 8, 1.0, 4, 1.0, 10, 5)
    with STS2PipelinedVecEnv(runtime[1]) as env:
        actor = RolloutActor(env, rollout_arrays(model, 2), model, settings, lambda *_args, **_kwargs: None)
        combat = {"room": "Elite", "character": "SILENT", "ascension": 4, "seed": "original", "floor": 11}
        actor.pool.append((PLAYER_SNAPSHOT, combat))
        actor.collect(1, 3)
        assert env.hosts[0].timing()["reset"]["spec"] == {**combat, "player_snapshot": PLAYER_SNAPSHOT}
    for power in (0, 1.5, 2):
        for room, weight in (("Boss", 3), ("eLiTe", 2), ("Monster", 1)):
            assert encounter_weight((PLAYER_SNAPSHOT, {"room": room}), power) == weight ** power


def test_practice_reset_strips_scalar_inventory_counts(runtime):
    model = STS2ModelConfig(max_tokens=4, max_actions=3)
    settings = ActorSettings(1, 7, 8, 1.0, 4, 1.0, 10, 5)
    with STS2PipelinedVecEnv(runtime[1]) as env:
        actor = RolloutActor(env, rollout_arrays(model, 2), model, settings, lambda *_args, **_kwargs: None)
        combat = {"room": "Elite", "encounter": "SEAPUNK_WEAK", "act": 0, "floor": 2,
                  "deck": 11, "relics": 2, "potions": 0, "upgrades": 0, "seed": "s1"}
        actor.pool.append((PLAYER_SNAPSHOT, combat))
        actor.collect(1, 3)
        sent = env.hosts[0].timing()["reset"]["spec"]
    for key in ("deck", "relics", "potions"):
        assert key not in sent
    assert sent["encounter"] == "SEAPUNK_WEAK" and sent["player_snapshot"] == PLAYER_SNAPSHOT


@pytest.mark.parametrize("failure", ["host_error", "done", "no_actions"])
def test_bad_practice_reset_falls_back_to_a_normal_run(runtime, monkeypatch, failure):
    model = STS2ModelConfig(max_tokens=4, max_actions=3)
    rows = rollout_arrays(model, 3)
    settings = ActorSettings(1, 7, 8, 1.0, 4, 1.0, 10, 5)
    with STS2PipelinedVecEnv(runtime[1]) as env:
        host = env.hosts[0]
        if failure != "host_error":
            receive = host._receive
            invalid = parse_sts2_frame(bytearray(frame(23, terminal=True)))
            invalid.header[4] = failure == "done"
            injected = False

            def receive_invalid_reset():
                nonlocal injected
                reply = receive()
                if reply is not None and not injected:
                    injected = True
                    return invalid
                return reply

            monkeypatch.setattr(host, "_receive", receive_invalid_reset)
        actor = RolloutActor(env, rows, model, settings, lambda *_args, **_kwargs: None)
        rejected = (PLAYER_SNAPSHOT, {"room": "Invalid" if failure == "host_error" else "Boss"})
        actor.pool.append(rejected)
        assert actor.collect(2, 3) == 0
        assert (env.hosts[0] is not host) == (failure == "host_error")
        parameters = env.hosts[0].timing()["reset"]
        assert parameters["mode"] == "run" and "spec" not in parameters
        assert rows["version"][:2].tolist() == [3, 3]
        assert rows["header"][:2, 13].tolist() == [0, 1]
        assert not rows["restart"][:2].any()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("failure", ["eof", "send", "reset_timeout"])
def test_lane_failure_respawns_only_failed_host_and_fills_rollout(runtime, tmp_path, monkeypatch,
                                                                  asynchronous, failure):
    monkeypatch.setenv("FAKE_STS2_DELAY", "0.02")
    monkeypatch.setenv("FAKE_STS2_RESET_GATE", str(tmp_path / "closed"))
    model = STS2ModelConfig(max_tokens=4, max_actions=3)
    count = 10
    rows = rollout_arrays(model, count + 2)
    settings = ActorSettings(2, 7, 8, 0, 4, 1.0, 10, 5, async_collect=asynchronous)
    with STS2PipelinedVecEnv(runtime[1], num_envs=2) as env:
        broken, sibling = env.hosts
        send = env.send
        injected = False

        def policy(start, size, *, bootstrap=False):
            rows["value"][start:start + size] = rows["header"][start:start + size, 13] / 4

        actor = RolloutActor(env, rows, model, settings, policy)

        def send_with_failure(lane, op, params):
            nonlocal injected
            if lane == 0 and not injected:
                if failure == "reset_timeout" and op == "reset":
                    send(lane, op, params | {"seed": "slow-initial-reset"})
                    broken._deadline = monotonic() - 1
                    injected = True
                    return
                if op == "step" and actor.lengths[lane] == 1:
                    injected = True
                    if failure == "eof":
                        send(lane, op, params)
                    broken._process.kill()
                    broken._process.wait(timeout=5)
                    if failure == "eof":
                        return
            send(lane, op, params)

        monkeypatch.setattr(env, "send", send_with_failure)
        actor.collect(count, 11)
        assert injected and env.hosts[0] is not broken and broken._process.poll() is not None
        assert env.hosts[1] is sibling and sibling._process.poll() is None
        assert actor.lane_failures == [0, 0]

    assert rows["version"][:count].tolist() == [11] * count
    lane0 = np.flatnonzero(rows["lane_id"][:count] == 0)
    assert len(lane0) >= 2
    if failure != "reset_timeout":
        first, retried = lane0[:2]
        assert rows["header"][[first, retried], 13].tolist() == [0, 0]
        assert rows["episode_end"][first] and not rows["done"][first] and not rows["run_end"][first]
        assert rows["next_value"][first] == 0.25
        gaussian_advantage(rows, count, 2, gamma=0.9, gae_lambda=1.0)
        assert rows["advantage"][first] == pytest.approx(0.9 * 0.25)


def test_lane_recovery_stops_after_consecutive_failure_limit():
    model = STS2ModelConfig(max_tokens=4, max_actions=3)
    settings = ActorSettings(1, 7, 8, 0, 4, 1.0, 10, 5)
    env = SimpleNamespace(send=Mock(side_effect=STS2HostError("host unavailable")), respawn_lane=Mock())
    report = Mock()
    actor = RolloutActor(env, rollout_arrays(model, 2), model, settings, Mock(), report)
    with pytest.raises(STS2LaneError, match="17 consecutive host failures") as failure:
        actor.collect(1, 0)
    assert failure.value.lane == 0
    assert env.send.call_count == MAX_CONSECUTIVE_LANE_FAILURES + 1
    assert env.respawn_lane.call_count == report.call_count == MAX_CONSECUTIVE_LANE_FAILURES


def test_slow_lane_reset_does_not_block_steps_and_gae_is_exact(runtime, tmp_path, monkeypatch):
    gate = tmp_path / "release-reset"
    monkeypatch.setenv("FAKE_STS2_RESET_GATE", str(gate))
    model = STS2ModelConfig(max_tokens=4, max_actions=3)
    rows = rollout_arrays(model, 42)
    settings = ActorSettings(2, 7, 8, 0, 4, 1.0, 5, 5, async_collect=False)
    issued_seeds = [iter(("ready-1", "slow-2", *["ready-3"] * 40)), iter(["ready-4"] * 40)]
    steps_while_blocked = []
    with STS2PipelinedVecEnv(runtime[1], num_envs=2) as env:
        def policy(start, count, *, bootstrap=False):
            rows["value"][start:start + count] = rows["header"][start:start + count, 13] / 4

        actor = RolloutActor(env, rows, model, settings, policy)
        monkeypatch.setattr(actor, "seed", lambda lane: next(issued_seeds[lane]))
        actor.collect(6, 0)  # Both instances are one move from ending their first run.
        actor.settings = replace(settings, async_collect=True)
        send = env.send

        def track_send(lane, op, params):
            if op == "step" and 0 in actor.resetting and not gate.exists():
                steps_while_blocked.append(lane)
                if len(steps_while_blocked) == 5:
                    gate.touch()
            return send(lane, op, params)

        monkeypatch.setattr(env, "send", track_send)
        actor.collect(40, 1)
    assert steps_while_blocked == [1] * 5
    assert set(rows["lane_id"][:40]) == {0, 1}
    assert (rows["version"][:40] == 1).all()
    assert (~rows["episode_end"][:40]).any() and rows["episode_end"][:40].any()
    # Check next values and GAE against independent chronological traces.
    gaussian_advantage(rows, 40, 2, 0.75, 0.8)
    for lane in range(2):
        lane_rows = np.flatnonzero(rows["lane_id"][:40] == lane)
        carry = 0.0
        for j in range(len(lane_rows) - 1, -1, -1):
            row = lane_rows[j]
            expected_next = (0 if rows["done"][row] else
                             (rows["header"][row, 13] + 1) / 4)
            assert rows["next_value"][row] == expected_next
            delta = rows["reward"][row] + 0.75 * expected_next - rows["value"][row]
            carry = delta + (0 if rows["episode_end"][row] else 0.75 * 0.8 * carry)
            assert rows["advantage"][row] == pytest.approx(carry, abs=1e-6)
            assert rows["returns"][row] == pytest.approx(carry + rows["value"][row], abs=1e-6)


@pytest.mark.parametrize("buckets, expected", [(None, 3), ((4, 8, 12), 4)])
def test_inference_packs_active_rows_and_only_pads_model_input(buckets, expected, monkeypatch):
    config = STS2ModelConfig(max_tokens=4, max_actions=3)
    seen = []

    def model(*inputs):
        header = inputs[0]
        seen.append(tuple(tensor.clone() for tensor in inputs))
        return STS2PolicyOutput(torch.zeros((len(header), 3)), header[:, 0].float(), None)

    server = GPUInferenceServer(model, config, 3, 4, torch.device("cpu"), False, 21, bucket_sizes=buckets)
    transfers = []
    to = torch.Tensor.to

    def record_transfer(tensor, *args, **kwargs):
        transfers.append((len(tensor), kwargs.get("non_blocking")))
        return to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", record_transfer)
    a, b = (rollout_arrays(config, 5) for _ in range(2))
    for target in server.inputs:
        target.fill(1)
    a["header"][:, 0] = [1, 2, 3, 4, 5]
    b["header"][:, 0] = [11, 12, 13, 14, 15]
    for rows in (a, b):
        rows["action"].fill(-1)
        rows["logp"].fill(1)
    server.serve([(2, a, 1, 2, False), (0, b, 3, 1, True)])
    assert seen[0][0][:, 0].tolist() == [2, 3, 14] + [0] * (expected - 3)
    assert transfers == [(3, True)] * len(OBS_FIELDS)
    assert all(tensor.shape[0] == expected and not tensor[3:].any() for tensor in seen[0])
    assert all(np.all(target[3:] == 1) for target in server.inputs)
    assert a["value"].tolist() == [0, 2, 3, 0, 0] and b["value"][3] == 14
    assert (a["action"][1:3] >= 0).all() and (b["action"] == -1).all()
    np.testing.assert_allclose(a["logp"][1:3], -np.log(3))
    assert (b["logp"] == 1).all()
    server.serve([])
    assert len(seen) == 1


def test_local_actor_selector_coalesces_multiple_arrivals(tmp_path):
    class Connection:
        def __init__(self, slot):
            self.messages = iter([ROLLOUT_TOKEN.pack(INFER, 1, 0), ROLLOUT_TOKEN.pack(slot, 1, 4 << 32)])
            self.sent = []

        def send_bytes(self, token):
            self.sent.append(token)

        def recv_bytes(self, _size):
            return next(self.messages)

    actor = LocalActors.__new__(LocalActors)
    actor.config = FastSTS2Config(str(tmp_path), coalesce_ms=100)
    actor.shared_policy = None
    a, b, c, d, e = actor.connections = [Connection(slot) for slot in range(5)]
    actor.lanes, actor.tail = 2, 2
    actor.rows = [{} for _ in actor.connections]
    actor.ring = type("Ring", (), {"slot": lambda self, slot, _size: actor.rows[slot]})()
    batches = []
    actor.gpu = type("Server", (), {"serve": lambda self, requests: batches.append(requests)})()
    calls = []

    events = iter([[a], [b], [c, d], [e, a, b, c, d], [e]])

    def select(timeout):
        calls.append(timeout)
        return [(SimpleNamespace(data=connection), 1) for connection in next(events)]

    actor.selector = SimpleNamespace(select=select)
    actor.collect(5, 4)
    assert 0 < calls[1] <= 0.1 and 0 < calls[2] <= calls[1]
    assert calls[3] > 1
    assert [[request[0] for request in batch] for batch in batches] == [[0, 1, 2, 3], [4]]
    assert all(connection.sent[-1] == ROLLOUT_TOKEN.pack(INFER, 1, 0) for connection in actor.connections)


def test_local_actor_accepts_lane_recovery_while_waiting_for_rollout(tmp_path):
    connection = Mock()
    connection.recv_bytes.side_effect = [ROLLOUT_TOKEN.pack(RECOVER, 1, 0), ROLLOUT_TOKEN.pack(0, 1, 4 << 32)]
    actor = LocalActors.__new__(LocalActors)
    actor.config = FastSTS2Config(str(tmp_path), worker_timeout=1, binary=STS2BinaryConfig(timeout=3))
    actor.shared_policy = actor.gpu = None
    actor.connections = [connection]
    actor.lanes = 2
    actor.selector = Mock()
    actor.selector.select.return_value = [(SimpleNamespace(data=connection), 1)]
    actor.ring = Mock()
    assert actor.collect(1, 4) == [(actor.ring.slot.return_value, 1, 2, 0)]
    assert actor.selector.select.call_count == 2
    assert all(call.kwargs["timeout"] > 3 for call in actor.selector.select.call_args_list)


def test_local_worker_publishes_gae_before_completion(monkeypatch, tmp_path):
    from contextlib import nullcontext
    from opensts.trainers import sts2_rollout as rollout

    cfg = FastSTS2Config(str(tmp_path), envs_per_actor=2, gamma=0.7, gae_lambda=0.8)
    rows = rollout_arrays(cfg.model, 4)
    rows["lane_id"][:] = [0, 1, 0, 1]
    rows["reward"][:] = [1, 2, 3, 4]
    rows["value"][:] = [0.5, 0.25, 1, 2]
    rows["next_value"][:] = [1, 2, 0, 3]
    rows["done"][2] = rows["episode_end"][2] = True
    expected = {key: value.copy() for key, value in rows.items()}
    gaussian_advantage(expected, 4, 2, cfg.gamma, cfg.gae_lambda)
    ring = SimpleNamespace(spec=SimpleNamespace(num_slots=1), slot=lambda _: rows)
    monkeypatch.setattr(rollout.RolloutShmRing, "attach", lambda _: nullcontext(ring))
    monkeypatch.setattr(rollout, "STS2PipelinedVecEnv", lambda *_: nullcontext())
    monkeypatch.setattr(rollout.signal, "signal", lambda *_: None)
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(rollout, "RolloutActor", lambda *_: SimpleNamespace(collect=lambda *_: 2))
    commands = iter([ROLLOUT_TOKEN.pack(rollout.COLLECT, 4, 9), ROLLOUT_TOKEN.pack(rollout.STOP, 0, 0)])
    sent = []

    def send(token):
        np.testing.assert_array_equal(rows["advantage"], expected["advantage"])
        np.testing.assert_array_equal(rows["returns"], expected["returns"])
        sent.append(token)

    connection = nullcontext()
    connection.recv_bytes = lambda _: next(commands)
    connection.send_bytes = send
    rollout.local_worker(None, None, cfg.model, cfg.actor_settings(0), None, 0, None, connection)
    assert sent == [ROLLOUT_TOKEN.pack(0, 4, (9 << 32) | 2)]


@pytest.mark.parametrize("fail_after_submit", [False, True])
def test_train_rank_flushes_async_checkpoint_on_exit(monkeypatch, tmp_path, fail_after_submit):
    from opensts.trainers import fast_ddp_trainer as trainer

    model = torch.nn.Linear(1, 1)
    original = model.weight.detach().clone()
    monkeypatch.setattr(trainer, "STS2EntityTransformer", lambda _: model)
    monkeypatch.setattr(trainer, "DistributedDataParallel", lambda module, **_: module)
    actors = SimpleNamespace(collect_rollouts=lambda *_: ([], 0))
    monkeypatch.setattr(trainer, "LocalActors", lambda *_: actors)
    monkeypatch.setattr(trainer, "collect_statistics", lambda *_: {})
    monkeypatch.setattr(trainer, "ppo_update", lambda *_, **__: ({}, 1))
    monkeypatch.setattr(trainer.dist, "all_gather_object", lambda output, state: output.__setitem__(0, state))
    at_barrier, releasing_archive, exiting = Event(), Event(), Event()
    real_archive = trainer.archive_checkpoint

    def archive(directory, version, state):
        assert releasing_archive.wait(5)
        return real_archive(directory, version, state)

    def barrier():
        with torch.no_grad():
            model.weight.add_(1)
        at_barrier.set()
        if fail_after_submit:
            raise RuntimeError("training failed after submit")

    monkeypatch.setattr(trainer, "archive_checkpoint", archive)
    monkeypatch.setattr(trainer.dist, "barrier", barrier)
    cfg = FastSTS2Config(str(tmp_path), batch_steps=2, total_steps=2, eval_runs=0)
    errors = []

    def train():
        try:
            trainer._train_rank(0, 2, cfg, None, torch.device("cpu"), False)
        except Exception as exc:
            errors.append(str(exc))
        finally:
            exiting.set()

    thread = Thread(target=train)
    thread.start()
    try:
        assert at_barrier.wait(5)
        assert not exiting.is_set()
        assert not (tmp_path / "latest.pt").exists()
    finally:
        releasing_archive.set()
        thread.join(5)
    assert not thread.is_alive()
    assert errors == (["training failed after submit"] if fail_after_submit else [])
    saved = torch.load(tmp_path / "latest.pt", weights_only=True)
    torch.testing.assert_close(saved["raw"]["weight"], original)
    assert json.loads((tmp_path / "status.json").read_text())["state"] == (
        "failed" if fail_after_submit else "completed")


@pytest.mark.parametrize(("overlap", "resume_source"), [(False, "path"), (True, "latest"), (True, "regular_latest")])
def test_resume_restores_training_state_and_preserves_existing_run(runtime, tmp_path, monkeypatch,
                                                                    overlap, resume_source):
    from opensts.trainers import fast_ddp_trainer as trainer

    class InLineActors:
        def __init__(self, runtime, config, rank, raw, _model, _device, _bf16, capacity, stack):
            settings = config.actor_settings(rank)
            rows = rollout_arrays(config.model, capacity + settings.envs)
            env = stack.enter_context(STS2PipelinedVecEnv(runtime, config.actor_binary, settings.envs))
            self.actor = RolloutActor(env, rows, config.model, settings, CPUInference(raw, rows, settings.action_seed))
            # Actor initialization must not move the resumed learner RNG ahead.
            torch.rand(1)

        def collect_rollouts(self, size, version, bank, _remote):
            collections.append((size, version, bank))
            pool = self.actor.collect(size, version)
            rows, settings = self.actor.rows, self.actor.settings
            gaussian_advantage(rows, size, settings.envs, settings.gamma, settings.gae_lambda)
            return [({name: array[:size] for name, array in rows.items()}, size, settings.envs, pool)], 0

        def prefetch(self, *args):
            return SimpleNamespace(result=Mock(return_value=self.collect_rollouts(*args)))

    collections = []
    monkeypatch.setattr(trainer, "LocalActors", InLineActors)
    run = tmp_path / "continued"
    model = STS2ModelConfig(d_model=16, n_layers=1, n_heads=2, max_tokens=4, max_actions=3)
    first_steps = 4 if resume_source == "latest" else 3
    final_steps = first_steps + 4
    cfg = FastSTS2Config(str(run), model=model, batch_steps=4, minibatch=2, epochs=1, total_steps=first_steps,
                         eval_runs=2, eval_envs=2, envs_per_actor=1, overlap_collect=overlap)
    latest = trainer.FastSTS2Trainer(cfg, runtime[1]).run()
    first = run / "checkpoints" / "ckpt-v000001.pt"
    original = first.read_bytes()
    checkpoint = torch.load(first, weights_only=True)
    assert checkpoint["optimizer_steps"] == 2
    assert all(state["state"] for state in checkpoint["optimizer"].values())
    assert collections == [(first_steps, 0, 0)]
    collections.clear()
    config_file, metrics, evaluation = (run / name for name in ("config.json", "metrics.jsonl", "eval.jsonl"))
    config_before, metrics_before, eval_before = (path.read_bytes() for path in (config_file, metrics, evaluation))
    if resume_source == "regular_latest":
        latest.unlink()
        latest.write_bytes(original)

    update = trainer.ppo_update
    updates = []

    def verify_restored(raw, learner, optimizer, ema, *args, **kwargs):
        torch.testing.assert_close(raw.state_dict(), checkpoint["raw"])
        torch.testing.assert_close(ema.state_dict(), checkpoint["ema"])
        torch.testing.assert_close(optimizer.state_dict(), checkpoint["optimizer"])
        torch.testing.assert_close(torch.get_rng_state(), checkpoint["rng"][0]["torch_rng"])
        result = update(raw, learner, optimizer, ema, *args, **kwargs)
        updates.append(result[1])
        return result

    monkeypatch.setattr(trainer, "ppo_update", verify_restored)
    # Use the version filename and the run-local latest alias through the same entry point.
    resume = first.name if resume_source == "path" else "latest"
    assert trainer.FastSTS2Trainer(replace(cfg, resume=resume, total_steps=final_steps), runtime[1]).run() == latest
    assert collections == [(4, 1, first_steps // 4)] and updates == [2]
    second = run / "checkpoints" / "ckpt-v000002.pt"
    assert first.read_bytes() == original and latest.resolve() == second
    if resume_source == "regular_latest":
        assert (second.parent / "latest-before-v000002.pt").read_bytes() == original
    assert config_file.read_bytes() == config_before
    assert metrics.read_bytes().startswith(metrics_before) and evaluation.read_bytes().startswith(eval_before)
    rows = [json.loads(line) for line in metrics.read_text().splitlines()]
    assert [(row["version"], row["total_steps"], row["optimizer_steps"]) for row in rows] == [
        (1, first_steps, 2), (2, final_steps, 4)]
    assert rows[1]["elapsed_seconds"] > rows[0]["elapsed_seconds"]
    assert [(row["version"], row["total_steps"]) for row in map(json.loads, evaluation.read_text().splitlines())] == [
        (1, first_steps), (2, final_steps)]
    saved = torch.load(second, weights_only=True)
    assert (saved["version"], saved["total_steps"], saved["optimizer_steps"], saved["ema"]["updates"]) == (
        2, final_steps, 4, 4)
    assert not torch.equal(saved["raw"]["action_head.weight"], checkpoint["raw"]["action_head.weight"])
    artifacts = (first, second, config_file, metrics, evaluation, run / "status.json")
    before = [path.read_bytes() for path in artifacts]
    with pytest.raises(ValueError, match="Resume would reuse checkpoint"):
        trainer.FastSTS2Trainer(replace(cfg, resume=str(first), total_steps=final_steps), runtime[1]).run()
    assert [path.read_bytes() for path in artifacts] == before and latest.resolve() == second


@pytest.mark.parametrize(("saved_device", "has_rank", "restore_cuda"), [
    ("cuda:2", True, True), ("cuda:1", True, False), (None, True, True), ("cuda:2", False, False),
])
def test_resume_uses_rank_and_device_for_rng(tmp_path, monkeypatch, saved_device, has_rank, restore_cuda):
    from opensts.trainers import fast_ddp_trainer as trainer

    model = torch.nn.Linear(1, 1)
    device = torch.device("cuda:2")
    monkeypatch.setattr(model, "to", lambda _: model)
    monkeypatch.setattr(trainer, "STS2EntityTransformer", lambda _: model)
    monkeypatch.setattr(trainer, "DistributedDataParallel", lambda module, **_: module)
    monkeypatch.setattr(trainer, "RolloutStagingCache", Mock())
    monkeypatch.setattr(trainer, "LocalActors", Mock())
    restore_cuda_rng = Mock()
    monkeypatch.setattr(torch.cuda, "set_rng_state", restore_cuda_rng)
    rank_zero_rng = torch.Generator().manual_seed(301).get_state()
    rank_one_rng = torch.Generator().manual_seed(302).get_state()
    cuda_rng = torch.tensor([1, 2, 3], dtype=torch.uint8)
    rank_one = {"rank": 1, "torch_rng": rank_one_rng, "cuda_rng": cuda_rng.clone()}
    if saved_device is not None:
        rank_one["device"] = saved_device
    states = [rank_one if has_rank else None, {"rank": 0, "torch_rng": rank_zero_rng, "cuda_rng": None}]
    (tmp_path / "config.json").write_text(json.dumps({"devices": "1,2"}))
    archive_checkpoint(tmp_path, 1, {
        "version": 1, "total_steps": 2, "optimizer_steps": 1, "raw": model.state_dict(),
        "ema": ExponentialMovingAverage(model).state_dict(), "optimizer": PartitionedOptimizer(model).state_dict(),
        "rng": states,
    })
    cfg = FastSTS2Config(str(tmp_path), devices="1,2", total_steps=2, resume="latest")
    with torch.random.fork_rng(devices=[]):
        trainer._train_rank(1, 2, cfg, None, device, False)
        expected = rank_one_rng if has_rank else torch.Generator().manual_seed(cfg.seed + 1).get_state()
        torch.testing.assert_close(torch.get_rng_state(), expected)
    if restore_cuda:
        assert restore_cuda_rng.call_count == 1 and restore_cuda_rng.call_args.args[1] == device
        torch.testing.assert_close(restore_cuda_rng.call_args.args[0], cuda_rng)
    else:
        restore_cuda_rng.assert_not_called()


def test_staging_reuses_storage_and_ddp_counts_match_padding():
    cpu = torch.device("cpu")
    cache = RolloutStagingCache(5, cpu)
    first = _tensor_batch([{"x": np.ones((3, 2), dtype=np.float32)}], "x", cpu, cache)
    second = _tensor_batch([{"x": np.zeros((1, 2), dtype=np.float32)},
                            {"x": np.full((1, 2), 2, dtype=np.float32)}], "x", cpu, cache)
    assert first.data_ptr() == second.data_ptr() == cache.buffers["x"].data_ptr()
    assert second.tolist() == [[0, 0], [2, 2]]
    full = [{"x": np.full((5, 2), 3, dtype=np.float32)}]
    padded = _tensor_batch(full, "x", cpu, cache, pad_row=True)
    assert padded.data_ptr() == first.data_ptr()
    torch.testing.assert_close(padded, _tensor_batch(full, "x", cpu, pad_row=True), rtol=0, atol=0)
    shorter = [{"x": np.full((2, 2), 4, dtype=np.float32)}]
    padded = _tensor_batch(shorter, "x", cpu, cache, pad_row=True)
    torch.testing.assert_close(padded, _tensor_batch(shorter, "x", cpu, pad_row=True), rtol=0, atol=0)
    for world in (1, 2, 3, 8):
        for total in range(1, 32):
            for width in (1, 3, 4):
                local = [total // world + (rank < total % world) for rank in range(world)]
                expected = [sum(max(0, min(width, count - start)) for count in local)
                            for start in range(0, max(local), width)]
                assert _minibatch_counts(total, width, world) == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for pinned memory")
def test_cuda_staging_reuses_pinned_buffer_across_transfers():
    device = torch.device("cuda")
    cache = RolloutStagingCache(5, device)
    first = _tensor_batch([{"x": np.ones((3, 2), dtype=np.float32)}], "x", device, cache)
    assert first.cpu().tolist() == [[1, 1]] * 3
    pinned = cache.buffers["x"]
    second = _tensor_batch([{"x": np.full((2, 2), 2, dtype=np.float32)}], "x", device, cache)
    assert second.cpu().tolist() == [[2, 2]] * 2
    assert pinned.is_pinned() and cache.buffers["x"] is pinned


@pytest.mark.parametrize("target_kl, expected_steps, expected_kl_checks", [(0, 6, 0), (0.02, 3, 1)])
def test_ppo_checks_kl_at_epoch_boundary_only(tmp_path, monkeypatch, target_kl, expected_steps, expected_kl_checks):
    from opensts.trainers import fast_ddp_trainer as trainer

    options = STS2ModelConfig(vocab_size=16, d_model=8, n_layers=1, n_heads=1, max_tokens=3, max_actions=3)
    model = STS2EntityTransformer(options)
    rows = rollout_arrays(options, 5)
    rows["logp"].fill(-2)
    cfg = FastSTS2Config(str(tmp_path), model=options, target_kl=target_kl, minibatch=2, epochs=2,
                         max_grad_norm=1.0, adam_lr=0.002, muon_lr=0.03)
    grad_norms = [0.25, 1.0, 2.5, 0.5, 3.0, 5.0]
    clip = Mock(side_effect=[torch.tensor(norm) for norm in grad_norms])
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
    shapes = []

    def sum_over_ranks(tensor):
        shapes.append(tensor.shape)
        return tensor

    monkeypatch.setattr(trainer, "_global_sum", sum_over_ranks)
    optimizer = PartitionedOptimizer(model, adam_lr=cfg.adam_lr, muon_lr=cfg.muon_lr)
    losses, steps = ppo_update(model, model, optimizer, ExponentialMovingAverage(model),
                               [rows], cfg, torch.device("cpu"), 1, False, total=5)
    assert steps == expected_steps and losses["approx_kl"] > 0.02
    assert clip.call_count == steps
    assert losses["grad_norm"] == pytest.approx(sum(grad_norms[:steps]) / steps)
    assert losses["grad_clip"] == (1 if target_kl else 3) / steps
    assert losses["lr_now"] == cfg.adam_lr and losses["muon_lr"] == cfg.muon_lr
    assert losses["epochs"] == (1 if target_kl else 2)
    assert shapes == [(3,), *[()] * expected_kl_checks, (13,)]


@pytest.mark.parametrize("minibatch_kls, target_kl, expected_steps", [
    ((0.10, 0.26), 0.2, 2),  # Both minibatches stay below their respective limits.
    ((0.15, 0.27), 0.2, 1),  # Cumulative KL exceeds the target.
    ((0.00, 0.35), 0.2, 1),  # The minibatch alone exceeds 1.5 times the target.
    ((0.35, 0.35), 0.2, 1),  # A stale first minibatch still gets one update.
    ((0.35, 0.35), 0.0, 2),  # A zero target disables the guard.
])
def test_minibatch_kl_guard_thresholds(tmp_path, monkeypatch, minibatch_kls, target_kl, expected_steps):
    from opensts.trainers import fast_ddp_trainer as trainer

    options = STS2ModelConfig(d_model=8, n_layers=1, n_heads=1, max_tokens=3, max_actions=3)
    model = STS2EntityTransformer(options)
    rows = rollout_arrays(options, 4)
    cfg = FastSTS2Config(str(tmp_path), model=options, batch_steps=4, minibatch=2, epochs=1,
                         minibatch_kl_guard=True, target_kl=target_kl)
    kls = iter(minibatch_kls)
    loss = trainer.masked_ppo_loss

    def with_known_kl(*args, **kwargs):
        objective, metrics = loss(*args, **kwargs)
        metrics[3] = next(kls) * 2
        return objective, metrics

    monkeypatch.setattr(trainer, "masked_ppo_loss", with_known_kl)
    opt = trainer._optimizer_for(model, cfg)
    ema = ExponentialMovingAverage(model)
    metrics, steps = ppo_update(model, model, opt, ema, [rows], cfg, torch.device("cpu"), 1, False)
    assert steps == ema.state_dict()["updates"] == expected_steps
    assert metrics["approx_kl"] == pytest.approx(sum(minibatch_kls) / 2)
    assert all(np.isfinite(value) for value in metrics.values())
    if steps == 1:
        assert all(p.grad is None for p in model.parameters())


def _minibatch_kl_guard_ddp_rank(rank, directory, rendezvous):
    from datetime import timedelta
    from unittest.mock import patch

    from opensts.trainers import fast_ddp_trainer as trainer

    torch.set_num_threads(1)
    torch.distributed.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                                         timeout=timedelta(seconds=15))
    try:
        options = STS2ModelConfig(d_model=8, n_layers=1, n_heads=1, max_tokens=3, max_actions=3)
        model = STS2EntityTransformer(options)
        learner = torch.nn.parallel.DistributedDataParallel(model)
        # Only rank zero has a valid row in the final global minibatch.
        rows = rollout_arrays(options, 5 - rank)
        cfg = FastSTS2Config(directory, model=options, batch_steps=12, minibatch=4, grad_accum=2,
                             epochs=3, minibatch_kl_guard=True, target_kl=0.1)
        opt = trainer._optimizer_for(model, cfg)
        ema = ExponentialMovingAverage(model)
        loss = trainer.masked_ppo_loss
        calls = 0

        def with_rank_local_kl(*args, **kwargs):
            nonlocal calls
            objective, metrics = loss(*args, **kwargs)
            calls += 1
            metrics[3] = 0.20 if rank == 0 and calls == 5 else 0.0
            return objective, metrics

        with patch.object(trainer, "masked_ppo_loss", with_rank_local_kl):
            metrics, steps = ppo_update(model, learner, opt, ema, [rows], cfg, torch.device("cpu"), 2, False)
        assert calls == 6 and steps == ema.state_dict()["updates"] == 2
        assert metrics["epochs"] == 1 and metrics["approx_kl"] == pytest.approx(0.20 / 9)
        assert all(p.grad is None for p in model.parameters())
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="PyTorch Gloo is unavailable")
def test_minibatch_kl_guard_agrees_across_ddp_ranks_with_padding(tmp_path):
    import socket

    with socket.socket() as listener:
        try:
            listener.bind(("127.0.0.1", 0))
        except PermissionError:
            pytest.skip("Loopback sockets are disabled by the test sandbox")
    torch.multiprocessing.spawn(_minibatch_kl_guard_ddp_rank,
                                args=(str(tmp_path), (tmp_path / "rendezvous").as_uri()), nprocs=2)


def test_increment_3_cli_options_and_overrides(runtime, tmp_path, monkeypatch):
    from opensts.cli import main
    from opensts.trainers import sts2_cli

    trainer = Mock()
    monkeypatch.setattr(sts2_cli, "FastSTS2Trainer", trainer)
    command = ["train-sts2", "--runtime-manifest", str(runtime[0]), "--run-dir", str(tmp_path)]
    assert main(command) == 0
    defaults = trainer.call_args.args[0]
    assert (defaults.lr_schedule, defaults.lr_min_ratio, defaults.minibatch_kl_guard) == ("constant", 0.1, False)
    assert (defaults.second_boss_share, defaults.boss_act_probs, defaults.adaptive_curriculum) == (
        0.0, (0.3, 0.45, 0.25), False)
    options = tmp_path / "options.json"
    options.write_text(json.dumps({"minibatch_kl_guard": True, "adaptive_curriculum": True, "boss_act_probs": [1, 2, 3]}))
    assert main(command + ["--config", str(options), "--lr-schedule", "cosine", "--lr-min-ratio", "0.25",
                           "--second-boss-share", "0.6", "--boss-act-probs", "0, 2, 1",
                           "--no-minibatch-kl-guard", "--no-adaptive-curriculum"]) == 0
    cfg = trainer.call_args.args[0]
    settings = cfg.actor_settings(0)
    assert (cfg.lr_schedule, cfg.lr_min_ratio, cfg.minibatch_kl_guard) == ("cosine", 0.25, False)
    assert (settings.second_boss_share, settings.boss_act_probs, settings.adaptive_curriculum) == (
        0.6, (0.0, 2.0, 1.0), False)
    assert main(command + ["--minibatch-kl-guard", "--adaptive-curriculum"]) == 0
    cfg = trainer.call_args.args[0]
    assert cfg.minibatch_kl_guard and cfg.actor_settings(0).adaptive_curriculum and cfg.actor_reports
    assert cfg.actor_binary.snapshots
    with pytest.raises(SystemExit, match="2"):
        main(command + ["--boss-act-probs", "0,0,0"])


@pytest.mark.parametrize("name, value", [
    ("lr_schedule", "linear"), ("lr_min_ratio", 0), ("lr_min_ratio", 1.01),
    ("lr_min_ratio", float("nan")), ("lr_min_ratio", float("inf")),
    ("second_boss_share", -0.1), ("second_boss_share", 1.01), ("second_boss_share", float("nan")),
    ("boss_act_probs", (1, 2)), ("boss_act_probs", (0, 0, 0)), ("boss_act_probs", (0.5, -0.1, 0.6)),
    ("boss_act_probs", (0.5, float("inf"), 0.5)),
])
def test_increment_3_rejects_invalid_config(tmp_path, name, value):
    with pytest.raises(ValueError, match=name):
        FastSTS2Config(str(tmp_path), **{name: value})


def test_increment_3_cosine_metrics_resume_and_adaptive_progress(runtime, tmp_path):
    from opensts.trainers.fast_ddp_trainer import _cosine_lr_scale

    try:
        probe = shared_memory.SharedMemory(create=True, size=1)
    except PermissionError:
        pytest.skip("POSIX shared memory is disabled by the test sandbox")
    else:
        probe.close()
        probe.unlink()
    run, resumed = tmp_path / "cosine", tmp_path / "resumed"
    options = tmp_path / "train.json"
    options.write_text(json.dumps({
        "runtime_manifest": runtime[0].name, "run_dir": str(run), "actors": 1, "envs_per_actor": 1,
        "seed": 0, "batch_steps": 8, "minibatch": 4, "epochs": 1, "total_steps": 35, "opt_warmup": 2,
        "adam_lr": 0.001, "muon_lr": 0.002, "eval_runs": 0,
        "model": {"d_model": 16, "n_layers": 1, "n_heads": 2, "max_tokens": 8, "max_actions": 4},
    }))
    cmd = [sys.executable, "-m", "opensts.cli", "train-sts2", "--config", str(options),
           "--lr-schedule", "cosine", "--lr-min-ratio", "0.2", "--minibatch-kl-guard", "--adaptive-curriculum"]

    def run_cli(args):
        result = subprocess.run(cmd + args, capture_output=True, text=True, timeout=45)
        assert result.returncode == 0, result.stdout + result.stderr

    def read_metrics(directory):
        return [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]

    run_cli([])
    rows = read_metrics(run)
    assert [row["version"] for row in rows] == [1, 2, 3, 4, 5]
    assert [row["total_steps"] for row in rows] == [8, 16, 24, 32, 35]
    scales = [.55, 1, .8, .4, .2]
    for row, scale in zip(rows, scales, strict=True):
        checkpoint = run / "checkpoints" / f"ckpt-v{row['version']:06d}.pt"
        parts = torch.load(checkpoint, weights_only=True)["optimizer"]
        assert row["lr_now"] == pytest.approx(.001 * scale)
        assert row["muon_lr"] == pytest.approx(.002 * scale)
        assert all(group["lr"] == row["lr_now"] for group in parts["adamw"]["param_groups"])
        assert all(group["lr"] == row["muon_lr"] for group in parts["muon"]["param_groups"])
    assert rows[0]["progress"] == 0 and rows[1]["progress"] > 0
    cfg = json.loads((run / "config.json").read_text())
    assert (cfg["lr_schedule"], cfg["lr_min_ratio"], cfg["minibatch_kl_guard"], cfg["adaptive_curriculum"]) == (
        "cosine", .2, True, True)
    prefix = run / "checkpoints" / "ckpt-v000003.pt"
    run_cli(["--run-dir", str(resumed), "--resume", str(prefix)])
    for actual, expected in zip(read_metrics(resumed), rows[3:], strict=True):
        for field in ("version", "total_steps", "lr_now", "muon_lr"):
            assert actual[field] == expected[field]
    cfg = FastSTS2Config(str(tmp_path), total_steps=35, batch_steps=8, lr_schedule="cosine", lr_min_ratio=.2)
    assert _cosine_lr_scale(cfg, 0) == 1 and _cosine_lr_scale(cfg, 8) == .2


def test_train_cli_speed_options(runtime, tmp_path, monkeypatch):
    from opensts.cli import main
    from opensts.trainers import sts2_cli

    selected = []

    class Trainer:
        def __init__(self, config, _runtime):
            selected.append(config)

        def run(self):
            return None

    monkeypatch.setattr(sts2_cli, "FastSTS2Trainer", Trainer)
    command = ["train-sts2", "--runtime-manifest", str(runtime[0]), "--run-dir", str(tmp_path)]
    assert main(command) == 0
    assert main(command + ["--max-tokens", "96", "--max-actions", "18", "--target-kl", "0",
                           "--no-async-collect", "--coalesce-ms", "0.5"]) == 0
    assert main(command + ["--async-collect", "--coalesce-ms", "0"]) == 0
    assert [(c.model.max_tokens, c.model.max_actions, c.target_kl, c.async_collect, c.coalesce_ms)
            for c in selected] == [(192, 48, 0.02, True, 1.5), (96, 18, 0, False, 0.5), (192, 48, 0.02, True, 0)]
    cpu, cuda = torch.device("cpu"), torch.device("cuda")
    assert selected[0].remote_inference == "auto"
    assert [selected[0].resolved_remote_inference(device) for device in (cpu, cuda)] == ["cpu", "gpu"]
    for mode in ("cpu", "gpu"):
        assert main(command + ["--remote-inference", mode]) == 0
        assert all(selected[-1].resolved_remote_inference(device) == mode for device in (cpu, cuda))
    for source in ("latest", "ckpt-v000243.pt"):
        assert main(command + ["--resume", source]) == 0
        assert selected[-1].resume == source
    with pytest.raises(SystemExit, match="2"):
        main(command + ["--remote-inference", "invalid"])
    with pytest.raises(ValueError, match="Invalid STS2 remote inference mode"):
        replace(selected[0], remote_inference="invalid")


def test_reproduction_cli_preset_and_explicit_overrides(runtime, tmp_path, monkeypatch):
    from opensts.cli import main
    from opensts.trainers import sts2_cli

    trainer = Mock()
    monkeypatch.setattr(sts2_cli, "FastSTS2Trainer", trainer)
    catalog = tmp_path / "catalog" / "v0.111.0" / "catalog.json"
    catalog.parent.mkdir(parents=True)
    catalog.write_text('{"entities":[]}')
    command = ["train-sts2", "--runtime-manifest", str(runtime[0]), "--run-dir", str(tmp_path)]
    assert main(command + ["--reproduction", "--catalog-dir", str(catalog.parent.parent)]) == 0
    cfg = trainer.call_args.args[0]
    assert (cfg.muon_lr, cfg.gamma, cfg.ent_coef_macro, cfg.run_fraction, cfg.target_kl, cfg.opt_warmup) == (
        0.0006, 1.0, 0.05, 0.5, 0.03, 50)
    assert (cfg.model.dual_value_heads, cfg.model.macro_attend, cfg.model.future_head) == (True, True, True)
    assert (cfg.shaped_rewards, cfg.muon_momentum, cfg.muon_nesterov, cfg.fh_loss_coef, cfg.max_episode_steps,
            cfg.max_steps_combat, cfg.loop_cut, cfg.stall_turns) == (True, 0.95, True, 0.1, 6000, 600, True, 6)
    assert cfg.catalog_path == str(catalog) and cfg.actor_binary.allow_checkpoints and cfg.actor_binary.snapshots
    settings = cfg.actor_settings(0)
    assert (settings.catalog_path, settings.run_fraction, settings.shaped_rewards, settings.max_steps_combat,
            settings.loop_cut, settings.stall_turns, settings.future_horizon) == (str(catalog), 0.5, True, 600, True, 6, 12)
    assert (settings.boss_fraction, settings.act1_fraction, settings.act2_fraction, settings.act3_fraction,
            settings.mix_fraction, settings.act1_elite_share, settings.act2_elite_share, settings.act3_elite_share,
            settings.mix_elite_share, settings.boss_real_share, settings.act_start_pool) == (
        0.2, 0.08, 0.47, 0.10, 0.15, 0.5, 0.574, 0.4, 0.4, 0.75, 200)
    assert FastSTS2Config(str(tmp_path), reproduction=True).model == cfg.model
    assert (cfg.batch_steps, cfg.minibatch, cfg.grad_accum) == (4096, 256, 1)

    assert main(command + ["--reproduction", "--no-shaped-rewards", "--run-fraction", "1",
                           "--gamma", "0.99", "--target-kl", "0.02", "--muon-lr", "0.014", "--opt-warmup", "0",
                           "--no-muon-nesterov", "--no-loop-cut", "--no-future-head", "--max-tokens", "12",
                           "--max-actions", "6", "--act2-elite-share", "0.25", "--failure-restart-frac", "0.2"]) == 0
    override = trainer.call_args.args[0]
    assert (override.shaped_rewards, override.run_fraction, override.gamma, override.target_kl,
            override.muon_lr, override.opt_warmup, override.muon_nesterov, override.loop_cut,
            override.model.future_head, override.model.max_tokens, override.model.max_actions) == (
        False, 1.0, 0.99, 0.02, 0.014, 0, False, False, False, 12, 6)
    assert override.actor_settings(0).act2_elite_share == 0.25
    assert override.actor_binary.allow_checkpoints and override.actor_binary.snapshots
    assert (override.actor_settings(0).failure_fraction, override.actor_settings(0).pool_size) == (0.2, 256)


def test_gae_cli_preset_and_explicit_overrides(runtime, tmp_path, monkeypatch):
    from opensts.cli import main
    from opensts.trainers import sts2_cli

    trainer = Mock()
    monkeypatch.setattr(sts2_cli, "FastSTS2Trainer", trainer)
    command = ["train-sts2", "--runtime-manifest", str(runtime[0]), "--run-dir", str(tmp_path)]
    flags = ["two-clock-gae", "combat-fight-boot", "combat-fight-boot-map", "combat-fight-center", "split-adv-norm"]
    for reproduction, override in ((False, False), (True, False), (False, True), (True, True)):
        options = ["--reproduction"] if reproduction else []
        if override:
            prefix = "--no-" if reproduction else "--"
            options += [prefix + flag for flag in flags] + ["--macro-lam", "0.4"]
        enabled = reproduction != override
        assert main(command + options) == 0
        cfg = trainer.call_args.args[0]
        assert all(getattr(cfg, flag.replace("-", "_")) is enabled for flag in flags)
        assert cfg.center_fight_ends is enabled
        settings = cfg.actor_settings(0)
        assert all(getattr(settings, flag.replace("-", "_")) is enabled for flag in flags[:3])
        assert settings.macro_lam == cfg.macro_lam == (0.4 if override else 0.95)

    for prerequisite in ("combat_fight_boot", "combat_fight_boot_map"):
        assert not FastSTS2Config(str(tmp_path), reproduction=True, **{prerequisite: False}).center_fight_ends
    with pytest.raises(ValueError, match="macro_lam"):
        FastSTS2Config(str(tmp_path), macro_lam=float("nan"))


@pytest.mark.parametrize("reproduction", [False, True])
def test_value_distribution_cli_defaults_and_overrides(runtime, tmp_path, monkeypatch, reproduction):
    from opensts.cli import main
    from opensts.trainers import sts2_cli

    trainer = Mock()
    monkeypatch.setattr(sts2_cli, "FastSTS2Trainer", trainer)
    command = ["train-sts2", "--runtime-manifest", str(runtime[0]), "--run-dir", str(tmp_path)]
    if reproduction:
        command.append("--reproduction")
    assert main(command) == 0
    config = trainer.call_args.args[0]
    assert config.clip_high is None
    assert (config.model.value_bins, config.model.value_min, config.model.value_max, config.model.value_sigma) == (
        0, -5.0, 5.0, 0.1)
    source = tmp_path / "input.json"
    source.write_text(json.dumps({"clip_high": 0.25, "model": {
        "value_bins": 11, "value_min": -3.0, "value_max": 7.0, "value_sigma": 0.3}}))
    assert main([*command, "--config", str(source), "--dual-value-heads", "--clip-high", "0.28",
                 "--value-bins", "51", "--value-min", "-8", "--value-max", "9", "--value-sigma", "0.2"]) == 0
    config = trainer.call_args.args[0]
    assert config.model.dual_value_heads and config.clip_high == 0.28
    assert (config.model.value_bins, config.model.value_min, config.model.value_max, config.model.value_sigma) == (
        51, -8.0, 9.0, 0.2)
    assert main([*command, "--config", str(source), "--value-bins", "0"]) == 0
    config = trainer.call_args.args[0]
    assert config.clip_high == 0.25
    assert (config.model.value_bins, config.model.value_min, config.model.value_max, config.model.value_sigma) == (
        0, -3.0, 7.0, 0.3)


@pytest.mark.parametrize("clip_high", [0, -0.1, float("nan"), float("inf"), 10.0, True])
def test_clip_high_rejects_invalid_values(tmp_path, clip_high):
    with pytest.raises(ValueError, match="clip_high"):
        FastSTS2Config(str(tmp_path), clip_high=clip_high)


@pytest.mark.parametrize("clip_high, upper, expected_clipped", [(None, 1.2, 5), (0.28, 1.28, 4)])
def test_masked_ppo_uses_asymmetric_clipping_for_loss_and_fraction(tmp_path, clip_high, upper, expected_clipped):
    config = FastSTS2Config(str(tmp_path), clip_high=clip_high, value_coef=0, entropy_coef=0)
    ratio = torch.tensor([0.75, 0.9, 1.24, 1.4, 1.4, 0.75, 1.4], dtype=torch.float64)
    advantage = torch.tensor([-1., -1., 1., 1., -1., 1., 1.], dtype=ratio.dtype)
    valid = torch.tensor([True] * 6 + [False])
    output = STS2PolicyOutput(torch.zeros(7, 1, dtype=ratio.dtype), torch.zeros_like(ratio))
    loss, metrics = masked_ppo_loss(output, torch.zeros(7, dtype=torch.long), -ratio.log(), advantage,
                                    torch.zeros_like(ratio), valid, config)
    expected_loss = 0.8 + 0.9 - min(1.24, upper) - upper + 1.4 - 0.75
    assert loss.item() == pytest.approx(expected_loss)
    assert metrics[0].item() == pytest.approx(expected_loss)
    assert metrics[4].item() / valid.sum() == pytest.approx(expected_clipped / 6)


def test_dual_head_hl_gauss_routes_logits_losses_gradients_and_explained_variance(tmp_path):
    from opensts.trainers.fast_ddp_trainer import _TrainingPolicy, _optimizer_for

    torch.set_num_threads(1)
    model_config = STS2ModelConfig(vocab_size=32, d_model=16, n_layers=1, n_heads=2, max_tokens=4,
                                   max_actions=3, dual_value_heads=True, value_bins=51)
    config = FastSTS2Config(str(tmp_path), model=model_config, minibatch=8, epochs=1, value_coef=1, entropy_coef=0)
    model = _TrainingPolicy(model_config)
    rows = rollout_arrays(model_config, 4)
    rows["header"][:, 11] = rows["combat"][:] = [True, False, True, False]
    rows["header"][:, 1] = [1, 2, 4, 5]
    rows["cand_mask"][:] = True
    rows["returns"][:] = [-40, -2, 1, 40]
    heads = {}
    combat_hook = model.value_mlp.register_forward_hook(lambda _, __, logits: heads.update(combat=logits))
    macro_hook = model.value_mlp_macro.register_forward_hook(lambda _, __, logits: heads.update(macro=logits))
    output = model(*(torch.from_numpy(rows[name]) for name in OBS_FIELDS))
    combat_hook.remove()
    macro_hook.remove()
    combat = torch.from_numpy(rows["combat"])
    assert output.value_logits.shape == (4, 51)
    torch.testing.assert_close(output.value_logits[combat], heads["combat"][combat])
    torch.testing.assert_close(output.value_logits[~combat], heads["macro"][~combat])
    torch.testing.assert_close(output.value, (output.value_logits.softmax(-1) * model.value_centers).sum(-1))
    torch.testing.assert_close(output.value_macro, (heads["macro"].softmax(-1) * model.value_centers).sum(-1))

    returns = torch.from_numpy(rows["returns"])
    targets = model.value_targets(returns)
    assert targets.shape == (4, 51) and torch.all(targets >= 0) and torch.isfinite(targets).all()
    torch.testing.assert_close(targets.sum(-1), torch.ones(4))
    torch.testing.assert_close(targets, model.value_targets(returns.clamp(-5, 5)))
    ce_combat = -(targets[combat] * heads["combat"][combat].log_softmax(-1)).sum()
    ce_macro = -(targets[~combat] * heads["macro"][~combat].log_softmax(-1)).sum()
    action = torch.zeros(4, dtype=torch.long)
    logp = output.logits.log_softmax(-1)[:, 0].detach()
    loss, sums = masked_ppo_loss(output, action, logp, torch.zeros(4), returns, torch.ones_like(combat), config,
                                 targets, combat=combat)
    torch.testing.assert_close(sums[[1, 5]], torch.stack((ce_combat, ce_macro)).detach())
    torch.testing.assert_close(loss, ce_combat + ce_macro)
    biases = (model.value_mlp[-1].bias, model.value_mlp_macro[-1].bias)
    mixed = torch.autograd.grad(loss, biases, retain_graph=True)
    for index, valid in enumerate((combat, ~combat)):
        phase_loss, _ = masked_ppo_loss(output, action, logp, torch.zeros(4), returns, valid, config, targets,
                                        combat=combat)
        gradients = torch.autograd.grad(phase_loss, biases, retain_graph=True)
        assert torch.count_nonzero(gradients[index]) > 0
        assert torch.count_nonzero(gradients[1 - index]) == 0
        torch.testing.assert_close(mixed[index], gradients[index])

    values = torch.where(combat, output.value, output.value_macro).detach()
    rows["value"][:] = values.numpy()
    rows["logp"][:] = logp.numpy()
    optimizer = _optimizer_for(model, config)
    metrics, steps = ppo_update(model, model, optimizer, ExponentialMovingAverage(model), [rows], config,
                                torch.device("cpu"), 1, False)
    assert steps == 1
    for stage, select, expected_ce in (("combat", combat, ce_combat), ("macro", ~combat, ce_macro)):
        residual = returns[select] - values[select]
        assert metrics[f"ev_{stage}"] == pytest.approx(float(1 - residual.var() / returns[select].var()), abs=2e-6)
        assert metrics["loss_v" if stage == "combat" else "loss_v_macro"] == pytest.approx(float(expected_ce.detach()) / 2)


def test_reproduction_ppo_fullgraph_with_padding_and_future_targets(tmp_path):
    from opensts.trainers.fast_ddp_trainer import _TrainingPolicy, _optimizer_for

    torch.set_num_threads(1)
    options = STS2ModelConfig.reproduction(vocab_size=32, d_model=64, n_layers=1, n_heads=2,
                                          max_tokens=4, max_actions=3)
    cfg = FastSTS2Config(str(tmp_path), reproduction=True, model=options, minibatch=4, grad_accum=2, epochs=1)
    model = _TrainingPolicy(options)
    rows = rollout_arrays(options, 5)
    rows["header"][:, 11] = rows["combat"][:] = [True, False, True, False, True]
    rows["header"][:, 14] = [0, 1, 1, 1, 0]
    rows["action"][:] = [0, 1, 1, 2, 2]
    rows["cand_mask"][:] = True
    rows["cand_ints"][:, :, 0] = [1, 2, 3]
    rows["returns"][:] = [0, 1, 2, 3, 4]
    rows["value"][:] = [0, 0, 1, 0.5, 2]
    rows["advantage"][:] = [1, -2, 3, -4, 5]
    rows["fh_valid"][:] = [True, True, False, False, True]  # Non-combat/padding never train this head.
    rows["fh_target"][:] = [[1, -1, 0.5, 1, 0], [99] * 5, [np.nan] * 5, [0] * 5, [2, 1, -1, 0, 1]]
    with torch.no_grad():
        observation = tuple(torch.from_numpy(rows[name]) for name in OBS_FIELDS)
        output = model(*observation)
        rows["logp"][:] = output.logits.log_softmax(-1)[torch.arange(5), rows["action"].astype(int)]
        chosen = output.fh_pred[[0, 4], [0, 2]]
        target = torch.from_numpy(rows["fh_target"][[0, 4]])
        start_fh = (torch.nn.functional.mse_loss(chosen[:, :3], target[:, :3]) +
                    torch.nn.functional.binary_cross_entropy_with_logits(chosen[:, 3:], target[:, 3:]))
        loss, sums = masked_ppo_loss(
            output, torch.from_numpy(rows["action"]).long(), torch.from_numpy(rows["logp"]), torch.zeros(5),
            torch.from_numpy(rows["returns"]), torch.ones(5, dtype=torch.bool), cfg,
            combat=torch.from_numpy(rows["combat"]), fh_target=torch.from_numpy(rows["fh_target"]),
            fh_valid=torch.from_numpy(rows["fh_valid"]))
        assert sums[8] / sums[9] == pytest.approx(float(start_fh))
        assert loss == pytest.approx(float(cfg.value_coef * (sums[1] + sums[5]) -
                                          cfg.entropy_coef * sums[2] - cfg.ent_coef_macro * sums[6] +
                                          cfg.fh_loss_coef * sums[8] * 5 / 2))
    optimizer = _optimizer_for(model, cfg)
    before = {n: p.detach().clone() for n, p in model.named_parameters() if n.startswith(("fh_pred", "value_mlp_macro"))}
    ema = ExponentialMovingAverage(model)
    compiled = torch.compile(model, backend="eager", fullgraph=True, dynamic=False)
    metrics, steps = ppo_update(model, compiled, optimizer, ema, [rows], cfg, torch.device("cpu"), 1, False)
    assert steps == ema.updates == 2 and all(np.isfinite(value) for value in metrics.values())
    assert all(metrics[key] > 0 for key in ("loss_v_macro", "entropy_macro", "fh_loss"))
    assert metrics["macro_frac"] == pytest.approx(2 / 5)
    assert metrics["ev_combat"] == pytest.approx(0.75)
    assert metrics["ev_macro"] == pytest.approx(0.4375)
    assert metrics["muon_lr"] == pytest.approx(0.0006 * (0.1 + 0.9 * 2 / 50))
    assert optimizer.optimizers["muon"].param_groups[0]["momentum"] == 0.95
    assert optimizer.optimizers["muon"].param_groups[0]["nesterov"]
    updated = {n for n, p in model.named_parameters() if n in before and not torch.equal(p, before[n])}
    assert any(n.startswith("fh_pred") for n in updated)
    assert any(n.startswith("value_mlp_macro") for n in updated)


def test_rich_eval_counts_offers_fights_and_deck_by_act(tmp_path, monkeypatch):
    from opensts.trainers import fast_ddp_trainer as trainer

    catalog = tmp_path / "catalog.json"
    catalog.write_text('{"entities":[]}')
    (tmp_path / "vocab.txt").write_text(
        "<unk>\nCARD.BASH\nCARD.ANGER\nRELIC.BAG\nEVENTOPT:NEOW.A\nEVENTOPT:NEOW.B\nREST:HEAL\n"
        "CARD.STRIKE\nRELIC.BELL\nPOTION.BLOOD\nSHOP:PURGE\nENCOUNTER.GUARDIAN\n")
    cfg = FastSTS2Config(str(tmp_path), catalog_path=str(catalog), eval_seeds=("win", "lose", "stuck"), eval_envs=2)

    def obs(decision, *, act=0, floor=1, hp=60, gold=20, won=0, done=False, victory=False, combat=None,
            in_combat=False, stuck=False, options=((1, 0),), labels=None, deck=3):
        frame_ = parse_sts2_frame(bytearray(frame(23)))
        frame_.header[1:13] = [decision, deck, len(options), done, victory, act, floor, hp, 80, gold, in_combat, won]
        frame_.header[15] = stuck
        frame_.tok_ints = np.array([[4, 7, 7, -1, 0]] * deck, dtype=np.int32)
        frame_.tok_feats = np.zeros((deck, 20), dtype=np.float32)
        frame_.cand_ints = np.array([[kind, -1, -1, vid, 0] for kind, vid in options], dtype=np.int32).reshape(-1, 5)
        frame_.cand_feats = np.zeros((len(options), 12), dtype=np.float32)
        frame_.extra = {"combat": combat} if combat else {}
        frame_.labels = labels
        return frame_

    def fight(room, encounter, **kw):
        return obs(1, in_combat=True, combat={"room": room, "encounter": encounter}, **kw)

    scripts = {
        "win": [
            obs(6, options=((12, 4), (12, 5))),
            obs(3, floor=2, options=((7, 1), (7, 2), (8, 0))),  # Pick Bash.
            obs(3, floor=3, options=((8, 0), (7, 2))),  # Skip Anger.
            obs(5, floor=4, options=((10, 1), (10, 3))),  # Take another reward; Bag persists.
            obs(5, floor=4, options=((10, 3), (11, 0))),
            obs(9, floor=5, options=((17, 0), (16, 8))),  # Skip Bell.
            obs(7, floor=6, options=((13, 6),)),
            obs(7, floor=7, options=((13, 0),), labels=["REST:UPGRADE"]),
            *[obs(8, floor=8, options=(option,)) for option in ((14, 7), (14, 8), (14, 9), (14, 10), (11, 0))],
            fight("Monster", "Slimes", floor=9),
            fight("Boss", "Guardian", floor=16, hp=52, won=1),
            obs(11, act=1, floor=18, hp=48, gold=75, deck=5, won=2),
            obs(11, act=2, floor=35, hp=44, gold=50, deck=7, won=2),
            obs(12, act=2, floor=51, done=True, victory=True, hp=20, won=3, options=()),
        ],
        "lose": [
            fight("Elite", "Crusher", floor=8, hp=40, gold=30, deck=5),
            obs(12, floor=8, done=True, hp=0, options=()),
        ],
        "stuck": [
            fight("Boss", "Loop", floor=16),
            obs(0, floor=16, stuck=True, options=()),
        ],
    }
    lanes = {}

    def exchange(requests):
        out = {}
        for lane, (op, params) in requests.items():
            if op == "reset":
                lanes[lane] = iter(scripts[params["seed"]])
            else:
                assert params == {"action": 0}
            out[lane] = next(lanes[lane])
        return out

    env = Mock(return_value=nullcontext(SimpleNamespace(exchange=exchange)))
    monkeypatch.setattr(trainer, "STS2PipelinedVecEnv", env)
    model = Mock(return_value=SimpleNamespace(logits=torch.zeros(2, 1)))
    average = Mock(return_value=nullcontext())
    result = evaluate(model, SimpleNamespace(average_parameters=average), None, cfg, torch.device("cpu"), False, 3, 300)
    average.assert_called_once_with(model)
    assert env.call_args.args[1].snapshots and not env.call_args.args[1].allow_checkpoints
    assert result["cards"] == {"BASH": [1, 0, 0, 1, 0, 0], "ANGER": [2, 0, 0, 0, 0, 0],
                               "_SCREEN": [2, 0, 0, 1, 0, 0]}
    assert result["relics"] == {"BAG": [1, 0, 0, 1, 0, 0], "BELL": [1, 0, 0, 0, 0, 0],
                                "_SCREEN": [2, 0, 0, 1, 0, 0]}
    assert result["events"] == {"NEOW.A": [1, 0, 0, 1, 0, 0], "NEOW.B": [1, 0, 0, 0, 0, 0]}
    assert result["rest"] == {"heal": 1, "upgrade": 1}
    assert result["shop"] == {"card": 1, "relic": 1, "potion": 1, "purge": 1, "leave": 1}
    assert result["encounters"] == {"act1:Monster:Slimes": [1, 1, -0.1], "act1:Boss:Guardian": [1, 1, -0.05],
                                    "act1:Elite:Crusher": [0, 1, -0.5]}
    assert result["bosses"] == {"0:Guardian": [1, 1]}
    assert result["deaths"] == {"act1:Elite:Crusher": 1}
    assert result["deck_at"] == {"act1": [3, 11 / 3, 160 / 3, 70 / 3],
                                 "act2": [1, 5, 48, 75], "act3": [1, 7, 44, 50]}
    assert result["version"] == 3 and result["total_steps"] == 300 and result["time"] > 0
    assert result["runs"] == 3 and result["stuck"] == 1 and result["win_rate"] == 1 / 3
    assert [row["seed"] for row in result["seed_results"]] == list(cfg.seeds)
    json.dumps(result, allow_nan=False)


def test_curriculum_statistics_reduce_reports_and_outcomes_across_ranks(monkeypatch):
    from opensts.trainers import fast_ddp_trainer as trainer

    model = STS2ModelConfig(max_tokens=4, max_actions=3)
    first, second = rollout_arrays(model, 4), rollout_arrays(model, 3)
    first["run_end"][:] = [False, False, False, True]
    first["mode"][:2] = 1
    first["combat_end"][:2] = True
    first["combat_win"][0] = True
    first["combat_room"][:] = [3, 3, 0, 2]
    first["combat_act"][:] = [0, 1, 0, 1]
    first["act"][-1], first["floor"][-1] = 1, 22
    first["done"][-1], first["run_return"][-1] = True, -1.5
    first["decision_kind"][:] = [1, 1, 3, 6]
    first["combat"][:2] = True
    first["_actor_report"] = {"progress": 0.2, "restart_ends": 1, "restart_wins": 1}
    second["practice_end"][:] = True
    second["practice_win"][:] = [True, True, False]
    second["combat_room"][:] = [1, 2, 3]
    second["combat_act"][:] = [1, 0, 2]
    second["hp_delta"][:] = [-0.25, -0.125, -0.75]
    second["restart"][-1] = True  # Starts here; its outcome is reported in a different collection.
    second["stuck"][-1] = second["episode_end"][-1] = True
    second["decision_kind"][:] = [1, 8, 7]
    second["combat"][0] = True
    second["_actor_report"] = {"progress": 0.6, "act2_monster": 1, "act2_monster_wins": 1,
                               "mix_elite": 1, "mix_elite_wins": 1, "restart_ends": 1, "restart_wins": 0}
    device = torch.device("cpu")
    reduce = Mock(side_effect=lambda values: values)
    monkeypatch.setattr(trainer, "_global_sum", reduce)
    collect_statistics([(first, 4, 2, 6)], device, 0)
    rank0 = reduce.call_args.args[0]
    monkeypatch.setattr(trainer, "_global_sum", lambda values: values + rank0)
    monkeypatch.setattr(trainer.dist, "is_initialized", lambda: True)
    stats = collect_statistics([(second, 3, 2, 4)], device, 0)
    assert stats["run_episodes"] == 1 and stats["run_return"] == -1.5
    assert stats["combat_episodes"] == 3 and stats["hp_delta"] == -1.125 / 3
    assert stats["actual_bosses"] == [[1, 1], [0, 1], [0, 0]]
    assert stats["boss_wins"] == [0, 0, 0] and stats["boss_n"] == [0, 0, 1]
    assert stats["act2_monster"] == stats["mix_elite"] == [1, 1]
    assert stats["act1_elite"] == stats["mix_monster"] == [0, 0]
    assert stats["deaths"] == {"Monster": 0, "Elite": 1, "Boss": 0}
    assert stats["actions"] == {"CARD_REWARD": 1, "SHOP": 1, "EVENT": 1, "REST_SITE": 1}
    assert (stats["failure_pool_size"], stats["failure_restarts"], stats["failure_restart_win_rate"]) == (10, 2, 0.5)
    assert stats["failure_restart_starts"] == 1
    assert stats["progress"] == pytest.approx(0.4) and stats["macro_frac"] == 4 / 7 and stats["stuck"] == 1


def test_reproduction_cli_overlaps_rollouts_and_writes_metrics(runtime, tmp_path):
    try:
        probe = shared_memory.SharedMemory(create=True, size=1)
    except PermissionError:
        pytest.skip("POSIX shared memory is disabled by the test sandbox")
    else:
        probe.close()
        probe.unlink()
    run = tmp_path / "reproduction"
    config = tmp_path / "reproduction.json"
    config.write_text(json.dumps({"runtime_manifest": runtime[0].name, "run_dir": str(run), "actors": 1,
                                  "envs_per_actor": 2, "batch_steps": 24, "minibatch": 8, "epochs": 1,
                                  "total_steps": 72, "overlap_collect": True, "eval_runs": 2,
                                  "model": {"vocab_size": 64, "d_model": 16, "n_layers": 1, "n_heads": 2,
                                            "max_tokens": 8, "max_actions": 4}}))
    result = subprocess.run([sys.executable, "-m", "opensts.cli", "train-sts2", "--reproduction", "--config", str(config)],
                            capture_output=True, text=True, timeout=45)
    assert result.returncode == 0, result.stdout + result.stderr
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [row["total_steps"] for row in rows] == [24, 48, 72]
    assert [row["optimizer_steps"] for row in rows] == [3, 6, 9]
    assert [row["stale_steps"] for row in rows] == [0, 24, 24]
    assert all(0 <= row["progress"] <= 1 and row["fh_loss"] > 0 for row in rows)
    assert sum(row["combat_episodes"] for row in rows) > 0
    assert sum(row["run_episodes"] for row in rows) > 0
    assert all("events" in row and row["runs"] == 2 for row in
               map(json.loads, (run / "eval.jsonl").read_text().splitlines()))
    files = sorted((run / "checkpoints").glob("*.pt"))
    assert [file.name for file in files] == [f"ckpt-v{version:06d}.pt" for version in range(1, 4)]
    states = [torch.load(file, map_location="cpu", weights_only=True) for file in files]
    assert [state["optimizer"]["lr_schedule"]["step"] for state in states] == [3, 6, 9]
    assert all(state["raw"] and state["ema"] and state["optimizer"] and state["rng"] for state in states)


def test_reporting_worker_writes_future_labels_modes_and_curriculum_report(runtime, tmp_path, monkeypatch):
    from opensts.trainers import fast_ddp_trainer as trainer

    torch.set_num_threads(1)
    model_options = STS2ModelConfig.reproduction(vocab_size=64, d_model=16, n_layers=1, n_heads=2,
                                                max_tokens=8, max_actions=4)
    cfg = FastSTS2Config(str(tmp_path), reproduction=True, model=model_options, envs_per_actor=2)
    # Invoke the real worker logic with two in-memory banks; the fake game host
    # still runs in subprocesses and supplies the frames used for future labels.
    banks = [rollout_arrays(cfg.model, 26) for _ in range(2)]
    ring = SimpleNamespace(spec=SimpleNamespace(num_slots=2), slot=lambda index: banks[index])
    monkeypatch.setattr(trainer.RolloutShmRing, "attach", lambda _: nullcontext(ring))
    monkeypatch.setattr(trainer.signal, "signal", lambda *_: None)
    sent = []
    commands = iter((ROLLOUT_TOKEN.pack(1, 24, 0), ROLLOUT_TOKEN.pack(1, 24, (1 << 32) | 1),
                     ROLLOUT_TOKEN.pack(2, 0, 0)))
    connection = nullcontext()
    connection.recv_bytes = lambda _: next(commands)
    connection.send_bytes = sent.append
    trainer._reporting_worker(runtime[1], cfg.actor_binary, cfg.model, cfg.actor_settings(0), ring.spec,
                              0, trainer._TrainingPolicy(cfg.model), connection, banks=2)
    assert [ROLLOUT_TOKEN.unpack_from(token) for token in sent] == [(0, 24, 0), (0, 24, 1 << 32)]
    assert [json.loads(token[ROLLOUT_TOKEN.size:])["progress"] for token in sent] == [0, 0]
    for rows in banks:
        assert rows["fh_valid"][:24].any()
        assert rows["run_end"][:24].any()
        np.testing.assert_array_equal(rows["header"][:24, 14], rows["mode"][:24])
        assert np.isfinite(rows["returns"][:24]).all()
    assert banks[1]["practice_end"][:24].any()

    actor = LocalActors.__new__(LocalActors)
    actor.config, actor.lanes = cfg, 2
    actor.shared_policy = actor.gpu = None
    connection = Mock()
    connection.recv_bytes.side_effect = sent
    actor.connections = [connection]
    actor.selector = Mock()
    actor.selector.select.return_value = [(SimpleNamespace(data=connection), 1)]
    actor.ring = SimpleNamespace(slot=lambda bank, size: {key: values[:size] for key, values in banks[bank].items()})
    for version in (0, 1):
        batches = actor.collect(24, version, bank=version)
        assert batches[0][0]["_actor_report"] == {"actor_slot": 0, "progress": 0}
        assert collect_statistics(batches, torch.device("cpu"), 0, version)["progress"] == 0


@pytest.mark.parametrize("shape", [(3, 5), (5, 3)])
def test_bf16_muon_math_is_close_to_float32(shape):
    updates = torch.randn((4, *shape), generator=torch.Generator().manual_seed(42))
    updates[0].zero_()
    expected = torch.stack([orthogonalize(update) for update in updates])
    actual = _orthogonalize_batch(updates, 5)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.float(), expected, rtol=0.12, atol=0.06)


@pytest.mark.parametrize("device_type", ("cpu", "cuda"))
def test_muon_buckets_and_adamw_converge(device_type, monkeypatch):
    if device_type == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        pytest.skip("CUDA with BF16 is required")
    torch.manual_seed(42)
    model = torch.nn.Module()
    model.entity_body = torch.nn.ModuleList([torch.nn.Linear(5, 3), torch.nn.Linear(5, 3), torch.nn.Linear(3, 5)])
    model.head = torch.nn.Linear(3, 2)
    model.to(device_type)
    optimizer = PartitionedOptimizer(model, adam_lr=0.02, muon_lr=0.03)
    assert isinstance(optimizer.optimizers["muon"], Muon)
    assert bool(optimizer.optimizers["adamw"].param_groups[0]["fused"]) == (device_type == "cuda")
    sizes, bmm = [], torch.bmm

    def record(a, b):
        sizes.append((a.shape[0], a.dtype))
        return bmm(a, b)

    monkeypatch.setattr(torch, "bmm", record)
    for step in range(40):
        optimizer.zero_grad()
        loss = sum(param.square().sum() for param in model.parameters())
        if step == 0:
            initial = loss.detach()
        loss.backward()
        optimizer.step()
    assert loss.detach() < initial * 0.1
    if device_type == "cuda":
        assert sizes == ([(2, torch.bfloat16)] * 15 + [(1, torch.bfloat16)] * 15) * 40
    else:
        assert not sizes


@pytest.mark.parametrize("mode", ("default", "reduce-overhead"))
def test_entity_transformer_compile_modes(mode):
    config = STS2ModelConfig(vocab_size=16, d_model=8, n_layers=2, n_heads=1, max_tokens=3, max_actions=3)
    model = STS2EntityTransformer(config).eval()
    rows = rollout_arrays(config, 2)
    rows["tok_mask"][0, 0] = rows["cand_mask"][0, 0] = True
    inputs = [torch.from_numpy(rows[field]) for field in OBS_FIELDS]
    compiled = torch.compile(model, mode=mode, fullgraph=True, dynamic=False)
    with torch.inference_mode():
        expected = model(*inputs)
        actual = compiled(*inputs)
    torch.testing.assert_close(actual, expected)


def test_compiled_learner_warmup_preserves_training_state(tmp_path, monkeypatch):
    from opensts.trainers import fast_ddp_trainer as trainer

    options = STS2ModelConfig(vocab_size=16, d_model=8, n_layers=1, n_heads=1, max_tokens=3, max_actions=4)
    config = FastSTS2Config(str(tmp_path), model=options, minibatch=16, grad_accum=2)
    model = STS2EntityTransformer(options)
    compiled = torch.compile(model, backend="eager", fullgraph=True, dynamic=False)
    optimizer = PartitionedOptimizer(model)
    weights = {name: value.clone() for name, value in model.state_dict().items()}
    rng = torch.get_rng_state()
    calls, backward = [], []

    class Learner:
        @contextmanager
        def no_sync(self):
            calls.append("enter")
            yield
            calls.append("exit")

        def __call__(self, *inputs):
            calls.append("forward")
            torch.rand(1)
            for tensor, (dtype, shape) in zip(inputs, observation_fields(3, 4).values(), strict=True):
                assert tensor.shape == (4, *shape)
                assert tensor.dtype == torch.from_numpy(np.empty(0, dtype=dtype)).dtype
            return compiled(*inputs)

    model.action_head.weight.register_hook(lambda grad: backward.append("backward"))
    monkeypatch.setattr(trainer, "DistributedDataParallel", Learner)
    _warmup_compiled_learner(Learner(), optimizer, config, torch.device("cpu"), world=2, bf16=False)
    assert calls == ["enter", "forward", "exit"] and backward == ["backward"]
    assert all(param.grad is None for param in model.parameters())
    assert all(not part.state for part in optimizer.optimizers.values())
    torch.testing.assert_close(model.state_dict(), weights, rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), rng)


@pytest.mark.parametrize(("device_type", "overlap"), (("cuda", True), ("cuda", False), ("cpu", True)))
def test_learner_compile_disables_cuda_graphs_only_for_cuda_overlap(device_type, overlap, tmp_path, monkeypatch):
    from opensts.trainers import fast_ddp_trainer as trainer

    class CompileReached(Exception):
        pass

    device = torch.device(device_type)
    config = FastSTS2Config(str(tmp_path), compile=True, compile_mode="reduce-overhead", overlap_collect=overlap)
    raw = Mock()
    monkeypatch.setattr(trainer, "STS2EntityTransformer", Mock(return_value=Mock(to=Mock(return_value=raw))))
    compile_model = Mock(side_effect=CompileReached)
    monkeypatch.setattr(torch, "compile", compile_model)
    with pytest.raises(CompileReached):
        trainer._train_rank(0, 1, config, None, device, bf16=False)
    options = ({"options": {"triton.cudagraphs": False}} if device_type == "cuda" and overlap
               else {"mode": "reduce-overhead"})
    compile_model.assert_called_once_with(raw, dynamic=False, fullgraph=True, **options)


def test_local_actors_use_high_priority_inference_stream(tmp_path, monkeypatch):
    from opensts.trainers import fast_ddp_trainer as trainer

    device = torch.device("cuda:0")
    config = FastSTS2Config(str(tmp_path), actors=1, overlap_collect=True)
    context = trainer.mp.get_context("spawn")
    monkeypatch.setattr(context, "Process", Mock(return_value=Mock(is_alive=Mock(return_value=False))))
    monkeypatch.setattr(trainer, "RolloutShmRing", Mock(return_value=MagicMock()))
    current, inference = Mock(), Mock(device=device)
    make_stream = Mock(return_value=inference)
    monkeypatch.setattr(torch.cuda, "Stream", make_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", Mock(return_value=current))
    server = Mock()
    monkeypatch.setattr(trainer, "GPUInferenceServer", server)
    raw = torch.nn.Linear(2, 2)
    with ExitStack() as stack:
        actors = LocalActors(None, config, 0, raw, raw, device, True, 1, stack)
        make_stream.assert_called_once_with(device=device, priority=-1)
        assert server.call_args.kwargs["stream"] is inference
        assert server.call_args.args[0] is actors.inference_model
        assert actors.inference_model is not raw
        inference.wait_stream.assert_called_once_with(current)

        inference.wait_stream.reset_mock()
        with torch.no_grad():
            raw.weight.add_(1)
        torch.testing.assert_close(actors.inference_model.weight + 1, raw.weight)
        actors.refresh_policy()
        torch.testing.assert_close(actors.inference_model.weight, raw.weight)
        inference.wait_stream.assert_called_once_with(current)


@pytest.mark.parametrize("supplied", ("none", "default", "side"))
def test_inference_graph_capture_uses_high_priority_fallback(supplied, monkeypatch):
    device = torch.device("cuda:0")
    current, default, side, fallback = Mock(), Mock(), Mock(), Mock()
    graph = Mock()
    make_stream, use_stream = Mock(return_value=fallback), Mock(side_effect=lambda _: nullcontext())
    capture = Mock(side_effect=lambda *args, **kwargs: nullcontext())
    for name, fake in {"device": lambda _: nullcontext(), "current_stream": lambda _: current,
                       "default_stream": lambda _: default, "Stream": make_stream, "stream": use_stream,
                       "CUDAGraph": lambda: graph, "graph": capture}.items():
        monkeypatch.setattr(torch.cuda, name, fake)

    noise = torch.ones((1, 2))
    monkeypatch.setattr(torch, "ones", Mock(return_value=noise))
    server = GPUInferenceServer.__new__(GPUInferenceServer)
    server.device, server.cpu, server.bf16 = device, (), False
    server.stream = {"none": None, "default": default, "side": side}[supplied]
    server.model = Mock(return_value=STS2PolicyOutput(noise, noise[:, 0], None))
    server._capture(1, 2)

    stream = side if supplied == "side" else fallback
    if supplied == "side":
        make_stream.assert_not_called()
    else:
        make_stream.assert_called_once_with(device=device, priority=-1)
    use_stream.assert_called_once_with(stream)
    capture.assert_called_once_with(graph, stream=stream)
    stream.wait_stream.assert_called_once_with(current)
    current.wait_stream.assert_called_once_with(stream)
    assert server.graph is graph


@pytest.mark.parametrize("device_type", ("cpu", "cuda"))
def test_entity_transformer_native_sdpa_matches_legacy_penalty(device_type, monkeypatch):
    if device_type == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        pytest.skip("CUDA with BF16 is required")
    from torch.nn import functional as F

    config = STS2ModelConfig(vocab_size=16, d_model=64, n_layers=2, n_heads=2,
                             max_tokens=8, max_actions=4, value_bins=5)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = STS2EntityTransformer(config).to(device_type).eval()
    rows = rollout_arrays(config, 2)
    pack_frame_into(parse_sts2_frame(frame(23)), *(rows[field][0] for field in OBS_FIELDS),
                    config.max_tokens, config.max_actions, vocab_size=config.vocab_size)
    inputs = [torch.from_numpy(rows[field]).to(device_type) for field in OBS_FIELDS]

    def pretend_cuda(_module, _args, prefix):
        # Only the device check is mocked. CPU BF16 still computes both outputs.
        proxy = MagicMock(is_cuda=True, dtype=prefix.dtype)
        proxy.__getitem__.side_effect = prefix.__getitem__
        return proxy

    sdpa = Mock(wraps=F.scaled_dot_product_attention)
    monkeypatch.setattr(F, "scaled_dot_product_attention", sdpa)
    outputs = []
    with ExitStack() as stack, torch.inference_mode(), torch.autocast(device_type, dtype=torch.bfloat16):
        if device_type == "cpu":
            stack.enter_context(model.header_features.register_forward_hook(pretend_cuda))
        for setting in (None, "1", "0"):
            if setting is None:
                monkeypatch.delenv("OPENSTS_NATIVE_SDPA_MASK", raising=False)
            else:
                monkeypatch.setenv("OPENSTS_NATIVE_SDPA_MASK", setting)
            sdpa.reset_mock()
            outputs.append(model(*inputs))
            assert sdpa.call_count == config.n_layers
            for args, kwargs in sdpa.call_args_list:
                assert args[0].shape[-1] == (40 if setting == "0" else 32)
                assert ("attn_mask" in kwargs) == (setting != "0")
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
    torch.testing.assert_close(outputs[0], outputs[2], atol=0.018, rtol=0.02)
