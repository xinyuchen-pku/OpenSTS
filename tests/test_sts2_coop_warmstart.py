"""Co-op host, checkpoint compatibility, and episode telemetry tests."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import socket
import sys
from time import monotonic, sleep

from fake_sts2_binary_host import frame
import numpy as np
import pytest
import torch

from opensts.env.backends.sts2_csharp import STS2BinaryConfig, STS2BinaryHost, STS2Runtime, TURBO_FLAGS
from opensts.env.backends.sts2_protocol import parse_sts2_frame
from opensts.env.shm_ring import OBS_FIELDS, rollout_fields
from opensts.models.ema import ExponentialMovingAverage
from opensts.models.sts2_entity_transformer import (ALLY, CREATURE, STS2EntityTransformer, STS2ModelConfig,
                                                    load_content_table_file, load_pretrained_weights)
from opensts.trainers import fast_ddp_trainer as trainer
from opensts.trainers import sts2_remote
from opensts.trainers.sts2_cli import _train_args, add_sts2_commands
from opensts.trainers.sts2_rollout import CPUInference, RolloutActor


CPU = torch.device("cpu")
DIMS = dict(vocab_size=16, d_model=16, n_layers=2, n_heads=2, max_tokens=8, max_actions=4)

BOTH = dict(players=2, p0_hp=40, p0_max_hp=80, p1_hp=45, p1_max_hp=60, p0_alive=1, p1_alive=1,
            p0_deck=12, p1_deck=14, p0_gold=50, p1_gold=60, p0_deaths=0, p1_deaths=1, revives=1,
            p0_turns=7, p1_turns=8, combats_total=8, combats_both_alive=6, combats_single_survivor=2)
SINGLE = BOTH | dict(p0_hp=0, p1_hp=30, p0_alive=0, p0_deaths=2, p1_deaths=0, revives=2, p0_deck=16,
                     p1_deck=18, p0_gold=70, p1_gold=90, p0_turns=11, p1_turns=12, combats_total=6,
                     combats_both_alive=3, combats_single_survivor=3)
LOSS = BOTH | dict(p0_hp=20, p1_hp=0, p1_alive=0, p0_deaths=1, p1_deaths=2, revives=0, p0_deck=20,
                   p1_deck=22, p0_gold=90, p1_gold=120, p0_turns=15, p1_turns=16, combats_total=4,
                   combats_both_alive=0, combats_single_survivor=3)
EPISODES = [(True, BOTH), (True, SINGLE), (False, LOSS), (True, None)]
EXPECTED = dict(coop_episodes=3, coop_both_alive_win_rate=1/3, coop_single_survivor_win_rate=1/3,
                coop_p0_alive_rate=2/3, coop_p1_alive_rate=2/3, coop_p0_hp_frac=1/4,
                coop_p1_hp_frac=5/12, coop_team_hp_frac=9/28, coop_p0_deck=16, coop_p1_deck=18,
                coop_p0_gold=70, coop_p1_gold=90, coop_p0_deaths_mean=1, coop_p1_deaths_mean=1,
                coop_revives_mean=1, coop_p0_turns_mean=11, coop_p1_turns_mean=12,
                coop_combats_both_alive_rate=1/2, coop_combats_single_survivor_rate=4/9)


def _coop_metrics(row):
    return {key: value for key, value in row.items() if key.startswith("coop_")}


@pytest.fixture
def coop_runtime(tmp_path):
    host = tmp_path / "coop_host.py"
    host.write_text('''
import json
import os
import runpy
import sys

fixture = runpy.run_path(sys.argv[1])
episodes = json.loads(sys.argv[2])
episode = -1
for line in sys.stdin.buffer:
    request = {"op": "step"} if line.startswith(b"s:") else json.loads(line)
    if request["op"] == "reset":
        reset = request
        seed = str(reset["seed"])
        episode = int(seed[-1]) if seed.startswith("eval-") else episode + 1
        fixture["send"](fixture["frame"](23, on_map=True))
    elif request["op"] == "timing":
        fixture["send"]({"reset": reset, "players_env": os.environ.get("OPENSTS_PLAYERS")})
    else:
        win, coop = episodes[episode % len(episodes)]
        extra = {"coop": coop} if coop is not None and reset.get("players", 1) > 1 else {}
        fixture["send"](fixture["frame"](23, step=1, terminal=True, win=win, extra=extra))
''', encoding="utf-8")
    fake_host = Path(__file__).with_name("fake_sts2_binary_host.py")
    return STS2Runtime(sys.executable, str(host), args=(str(fake_host), json.dumps(EPISODES)))


@pytest.mark.parametrize("players", [1, 2])
def test_player_count_reaches_host(coop_runtime, monkeypatch, players):
    monkeypatch.delenv("OPENSTS_PLAYERS", raising=False)
    config = STS2BinaryConfig(players=players)
    with STS2BinaryHost(coop_runtime, config) as host:
        host.reset("fixture")
        timing = host.timing()
    expected = {name: getattr(config, name) for name in (*TURBO_FLAGS, "compact_observation", "snapshots",
                                                         "allow_checkpoints", "mode", "character", "ascension")}
    expected.update(op="reset", seed="fixture")
    if players > 1:
        expected["players"] = players
    assert timing == {"reset": expected, "players_env": "2" if players == 2 else None}


@pytest.mark.parametrize("players", [0, -1, 1.5, True])
def test_player_count_must_be_positive_integer(players):
    with pytest.raises(ValueError, match="players"):
        STS2BinaryConfig(players=players)


def test_cli_applies_coop_and_warm_start_options(coop_runtime, tmp_path):
    parser = argparse.ArgumentParser()
    add_sts2_commands(parser.add_subparsers(dest="command"))
    base = ["train-sts2", "--run-dir", str(tmp_path), "--dotnet", coop_runtime.dotnet, "--dll", coop_runtime.dll]
    config, _ = _train_args(parser.parse_args(base))
    assert config.binary.players == 1 and not config.model.obs_coop
    assert config.init_from is None and config.content_table_path is None

    config_path = tmp_path / "train.json"
    config_path.write_text(json.dumps({"init_from": "weights.pt", "content_table_path": "features.pt"}))
    supplied = base + ["--config", str(config_path), "--players", "2", "--obs-coop", "--init-from", "override.pt"]
    config, _ = _train_args(parser.parse_args(supplied))
    assert config.binary.players == 2 and config.model.obs_coop
    assert config.init_from == "override.pt" and Path(config.content_table_path) == tmp_path / "features.pt"
    config, _ = _train_args(parser.parse_args(base + ["--content-table", "override.pt"]))
    assert config.content_table_path == "override.pt"


def _reference_layout_key(name):
    heads = {"decision_emb": "dec_emb", "cand_mlp_macro": "cand_mlp_m", "value_mlp_macro": "value_mlp_m",
             "kind_ext": "kind_x"}
    blocks = {"norm": "norm1", "qkv.weight": "self_attn.in_proj_weight", "qkv.bias": "self_attn.in_proj_bias",
              "out": "self_attn.out_proj", "ff_norm": "norm2", "ff_in": "linear1", "ff_out": "linear2"}
    parts = name.split(".")
    if parts[0] == "entity_body":
        block = ".".join(parts[2:]) if parts[2] == "qkv" else parts[2]
        suffix = "" if parts[2] == "qkv" else "." + parts[3]
        return f"module.encoder.layers.{parts[1]}.{blocks[block]}{suffix}"
    return "module." + ".".join([heads.get(parts[0], parts[0]), *parts[1:]])


def test_warm_start_maps_reference_weights_and_content_columns(tmp_path):
    torch.manual_seed(71)
    config = STS2ModelConfig.reproduction(**DIMS)
    source = STS2EntityTransformer(config, content_table=torch.zeros(config.vocab_size, 3))
    source_weights = {name: torch.randn_like(tensor) for name, tensor in source.state_dict().items()
                      if not name.startswith("macro_attention.")}
    checkpoint = tmp_path / "reference.pt"
    torch.save({"ema": {"shadow": {_reference_layout_key(key): value for key, value in source_weights.items()}},
                "model": source.state_dict(), "content_names": ["a", "b", "c"]}, checkpoint)

    table_file = tmp_path / "content.pt"
    content = torch.arange(config.vocab_size * 4).reshape(config.vocab_size, 4)
    torch.save({"table": content, "names": ["c", "new", "a", "b"]}, table_file)
    table, names = load_content_table_file(table_file)
    torch.testing.assert_close(table, content.float())
    target = STS2EntityTransformer(config, content_table=table)
    summary = load_pretrained_weights(target, checkpoint, content_names=names)
    assert summary == {"mapped": len(source_weights), "total": len(source_weights), "extra": [],
                       "missing": [name for name in target.state_dict() if name.startswith("macro_attention.")]}
    for name, tensor in source_weights.items():
        if name == "content_proj.weight":
            tensor = torch.stack((tensor[:, 2], torch.zeros_like(tensor[:, 0]), tensor[:, 0], tensor[:, 1]), dim=1)
        torch.testing.assert_close(target.state_dict()[name], tensor, rtol=0, atol=0)
    assert torch.count_nonzero(target.macro_attention.out.weight) == 0
    assert torch.count_nonzero(target.macro_attention.out.bias) == 0
    candidates, tokens = torch.randn(1, 3, config.d_model), torch.randn(1, 4, config.d_model)
    attended = target.macro_attention(candidates, tokens, torch.ones(1, 4, dtype=torch.bool))
    torch.testing.assert_close(candidates, attended, rtol=0, atol=0)


@pytest.mark.parametrize("key", ["ema", "ema_state", "model", "state", "raw"])
def test_native_warm_start_keeps_matching_weights(tmp_path, key):
    config = STS2ModelConfig.reproduction(**DIMS)
    source, target = STS2EntityTransformer(config), STS2EntityTransformer(config)
    weights = source.state_dict()
    named = dict(weights) | {"irrelevant.weight": torch.zeros(1), "feat.weight": torch.zeros(1)}
    checkpoint = tmp_path / "native.pt"
    torch.save({key: named, "ema": None} if key != "ema" else {key: named}, checkpoint)
    summary = load_pretrained_weights(target, checkpoint)
    assert summary == {"mapped": len(weights) - 1, "total": len(weights) + 1, "missing": ["feat.weight"],
                       "extra": ["feat.weight", "irrelevant.weight"]}
    for name in weights.keys() - {"feat.weight"}:
        torch.testing.assert_close(target.state_dict()[name], weights[name], rtol=0, atol=0)
    assert torch.count_nonzero(target.macro_attention.out.weight) > 0


def _observation(config):
    generator = torch.Generator().manual_seed(19)
    header = torch.zeros(2, 34, dtype=torch.int32)
    header[:, 11] = torch.tensor([0, 1])
    tokens = torch.zeros(2, config.max_tokens, 5, dtype=torch.int32)
    tokens[:, :4, 0] = torch.tensor([1, CREATURE, CREATURE, CREATURE])
    tokens[:, 1:4, 2] = torch.tensor([ALLY, 2, ALLY])
    tokens[:, 1:4, 1] = torch.tensor([2, 3, 4])
    features = torch.zeros(2, config.max_tokens, 20)
    features[:, 1, :4] = torch.tensor([15.0, 30.0, 3.0, 1.0])
    features[:, 2:4, :4] = 9
    features[:, 1:4, 15] = 1
    valid = torch.arange(config.max_tokens).expand(2, -1) < 3
    candidates = torch.zeros(2, config.max_actions, 5, dtype=torch.int32)
    candidates[..., 0] = torch.arange(config.max_actions)
    candidates[..., 1:3] = torch.tensor([1, 0])
    candidate_features = torch.rand(2, config.max_actions, 12, generator=generator)
    legal = torch.ones(2, config.max_actions, dtype=torch.bool)
    return header, tokens, features, valid, candidates, candidate_features, legal


@pytest.mark.parametrize("reference", [False, True])
def test_coop_adapter_is_exact_at_warm_start_and_learns(tmp_path, reference):
    torch.manual_seed(122)
    config = (STS2ModelConfig.reproduction if reference else STS2ModelConfig)(**DIMS)
    source = STS2EntityTransformer(config)
    checkpoint = tmp_path / "single_player.pt"
    torch.save({"ema": {"shadow": source.state_dict()}}, checkpoint)
    coop = STS2EntityTransformer(replace(config, obs_coop=True))
    assert load_pretrained_weights(coop, checkpoint)["missing"] == [
        "coop_ally_proj.weight", "coop_summary_proj.weight"]
    inputs = _observation(config)
    with torch.no_grad():
        baseline = source(*inputs)
    output = coop(*inputs)
    for actual, expected in zip(output, baseline, strict=True):
        if expected is not None:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    output.logits.square().sum().add(output.value.square().sum()).backward()
    for projection in (coop.coop_ally_proj, coop.coop_summary_proj):
        assert torch.count_nonzero(projection.weight) == 0
        assert torch.count_nonzero(projection.weight.grad) > 0

    # A masked ally and an enemy both have the marker, but neither may contribute.
    inputs[2][:, 1, 15] = 0
    with torch.no_grad():
        for projection in (coop.coop_ally_proj, coop.coop_summary_proj):
            projection.weight.fill_(0.5)
        baseline, output = source(*inputs), coop(*inputs)
        torch.testing.assert_close(output.logits, baseline.logits, rtol=0, atol=0)
        torch.testing.assert_close(output.value, baseline.value, rtol=0, atol=0)


def _config(tmp_path, players=2, **overrides):
    options = dict(actors=1, envs_per_actor=1, batch_steps=4, minibatch=4, epochs=1, total_steps=4,
                   eval_seeds=("eval-0", "eval-1", "eval-2", "eval-3"), eval_envs=2,
                   binary=STS2BinaryConfig(players=players), model=STS2ModelConfig(**DIMS))
    return trainer.FastSTS2Config(str(tmp_path), **(options | overrides))


def test_training_warm_start_logs_local_and_evaluation_telemetry(tmp_path, coop_runtime, monkeypatch):
    config = _config(tmp_path / "run", resume="latest", init_from=str(tmp_path / "source.pt"),
                     content_table_path=str(tmp_path / "table.pt"), model=STS2ModelConfig(obs_coop=True, **DIMS))
    content = torch.arange(config.model.vocab_size * 2).float().reshape(-1, 2) / 100
    torch.save(content, config.content_table_path)
    table, names = load_content_table_file(config.content_table_path)
    assert names is None
    torch.testing.assert_close(table, content)
    source = STS2EntityTransformer(replace(config.model, obs_coop=False), content_table=content)
    with torch.no_grad():
        source.content_proj.weight.fill_(0.1)
    torch.save({"ema": source.state_dict(), "version": 42, "total_steps": 2048}, config.init_from)
    train_update = trainer.ppo_update
    starts = []

    def verify_update(raw, learner, optimizer, ema, rollouts, *args, **kwargs):
        if not starts:
            assert ema.updates == 0 and kwargs["version"] == 1
            assert not any(part.state for part in optimizer.optimizers.values())
            torch.testing.assert_close(raw.state_dict(), ema.shadow, rtol=0, atol=0)
            torch.testing.assert_close(raw.content_table, content, rtol=0, atol=0)
            for name, weight in source.state_dict().items():
                torch.testing.assert_close(raw.state_dict()[name], weight, rtol=0, atol=0)
            assert _coop_metrics(trainer.collect_statistics(
                [(rows, len(rows["action"]), 1, 0) for rows in rollouts], CPU, 0)) == pytest.approx(EXPECTED)
        starts.append(kwargs["version"])
        return train_update(raw, learner, optimizer, ema, rollouts, *args, **kwargs)

    monkeypatch.setattr(trainer, "ppo_update", verify_update)
    latest = trainer.FastSTS2Trainer(config, coop_runtime).run()
    assert starts == [1] and latest.is_file()
    run = Path(config.run_dir)
    metrics = json.loads((run / "metrics.jsonl").read_text())
    evaluation = json.loads((run / "eval.jsonl").read_text())
    assert metrics["warm_start"]["mapped"] == len(source.state_dict())
    assert metrics["total_steps"] == 4 and metrics["optimizer_steps"] == 1 and metrics["version"] == 1
    assert _coop_metrics(metrics) == _coop_metrics(evaluation) == pytest.approx(EXPECTED)
    assert [row.get("coop") for row in evaluation["seed_results"]] == [coop for _, coop in EPISODES]
    assert "coop" not in evaluation["seed_results"][-1]

    resumed = replace(config, init_from=str(tmp_path / "does-not-exist.pt"), total_steps=8)
    assert trainer.FastSTS2Trainer(resumed, coop_runtime).run() == latest
    assert starts == [1, 2]
    last = json.loads((run / "metrics.jsonl").read_text().splitlines()[-1])
    assert last["version"] == 2 and last["optimizer_steps"] == 2 and "warm_start" not in last


def test_single_player_eval_uses_legacy_fields(tmp_path, coop_runtime):
    config = _config(tmp_path, players=1)
    policy = STS2EntityTransformer(config.model)
    result = trainer.evaluate(policy, ExponentialMovingAverage(policy), coop_runtime, config, CPU, False, 0, 0)
    assert result["runs"] == 4 and result["win_rate"] == 0.75
    assert not _coop_metrics(result)
    assert all("coop" not in row for row in result["seed_results"])


def test_remote_cpu_collector_receives_content_and_returns_coop_totals(tmp_path, coop_runtime):
    token_file = tmp_path / "token"
    token_file.write_bytes(b"fixture-token-for-local-tests")
    config = _config(tmp_path, remote_token_file=str(token_file), remote_inference="cpu", batch_steps=8)
    content = torch.rand(config.model.vocab_size, 3)
    model = STS2EntityTransformer(config.model, content_table=content)
    with torch.no_grad():
        model.content_proj.weight.fill_(0.125)

    def collect(port):
        with socket.create_connection(("127.0.0.1", port), timeout=10) as connection:
            sts2_remote._collector_session(connection, token_file.read_bytes(), coop_runtime, lanes=1)

    with ThreadPoolExecutor(max_workers=1) as threads, sts2_remote.RemoteCollectorServer(
            config, content_table=content) as server:
        worker = threads.submit(collect, server.listener.getsockname()[1])
        deadline = monotonic() + 10
        while not server.sessions and not worker.done() and monotonic() < deadline:
            sleep(0.01)
        assert server.sessions
        assignments = server.submit(model, version=1, count=8)
        batches, missing = server.results(assignments)
        assert not missing and len(batches) == 1
        assert _coop_metrics(trainer.collect_statistics(batches, CPU, 4, 1)) == pytest.approx(EXPECTED)
        rows = batches[0][0]
        with torch.inference_mode():
            policy = model(*(torch.from_numpy(rows[key]) for key in OBS_FIELDS))
            expected_logp = policy.logits.log_softmax(-1).gather(1, torch.from_numpy(rows["action"]).long()[:, None])
        np.testing.assert_allclose(rows["logp"], expected_logp[:, 0].numpy(), rtol=0, atol=1e-6)
        np.testing.assert_allclose(rows["value"], policy.value.numpy(), rtol=0, atol=1e-6)
    worker.result(timeout=10)


def _distributed_stats(rank, store, directory):
    torch.set_num_threads(1)
    torch.distributed.init_process_group("gloo", init_method=store, rank=rank, world_size=2)
    try:
        config = _config(directory)
        model = STS2EntityTransformer(config.model)
        rollout = {name: np.zeros((4 + config.envs_per_actor, *shape), dtype=dtype)
                   for name, (dtype, shape) in rollout_fields(config.model.max_tokens, config.model.max_actions).items()}
        actor = RolloutActor(None, rollout, config.model, config.actor_settings(rank), CPUInference(model, rollout, 19))
        for owners in ((0, 0, 0, 0), (0, 1, 1, 0)):
            actor.coop_totals = None
            for row, (win, coop) in enumerate(EPISODES):
                actor.frames[0] = parse_sts2_frame(frame(23))
                extra = {"coop": coop} if owners[row] == rank and coop is not None else {}
                terminal = parse_sts2_frame(frame(23, terminal=True, win=win, extra=extra))
                actor._record_transition(0, row, terminal, 0)
            rows = {key: value[:4] for key, value in rollout.items()}
            if actor.coop_totals is not None:
                rows["_coop_totals"] = actor.coop_totals
            result = trainer.collect_statistics([(rows, 4, 1, 0)], CPU, 0)
            assert result["run_episodes"] == 8
            assert _coop_metrics(result) == pytest.approx(EXPECTED)
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Gloo is unavailable")
def test_coop_ddp_reduces_on_rank_without_coop(tmp_path):
    torch.multiprocessing.spawn(_distributed_stats, args=((tmp_path / "gloo").as_uri(), str(tmp_path)), nprocs=2)
