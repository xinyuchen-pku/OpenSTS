"""Co-op host, rollout, checkpoint compatibility, and episode telemetry tests."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import socket
from struct import pack
import sys
from time import monotonic, sleep
from types import SimpleNamespace

from fake_sts2_binary_host import frame
import numpy as np
import pytest
import torch

from opensts.env.backends.sts2_csharp import STS2BinaryConfig, STS2BinaryHost, STS2Runtime, TURBO_FLAGS
from opensts.env.backends.sts2_protocol import STS2Frame, parse_sts2_frame
from opensts.env.shm_ring import OBS_FIELDS, observation_fields, pack_observation, rollout_fields
from opensts.models.ema import ExponentialMovingAverage
from opensts.models.sts2_entity_transformer import (ALLY, CARD, COMBAT_STAT, CREATURE, DECK, DISCARD, DRAW, EXHAUST,
                                                    GLOBAL, HAND, ORB, POWER, RELIC, STS2EntityTransformer,
                                                    STS2ModelConfig, _teammate_features, _token_player_slots,
                                                    load_content_table_file, load_pretrained_weights)
from opensts.trainers import fast_ddp_trainer as trainer
from opensts.trainers import sts2_remote
from opensts.trainers.sts2_cli import _train_args, add_sts2_commands
from opensts.trainers.sts2_rollout import (BUY, CLAIM_REWARD, DISCARD_POTION, MAP, POTION, REWARDS, SHOP,
                                          ActorSettings, CPUInference, EpisodeState, FutureObservation, RolloutActor,
                                          _deck_view, _label_fight, hp_potential, run_reward)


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


def _player_frame(vitals=((70, 80), (20, 80)), *, player_ids=(2, 2), active=0, decision=1, action=1,
                  action_content=0, potions=(), done=False, victory=False, extra=None):
    # Model the perspective change by putting self first and marking the teammate.
    order = (active, *(i for i in range(len(vitals)) if i != active))
    token_ints = [(CREATURE, player_ids[i], ALLY, -1, 0) for i in order]
    token_ints += [(CREATURE, 3, ALLY, -1, 0), (CREATURE, 4, 2, -1, 0)]
    token_ints += [(POTION, potion, ALLY, 0, 0) for potion in potions]
    token_feats = np.zeros((len(token_ints), 20), dtype=np.float32)
    for row, i in enumerate(order):
        token_feats[row, :2] = vitals[i]
        token_feats[row, [3, 5, 15]] = [vitals[i][0] > 0, 1, i != active]
    # An ally summon and an enemy must never contribute to team vitals.
    token_feats[len(order), :4] = [30, 30, 0, 1]
    token_feats[len(order) + 1, :6] = [50, 50, 0, 1, 0, 1]
    header = np.zeros(34, dtype=np.int32)
    header[:13] = [23, decision, len(token_ints), int(not done), done, victory, 2, 7,
                   *vitals[active], 0, decision == 1 and not done, int(victory)]
    candidates = np.array([[action, -1, 0, action_content, 0]], dtype=np.int32)[:header[3]]
    return STS2Frame(header, np.array(token_ints, dtype=np.int32), token_feats,
                     np.zeros((len(token_ints), 2), dtype=np.float32), candidates,
                     np.zeros((len(candidates), 12), dtype=np.float32), extra=extra or {})


def _rollout_settings():
    return ActorSettings(1, 11, 12, 0, 4, 0, 100, 5, shaped_rewards=True, run_hp_shaping=0.9)


def _rollout_actor(first):
    rows = {name: np.zeros((5, *shape), dtype=dtype) for name, (dtype, shape) in
            rollout_fields(DIMS["max_tokens"], DIMS["max_actions"]).items()}
    env = SimpleNamespace(config=STS2BinaryConfig(players=2))
    actor = RolloutActor(env, rows, STS2ModelConfig(**DIMS), _rollout_settings(), None)
    actor.resetting.add(0)
    actor._receive_reset(0, first)
    return actor, rows


@pytest.mark.parametrize("player", [0, 1])
@pytest.mark.parametrize("change", [0, -10, 10])
def test_coop_run_hp_shaping_is_exact_across_perspective_switch(player, change):
    settings = _rollout_settings()
    before = ((70, 80), (20, 80))
    after = tuple((hp + (change if i == player else 0), mhp) for i, (hp, mhp) in enumerate(before))
    state = EpisodeState(floor=7, act=2, max_hp=80)
    potential_before = sum(hp_potential(settings, hp, mhp, 80) for hp, mhp in before) / 2
    potential_after = sum(hp_potential(settings, hp, mhp, 80) for hp, mhp in after) / 2
    expected = potential_after - potential_before
    assert np.sign(expected) == np.sign(change)
    for active in (0, 1):
        assert run_reward(settings, state, _player_frame(before, active=active),
                          _player_frame(after, active=1 - active), False, False, False) == expected


def test_coop_victory_uses_pre_victory_hp_for_reward_labels_and_episode_delta():
    # Odd total starting HP verifies that run telemetry preserves the exact mean.
    before = _player_frame(((71, 80), (20, 60)))
    after = _player_frame(((0, 0), (0, 0)), active=1, decision=0, done=True, victory=True,
                          extra={"coop": BOTH | dict(p0_hp=71, p1_hp=20)})
    actor, rows = _rollout_actor(before)
    state, settings = actor.episodes[0], actor.settings
    assert (state.hp_start, state.max_hp) == (46, 70)
    assert actor._record_transition(0, 0, after, 1) == (True, True)
    assert rows["reward"][0] == settings.victory_reward + settings.act3_boss2_reward
    assert rows["hp_delta"][0] == 0.0
    summary = FutureObservation.from_frame(after)
    assert (summary.hp, summary.max_hp) == (91.0, 140.0)


def test_coop_episode_hp_delta_counts_damage_to_the_inactive_player():
    actor, rows = _rollout_actor(_player_frame(((71, 80), (20, 60)), active=1))
    after = _player_frame(((61, 80), (20, 60)), active=1, decision=0, done=True)
    assert actor._record_transition(0, 0, after, 1) == (True, True)
    assert rows["hp_delta"][0] == np.float32(-5 / 70)


@pytest.mark.parametrize("damaged", [None, 0, 1], ids=["no-damage", "p0-damage", "p1-damage"])
def test_coop_future_hp_target_counts_damage_across_perspective_switches(damaged):
    before = FutureObservation.from_frame(_player_frame(active=0))
    swapped = FutureObservation.from_frame(_player_frame(active=1))
    vitals = tuple((hp - (10 if i == damaged else 0), 80) for i, hp in enumerate((70, 20)))
    after = FutureObservation.from_frame(_player_frame(vitals, active=0))
    assert before.hp == swapped.hp == 90.0
    damage = 0 if damaged is None else 10
    assert after.hp == 90.0 - damage
    assert before.max_hp == swapped.max_hp == after.max_hp == 160.0
    valid, target = _label_fight([before, swapped], [0, 0], [0, 0], after, 0, 1, complete=False, lost=False)
    np.testing.assert_array_equal(valid, [True, True])
    np.testing.assert_array_equal(target[:, 1], np.array([0, -damage / 160], dtype=np.float32))


@pytest.mark.parametrize("vitals", [((70, 80), (20, 80)), ((70, 80), (70, 80))],
                         ids=["different-hp", "identical-creatures"])
@pytest.mark.parametrize("held_by_teammate", [(9, 10), (9,)], ids=["two-potions", "one-potion"])
def test_coop_potion_handoff_cannot_cancel_a_discard(vitals, held_by_teammate):
    actor, rows = _rollout_actor(_player_frame(vitals, decision=REWARDS, action=DISCARD_POTION, potions=(8,)))
    actor._record_transition(0, 0, _player_frame(vitals, decision=REWARDS, action=CLAIM_REWARD,
                                                action_content=12), 1)
    assert rows["reward"][0] == 0.0
    # The chosen reward (content ID 12) was not a potion. P1 already owned these potions.
    actor._record_transition(0, 1, _player_frame(vitals, active=1, decision=REWARDS, action=CLAIM_REWARD,
                                                action_content=11, potions=held_by_teammate), 1)
    # P1 then genuinely claims a potion. This cannot cover P0's earlier discard.
    actor._record_transition(0, 2, _player_frame(vitals, active=1, decision=MAP,
                                                potions=(*held_by_teammate, 11)), 1)
    np.testing.assert_array_equal(rows["reward"][:3], np.array([-actor.settings.potion_discard_penalty, 0, 0],
                                                              dtype=np.float32))
    assert actor.episodes[0].total_reward == -actor.settings.potion_discard_penalty


@pytest.mark.parametrize("decision,acquire", [(REWARDS, CLAIM_REWARD), (SHOP, BUY)])
@pytest.mark.parametrize("teammate_hp", [20, 70])
def test_coop_same_player_can_replace_a_discarded_potion(decision, acquire, teammate_hp):
    vitals = ((70, 80), (teammate_hp, 80))
    actor, rows = _rollout_actor(_player_frame(vitals, decision=decision, action=DISCARD_POTION, potions=(8,)))
    actor._record_transition(0, 0, _player_frame(vitals, decision=decision, action=acquire, action_content=9), 1)
    actor._record_transition(0, 1, _player_frame(vitals, decision=MAP, potions=(9,)), 1)
    np.testing.assert_array_equal(rows["reward"][:2], [0.0, 0.0])
    assert actor.episodes[0].pending_discards == []


def test_coop_same_player_can_replace_a_potion_when_hp_changes_on_pickup():
    player_ids = (2, 5)
    actor, rows = _rollout_actor(_player_frame(player_ids=player_ids, decision=REWARDS, action=DISCARD_POTION,
                                               potions=(8,)))
    actor._record_transition(0, 0, _player_frame(player_ids=player_ids, decision=REWARDS, action=CLAIM_REWARD,
                                                action_content=9), 1)
    healed = _player_frame(((75, 80), (20, 80)), player_ids=player_ids, decision=MAP, potions=(9,))
    actor._record_transition(0, 1, healed, 1)
    assert rows["reward"][0] == 0.0
    assert rows["reward"][1] > 0.0
    assert actor.episodes[0].pending_discards == []


def _joint_potion_frame(*, potions, actor_slot=1, floor=7, **options):
    obs = _player_frame(potions=tuple(potion for inventory in potions for potion in inventory), **options)
    held = obs.tok_ints[:, 0] == POTION
    obs.tok_ints[held, 3] = [slot for slot, inventory in enumerate(potions) for _ in inventory]
    obs.cand_ints[:, 4] = actor_slot
    obs.header[7] = floor
    return obs


@pytest.mark.parametrize("decision,acquire", [(REWARDS, CLAIM_REWARD), (SHOP, BUY)])
@pytest.mark.parametrize("slot", [1, 2])
def test_joint_potion_pickup_covers_same_players_discard_even_when_screen_closes(decision, acquire, slot):
    p0, p1 = ((8,), (9,)) if slot == 1 else ((9,), (8,))
    actor, rows = _rollout_actor(_joint_potion_frame(decision=decision, action=DISCARD_POTION,
                                                     actor_slot=slot, potions=(p0, p1)))
    empty = ((), p1) if slot == 1 else (p0, ())
    actor._record_transition(0, 0, _joint_potion_frame(decision=decision, action=acquire, action_content=9,
                                                     actor_slot=slot, potions=empty), 1)
    assert actor.episodes[0].held == 1
    assert actor.episodes[0].pending_discards == [(actor.collection, 0, slot)]
    actor._record_transition(0, 1, _joint_potion_frame(decision=MAP, vitals=((65, 80), (25, 80)),
                                                     potions=((9,), (9,))), 1)
    assert rows["reward"][0] == 0.0
    assert actor.episodes[0].held == 2
    assert actor.episodes[0].pending_discards == []


@pytest.mark.parametrize("case", ["actor_switch", "wrong_owner", "wrong_content", "wrong_action", "two_gained",
                                   "floor_change", "exit_rewards"])
def test_joint_potion_discard_is_charged_without_one_confirmed_same_player_pickup(case):
    actor, rows = _rollout_actor(_joint_potion_frame(decision=REWARDS, action=DISCARD_POTION, potions=((8,), (9,))))
    acquire = _joint_potion_frame(decision=REWARDS, action=1 if case == "wrong_action" else CLAIM_REWARD,
                                  action_content=10, actor_slot=2 if case == "actor_switch" else 1,
                                  potions=((), (9,)))
    actor._record_transition(0, 0, acquire, 1)
    assert rows["reward"][0] == 0.0
    inventory = {"actor_switch": ((), (9, 10)), "wrong_owner": ((), (9, 10)), "wrong_content": ((11,), (9,)),
                 "two_gained": ((10, 11), (9,)), "exit_rewards": ((), (9,))}.get(case, ((10,), (9,)))
    # A switch must settle while still on the same screen. Another exit uses a non-map decision.
    decision = REWARDS if case in ("actor_switch", "floor_change") else 6 if case == "exit_rewards" else MAP
    after = _joint_potion_frame(decision=decision, floor=8 if case == "floor_change" else 7, potions=inventory)
    actor._record_transition(0, 1, after, 1)
    assert rows["reward"][0] == np.float32(-actor.settings.potion_discard_penalty)
    assert not actor.episodes[0].pending_discards


@pytest.mark.parametrize("hp,maximum,done,victory", [(61, 86, False, False), (0, 0, True, True),
                                                     (0, 80, True, False)])
def test_single_player_run_reward_and_observation_match_legacy_bits(hp, maximum, done, victory):
    settings = _rollout_settings()
    before = _player_frame(((53, 80),))
    after = _player_frame(((hp, maximum),), done=done, victory=victory, extra={"coop": BOTH})
    # The one player token deliberately disagrees with the header.
    before.tok_feats[0, :2] = [65, 100]
    after.tok_feats[0, :2] = [15, 30]
    after.header[7] = 8
    state = EpisodeState(floor=7, act=2, max_hp=80, room=3, combat_act=2)
    expected = settings.floor_reward
    if not done:
        expected += settings.act3_boss_reward
    expected += (hp_potential(settings, after.hp, after.max_hp, state.max_hp)
                 - hp_potential(settings, before.hp, before.max_hp, state.max_hp))
    if done:
        expected += settings.victory_reward + settings.act3_boss2_reward if victory else settings.lose_reward
    assert pack("d", run_reward(settings, state, before, after, done, victory, True)) == pack("d", expected)
    for observed, legacy in [(FutureObservation.from_frame(before), (53, 80)),
                             (FutureObservation.from_frame(after), (hp, maximum))]:
        assert (observed.hp, observed.max_hp) == legacy
        assert type(observed.hp) is type(observed.max_hp) is int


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


JOINT_DIMS = DIMS | {"max_tokens": 32, "vocab_size": 32}
OFFER_ZONE = 9
POOL_ENTITIES = ((CARD, DRAW), (CARD, DISCARD), (CARD, EXHAUST), (CARD, DECK), (RELIC, ALLY))


def _inventory_frame(players, combat):
    tokens = [(GLOBAL, 0, 0, -1, 0), (CREATURE, 3, 2, -1, 0)]
    creatures = range(len(tokens), len(tokens) + players)
    tokens.extend((CREATURE, 2, ALLY, -1, 0) for _ in creatures)
    summon = len(tokens)
    tokens.append((CREATURE, 4, ALLY, -1, 0))
    inventory = (*POOL_ENTITIES, (CARD, HAND), (POTION, ALLY), (ORB, ALLY), (COMBAT_STAT, ALLY),
                 (POWER, ALLY), (CARD, OFFER_ZONE))
    offers = []
    for creature in creatures:
        for ident, (kind, zone) in enumerate(inventory, start=5):
            if zone == OFFER_ZONE:
                offers.append(len(tokens))
            tokens.append((kind, ident, zone, creature if players == 2 else -1, 0))
    tokens.append((POWER, 16, 2, 1, 0))
    feats = np.zeros((len(tokens), 20), dtype=np.float32)
    feats[1, 6:16] = np.arange(1, 11)  # Enemy intent fields must keep using the original projection.
    feats[summon, 15] = 1  # A non-player ally with a marker must not turn a 1P row into 2P.
    feats[creatures, :6] = [30, 60, 6, 1, 0, 1]
    if players == 2:
        feats[creatures[1], 6:16] = [3, 4, 1, 150, 12, 2, 1, 0, 0, 1]
    candidates = [(1 if combat else 7, -1 if combat else offer, -1, 0 if combat else tokens[offer][1],
                   slot if players == 2 else 0) for slot, offer in enumerate(offers, start=1)]
    header = np.zeros(34, dtype=np.int32)
    header[:14] = [23, 1 if combat else 3, len(tokens), len(candidates), 0, 0, 1, 7, 30, 60, 100, combat, 0, 0]
    return STS2Frame(header, np.array(tokens, dtype=np.int32), feats, np.zeros((len(tokens), 2), dtype=np.float32),
                     np.array(candidates, dtype=np.int32), np.zeros((len(candidates), 12), dtype=np.float32))


def _pack_inputs(config, *frames):
    arrays = {name: np.zeros((len(frames), *shape), dtype=dtype) for name, (dtype, shape) in
              observation_fields(config.max_tokens, config.max_actions).items()}
    for row, obs in enumerate(frames):
        pack_observation(obs, arrays, row, config)
    return tuple(torch.from_numpy(arrays[key]) for key in OBS_FIELDS)


def _assert_same_bits(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.equal(actual.flatten().contiguous().view(torch.uint8), expected.flatten().contiguous().view(torch.uint8))


@pytest.mark.parametrize("reference", [False, True])
def test_coop_adapter_is_exact_at_warm_start_and_learns(tmp_path, reference):
    torch.manual_seed(122)
    config = (STS2ModelConfig.reproduction if reference else STS2ModelConfig)(**JOINT_DIMS, value_bins=5,
                                                                             future_head=True)
    source = STS2EntityTransformer(config)
    checkpoint = tmp_path / "single_player.pt"
    torch.save({"ema": {"shadow": source.state_dict()}}, checkpoint)
    coop = STS2EntityTransformer(replace(config, obs_coop=True))
    expected_missing = {"coop_ally_proj.weight", "coop_summary_proj.weight", "coop_owner_emb.weight",
                        "coop_act_owner_emb.weight"}
    if reference:
        expected_missing.update(("coop_p1_pool_emb", "coop_p1_pool_n"))
    summary = load_pretrained_weights(coop, checkpoint)
    assert set(summary["missing"]) == expected_missing and not summary["extra"]
    for name, weight in source.state_dict().items():
        _assert_same_bits(coop.state_dict()[name], weight)
    for name in expected_missing:
        assert torch.count_nonzero(coop.state_dict()[name]) == 0

    single = (_inventory_frame(1, True), _inventory_frame(1, False))
    joint = (_inventory_frame(2, True), _inventory_frame(2, False))
    single_inputs = _pack_inputs(config, *single)
    with torch.no_grad():
        for actual, expected in zip(coop(*single_inputs), source(*single_inputs), strict=True):
            if expected is not None:
                _assert_same_bits(actual, expected)

    inputs = _pack_inputs(config, *single, *joint)
    output = coop(*inputs)
    with torch.no_grad():
        baseline = source(*inputs)
        for actual, expected in zip(output, baseline, strict=True):
            if expected is not None:
                _assert_same_bits(actual[:2], expected[:2])
        if reference:
            encoded = _reference_encode(coop, inputs)
            assert not encoded.mask[:2, encoded.context.size(1) - 5:encoded.context.size(1)].any()
            assert encoded.mask[2:, encoded.context.size(1) - 5:encoded.context.size(1)].all()
            compiled = torch.compile(coop, backend="eager", fullgraph=True, dynamic=False)
            joint_inputs = _pack_inputs(config, *joint)
            joint_eager = coop(*joint_inputs)
            for actual, expected in zip(compiled(*joint_inputs), joint_eager, strict=True):
                _assert_same_bits(actual, expected)
            for actual, expected in zip(compiled(*inputs), output, strict=True):
                torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    output.logits.square().sum().add(output.value.square().sum()).backward()
    for projection in (coop.coop_ally_proj, coop.coop_summary_proj):
        assert torch.count_nonzero(projection.weight.grad) > 0

    with torch.no_grad():
        for name, parameter in coop.named_parameters():
            if name in expected_missing:
                parameter.fill_(0.5)
        output = coop(*inputs)
        for actual, expected in zip(output, baseline, strict=True):
            if expected is not None:
                _assert_same_bits(actual[:2], expected[:2])


def test_old_coop_checkpoint_skips_four_column_weights(tmp_path):
    config = STS2ModelConfig.reproduction(**DIMS, obs_coop=True)
    model = STS2EntityTransformer(config)
    weights = {name: weight.clone() for name, weight in model.state_dict().items() if not name.startswith("coop_")}
    for name in ("coop_ally_proj.weight", "coop_summary_proj.weight"):
        weights[name] = torch.ones(config.d_model, 4)
    checkpoint = tmp_path / "old_coop.pt"
    torch.save({"model": weights}, checkpoint)
    summary = load_pretrained_weights(model, checkpoint)
    assert set(summary["missing"]) == {name for name in model.state_dict() if name.startswith("coop_")}
    assert summary["mapped"] == len(weights) - 2 and summary["extra"] == []
    for name in summary["missing"]:
        assert torch.count_nonzero(model.state_dict()[name]) == 0


def _reference_encode(model, inputs):
    header, ints, feats, valid, actions, _, legal = inputs
    return model._encode_reference(header, ints, feats, valid, actions, legal, None)


def test_joint_player_slots_follow_creature_rows_and_survive_deck_view():
    config = STS2ModelConfig.reproduction(**JOINT_DIMS, obs_coop=True)
    single, joint = _inventory_frame(1, False), _inventory_frame(2, False)
    view = _deck_view(joint)
    assert view.tok_ints[view.tok_ints[:, 0] == CARD, 3].tolist() == [1, 2]
    assert view.tok_ints[view.tok_ints[:, 0] == RELIC, 3].tolist() == [1, 2]
    assert view.tok_ints[view.tok_ints[:, 0] == POTION, 3].tolist() == [1, 2]
    assert (_deck_view(single).tok_ints[:, 3] == -1).all()
    _, ints, feats, valid, *_ = _pack_inputs(config, single, joint, view)
    # Even padding that names a valid player creature must remain unassigned.
    ints[1, -1, 3] = 3
    kind, _, zone, owner, _ = ints.unbind(-1)
    slots, is_2p = _token_player_slots(kind, zone, owner, feats, valid)
    assert is_2p.tolist() == [False, True, True]
    assert torch.count_nonzero(slots[0]) == 0
    assert slots[1, :5].tolist() == [0, 0, 1, 2, 0]
    assert slots[1, 5:16].tolist() == [1] * 11
    assert slots[1, 16:27].tolist() == [2] * 11
    assert torch.count_nonzero(slots[1, 27:]) == 0
    assert slots[2, :len(view.tok_ints)].tolist() == [0, 1, 2, 0, 1, 1, 1, 2, 2, 2]


def test_joint_extended_state_bypasses_warm_started_feature_projection():
    torch.manual_seed(42)
    config = STS2ModelConfig.reproduction(**JOINT_DIMS, obs_coop=True)
    model = STS2EntityTransformer(config)
    _, ints, feats, valid, *_ = _pack_inputs(config, _inventory_frame(1, True), _inventory_frame(2, True))
    kind, ids, zone, _, aux = ints.long().unbind(-1)
    allies, team = _teammate_features(kind, zone, feats, valid)
    expected = torch.tensor([0.5, 0.1, 1.0, 0.6, 0.8, 1.0, 0.5, 1.0])
    torch.testing.assert_close(allies[1, 3], expected)
    torch.testing.assert_close(team[1], expected)
    assert torch.count_nonzero(allies[0]) == torch.count_nonzero(team[0]) == 0
    assert torch.count_nonzero(allies[1, torch.arange(config.max_tokens) != 3]) == 0
    invalid = feats.clone()
    invalid[1, 3, [1, 2, 6, 9]] = torch.tensor([0.0, torch.inf, torch.nan, -torch.inf])
    invalid_allies, invalid_team = _teammate_features(kind, zone, invalid, valid)
    assert torch.isfinite(invalid_allies).all() and torch.isfinite(invalid_team).all()
    assert invalid_team[1, 0] == 1.0

    projected = []
    with torch.no_grad():
        hook = model.feat.register_forward_pre_hook(lambda _, args: projected.append(args[0].clone()))
        before = model._reference_tokens(kind, ids, zone, aux, feats)
        changed = feats.clone()
        changed[1, 3, 6:15] = torch.arange(9) + 40
        after = model._reference_tokens(kind, ids, zone, aux, changed)
        hook.remove()
    assert len(projected) == 2
    assert torch.count_nonzero(projected[0][1, 3, 6:16]) == 0
    assert torch.count_nonzero(projected[0][:, 1, 6:16]) == 20
    _assert_same_bits(projected[0], projected[1])
    _assert_same_bits(before, after)


def test_joint_pool_inputs_are_independent_and_ownership_affects_output():
    torch.manual_seed(91)
    config = STS2ModelConfig.reproduction(**JOINT_DIMS, obs_coop=True)
    model = STS2EntityTransformer(config)
    obs = _inventory_frame(2, True)
    p0_piles = np.arange(5, 10)
    p1_piles = np.arange(16, 21)
    inputs = _pack_inputs(config, obs)
    pool_inputs = []
    hook = model.entity_body[0].register_forward_pre_hook(lambda _, args: pool_inputs.append(args[0][:, -10:]))
    with torch.no_grad():
        encoded = _reference_encode(model, inputs)
        # Each pool contains one record and initially carries it directly into attention.
        torch.testing.assert_close(pool_inputs[-1][0, :5], encoded.records[0, p0_piles])
        torch.testing.assert_close(pool_inputs[-1][0, 5:], encoded.records[0, p1_piles])
        assert encoded.mask[0, encoded.context.size(1) - 10:encoded.context.size(1)].all()
        assert torch.equal(encoded.draw_mask.nonzero(), torch.tensor([[0, 5]]))
        for pile, row in enumerate(p1_piles):
            mutated = replace(obs, tok_ints=obs.tok_ints.copy())
            mutated.tok_ints[row, 1] = 20 + pile
            _reference_encode(model, _pack_inputs(config, mutated))
            affects = (pool_inputs[-1] != pool_inputs[0]).any(-1).nonzero()
            assert affects.tolist() == [[0, 5 + pile]]
            _assert_same_bits(pool_inputs[-1][:, :5], pool_inputs[0][:, :5])
        hook.remove()

        model.coop_owner_emb.weight[1:].normal_()
        model.coop_p1_pool_emb.normal_()
        moved = replace(obs, tok_ints=obs.tok_ints.copy())
        moved.tok_ints[p0_piles[1], 3] = 3  # Move a card from P0's discard pile into P1's discard pile.
        original = model(*inputs)
        updated = model(*_pack_inputs(config, moved))
        assert not torch.equal(original.logits[:, :2], updated.logits[:, :2])
        assert not torch.equal(original.value, updated.value)


@pytest.mark.parametrize("reference", [False, True])
def test_joint_combat_candidates_use_distinct_actor_weights_and_gradients(reference):
    torch.manual_seed(33)
    config = (STS2ModelConfig.reproduction if reference else STS2ModelConfig)(**JOINT_DIMS, obs_coop=True)
    model = STS2EntityTransformer(config)
    obs = _inventory_frame(2, True)
    obs.cand_ints = np.concatenate((obs.cand_ints, obs.cand_ints[:1].copy()))
    obs.cand_ints[2, 4] = 0
    obs.cand_feats = np.zeros((3, 12), dtype=np.float32)
    obs.header[3] = 3
    inputs = _pack_inputs(config, obs)
    actions = inputs[4]
    assert torch.equal(actions[0, 0, :4], actions[0, 1, :4])
    assert actions[0, :2, 4].tolist() == [1, 2]
    initial = model(*inputs).logits
    assert torch.equal(initial[0, :3], initial[0, 0].expand(3))
    with torch.no_grad():
        model.coop_act_owner_emb.weight.normal_()
    logits = model(*inputs).logits
    assert logits[0, :3].unique().numel() == 3
    for index, slot in enumerate((1, 2, 0)):
        gradient, = torch.autograd.grad(logits[0, index], model.coop_act_owner_emb.weight, retain_graph=index < 2)
        assert torch.count_nonzero(gradient[slot]) > 0
        assert torch.count_nonzero(gradient[torch.arange(3) != slot]) == 0


def test_joint_drafting_attention_reads_both_inventories_and_owned_offers():
    torch.manual_seed(64)
    config = STS2ModelConfig.reproduction(**JOINT_DIMS, obs_coop=True)
    model = STS2EntityTransformer(config)
    inputs = _pack_inputs(config, _inventory_frame(2, False), _inventory_frame(2, True))
    with torch.no_grad():
        model.coop_owner_emb.weight[1:].normal_()
        encoded = _reference_encode(model, inputs)
        watched = torch.tensor([[8, 9, 15], [19, 20, 26]])  # Deck, relic and offer for each player.
        assert encoded.core[0, watched].all()
        assert not encoded.core[1, watched[:, :2]].any()
        assert encoded.core[1, [10, 21]].all()  # Both hands stay in combat attention.
        assert inputs[4][0, :2, 1].tolist() == [15, 26]
        assert inputs[4][0, :2, 4].tolist() == [1, 2]
        assert encoded.valid_references[0, :4].tolist() == [True, False, True, False]
        for left, right in watched.T:
            torch.testing.assert_close(encoded.records[0, left] - encoded.records[0, right],
                                       model.coop_owner_emb.weight[1] - model.coop_owner_emb.weight[2])
        masks = []
        hook = model.macro_attention.register_forward_pre_hook(lambda _, args: masks.append(args[2]))
        output = model(*inputs)
        hook.remove()
        assert masks and masks[0][0, watched].all()
        assert torch.isfinite(output.logits[0, :2]).all() and output.logits[0, 0] != output.logits[0, 1]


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
