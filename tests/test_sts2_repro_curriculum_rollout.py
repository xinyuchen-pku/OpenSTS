"""Regression coverage for the opt-in reference combat curriculum."""
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from opensts.env.backends.sts2_csharp import STS2BinaryConfig, STS2PipelinedVecEnv, STS2Runtime
from opensts.env.backends.sts2_protocol import STS2Frame
from opensts.env.shm_ring import RolloutShmRing, _rollout_layout, rollout_fields
from opensts.models.sts2_entity_transformer import STS2ModelConfig
from opensts.trainers.sts2_curriculum import CombatCurriculum, CurriculumConfig, GameCatalog, SnapshotPools
from opensts.trainers.sts2_rollout import (MAP, MODE_COMBAT, MODE_RUN, ActorSettings, RolloutActor,
                                          FutureObservation, future_labels, fight_spans,
                                          rollout_future_labels, gaussian_advantage)


def gae_rows(count):
    rows = {key: np.zeros((count, *shape), dtype=dtype) for key, (dtype, shape) in rollout_fields(2, 2).items()}
    rows["mode"].fill(MODE_RUN)
    return rows


@pytest.mark.parametrize("terminal", [False, True])
def test_two_clock_gae_aggregates_fifty_combat_steps(terminal):
    rows = gae_rows(54)
    rows["combat"][1:51] = True
    rows["combat"][52:] = True
    rows["reward"][[0, 50, 51, 53]] = [2, 10, 4, 3]
    rows["value"][[0, 51]] = [1, 2]
    rows["next_value"][:-1] = rows["value"][1:]
    rows["next_value"][-1] = 8
    rows["done"][-1] = terminal
    rows["episode_end"][-1] = True  # Also bootstrap a time-limit truncation.
    gamma, combat_lam, macro_lam = 0.9, 0.8, 0.6
    gaussian_advantage(rows, 54, 1, gamma, combat_lam)
    standard = rows["advantage"].copy()
    gaussian_advantage(rows, 54, 1, gamma, combat_lam, two_clock_gae=True, macro_lam=macro_lam)
    tail = 4 + 3 + (0 if terminal else 8) - 2
    np.testing.assert_allclose(rows["advantage"][[0, 51]], [2 + 10 + 2 - 1 + macro_lam * tail, tail])
    np.testing.assert_array_equal(rows["advantage"][rows["combat"]], standard[rows["combat"]])
    assert rows["advantage"][0] > standard[0] + 10  # Stepwise GAE almost erases the reward at step 50.
    np.testing.assert_allclose(rows["returns"], rows["advantage"] + rows["value"])


def test_two_clock_gae_keeps_lanes_episodes_and_practice_separate():
    rows = gae_rows(10)
    rows["lane_id"][:] = [0, 1] * 5
    rows["mode"][1::2] = MODE_COMBAT
    rows["combat"][[2, 4, 5, 8, 9]] = True
    rows["episode_end"][[4, 7]] = True
    rows["done"][7] = True
    rows["next_value"][[4, 8]] = [3, 4]
    rows["reward"][:] = np.arange(10)
    gaussian_advantage(rows, 10, 2, 0.5, 0.5)
    practice = rows["advantage"][1::2].copy()
    gaussian_advantage(rows, 10, 2, 0.5, 0.5, two_clock_gae=True, combat_fight_boot=True,
                       combat_fight_boot_map=True)
    np.testing.assert_array_equal(rows["advantage"][1::2], practice)
    np.testing.assert_allclose(rows["advantage"][[0, 6]], [0 + 2 + 4 + 3, 6 + 8 + 4])


@pytest.mark.parametrize("map_kind", [1, MAP])
@pytest.mark.parametrize("at_map", [False, True])
def test_fight_cuts_after_advantage_at_map_or_next_fight(map_kind, at_map):
    rows = gae_rows(15)
    rows["combat"][[0, 1, 5, 6, 9, 10, 11, 12]] = True
    rows["header"][10:, 7] = 1   # Floor change while staying in combat.
    rows["header"][11:, 23] = 1   # Stage change while staying in combat.
    rows["decision_kind"][[4, 14]] = map_kind
    rows["episode_end"][13] = True  # No map or next fight after step 12 in this episode.
    rows["reward"][:] = np.arange(1, 16)
    rows["value"][:] = np.arange(15) * 2
    rows["next_value"][:-1] = rows["value"][1:]
    rows["next_value"][[13, 14]] = [55, 60]
    rows["done"][14] = rows["episode_end"][14] = True
    gamma, lam = 0.75, 0.8
    cuts = [4, 9, 10, 11] if at_map else [2, 7, 10, 11, 13]
    start, last, actual = fight_spans(rows, np.arange(15), at_map=at_map)
    np.testing.assert_array_equal(actual, cuts)
    np.testing.assert_array_equal(start, [0, 5, 9, 10] if at_map else [0, 5, 9, 10, 11])
    np.testing.assert_array_equal(last, [1, 6, 9, 10] if at_map else [1, 6, 9, 10, 12])
    delta = rows["reward"] + gamma * rows["next_value"] * ~rows["done"] - rows["value"]
    expected = np.empty(15)
    carry = 0
    for step in reversed(range(15)):
        expected[step] = delta[step] + (0 if rows["episode_end"][step] else gamma * lam * carry)
        carry = 0 if step in cuts else expected[step]
    gaussian_advantage(rows, 15, 1, gamma, lam, combat_fight_boot=True, combat_fight_boot_map=at_map)
    np.testing.assert_allclose(rows["advantage"], expected)
    np.testing.assert_allclose(rows["advantage"][np.array(cuts) - 1], delta[np.array(cuts) - 1])
    assert rows["advantage"][cuts[0]] != 0  # The cut row itself still gets an advantage.


@pytest.fixture
def catalog(tmp_path):
    entities = []
    def add(category, name, **metadata):
        entities.append(dict(key=f'{category}.{name}', category=category, id=len(entities) + 1, **metadata))
    for rarity in ('Common', 'Uncommon', 'Rare'):
        add('CARD', f'CARD_{rarity}', rarity=rarity, pool='IRONCLAD_CARD_POOL')
        add('RELIC', f'RELIC_{rarity}', rarity=rarity, pool='SHARED_RELIC_POOL', signature=[])
        add('POTION', f'POTION_{rarity}', rarity=rarity, pools=['IRONCLAD_POTION_POOL'])
    add('RELIC', 'RELIC_EFFECT', rarity='Common', pool='SHARED_RELIC_POOL', signature=['hook:AfterObtained'])
    for act in range(3):
        for room in ('Monster', 'Elite', 'Boss'):
            add('ENCOUNTER', f'{room}_{act}', room=room, acts=[act])
    path = tmp_path / 'catalog.json'
    path.write_text(json.dumps(dict(game_version='fixture', vocab_size=4096, entities=entities)))
    return GameCatalog(path)


def populated_pools():
    pools = SnapshotPools()
    for act in range(3):
        for room in ('Monster', 'Elite', 'Boss'):
            combat = dict(act=act, room=room, encounter=f'{room}_{act}')
            pools.add(combat, f'snapshot-{act}-{room}', next_encounter='second' if room == 'Boss' and act == 2 else None)
            pools.add_failure(combat, f'failure-{act}-{room}')
    return pools


def test_catalog_and_snapshot_limits(catalog):
    assert catalog.card_pool('IRONCLAD_CARD_POOL', ('Common',)) == ['CARD_Common']
    assert catalog.relic_pool(('SHARED_RELIC_POOL',), ('Common',)) == ['RELIC_Common']
    assert catalog.relic_pool(('SHARED_RELIC_POOL',), ('Common',), False) == ['RELIC_Common', 'RELIC_EFFECT']
    assert catalog.potion_pool(('IRONCLAD_POTION_POOL',), ('Rare',)) == ['POTION_Rare']
    assert catalog.monster_encounters(0) == ['Monster_0']
    assert catalog.elite_encounters(1) == ['Elite_1']
    assert catalog.boss_encounters(2) == ['Boss_2']
    assert catalog.encounter_name(catalog.encounter_id('Boss_2')) == 'ENCOUNTER.Boss_2'
    assert catalog.vocab[catalog.encounter_id('Boss_2')] == 'ENCOUNTER.Boss_2'
    assert GameCatalog(None).entities == {}
    pools = SnapshotPools(1, 1)
    combat = dict(act=2, room='Boss', encounter='one')
    pools.add(combat, 'first', next_encounter='two')
    pools.add(dict(combat, encounter='two'), 'second', second=True, prev_encounter='one')
    assert len(pools.boss[2]) == len(pools.boss2) == 1
    assert pools.boss2[0]['prev'] == 'one' and pools.boss2[0]['second']
    pools.add_failure(combat, 'old', floor=49)
    pools.add_failure(combat, 'new', floor=50)
    assert pools.failure_count() == 1 and pools.sample_failure(np.random.default_rng(1))['floor'] == 50
    assert SnapshotPools().sample_failure(np.random.default_rng(1)) is None


@pytest.mark.parametrize('failure_frac,power', [(0.0, 0.0), (0.25, 1.5)])
def test_baseline_and_arm_b_sampling(catalog, failure_frac, power):
    cfg = CurriculumConfig(failure_restart_frac=failure_frac, boss_loss_power=power)
    cur = CombatCurriculum(catalog, cfg, seed=31)
    pools = populated_pools()
    assert [cur.is_run_lane(i, 16) for i in range(16)] == [True] * 8 + [False] * 8
    counts, elites, boss_acts, failures = Counter(), Counter(), Counter(), Counter()
    real_bosses = 0
    n = 14000
    for _ in range(n):
        spec = cur.sample(pools=pools)
        slot = spec.get('slot')
        counts[slot] += 1
        if slot == 'failure':
            failures[spec['room']] += 1
            assert 'next_encounter' not in spec  # Failure restarts retry one fight.
        elif slot == 'boss':
            boss_acts[spec['act']] += 1
            real_bosses += 'player_snapshot' in spec
        elif spec.get('room') == 'Elite':
            elites[slot] += 1
    assert counts['failure'] / n == pytest.approx(failure_frac, abs=.015)
    if failure_frac == 0:
        assert counts['failure'] == 0
    else:
        weight = np.array([1.0, 1.8, 3.0]) ** power
        for room, probability in zip(('Monster', 'Elite', 'Boss'), weight / weight.sum()):
            assert failures[room] / counts['failure'] == pytest.approx(probability, abs=.025)
    regular = n - counts['failure']
    for slot, share in [('boss', .2), ('act1', .08), ('act2', .47), ('act3', .10), ('mix', .15)]:
        assert counts[slot] / regular == pytest.approx(share, abs=.016)
    for slot, share in [('act1', .5), ('act2', .574), ('act3', .4), ('mix', .4)]:
        assert elites[slot] / counts[slot] == pytest.approx(share, abs=.05)
    for act, share in enumerate(cfg.boss_act_probs):
        assert boss_acts[act] / counts['boss'] == pytest.approx(share, abs=.035)
    assert real_bosses / counts['boss'] == pytest.approx(.75, abs=.035)


def test_progress_and_snapshot_only_fallback(catalog):
    cfg = CurriculumConfig(boss_fraction=0, act1_fraction=0, act2_fraction=0, act3_fraction=0, mix_fraction=0)
    cur = CombatCurriculum(catalog, cfg, seed=6)
    sample = cur.sample()
    assert sample['act'] == 0 and sample['hp_fraction'] == 1 and len(sample['deck']) == 11
    assert cur.update_progress([True] * 4) == pytest.approx(.02)
    assert cur.update_progress([True, False]) == pytest.approx(.02)
    assert cur.update_progress([False] * 4) == pytest.approx(0)
    empty = CombatCurriculum(GameCatalog(None), cfg, seed=1)
    assert empty.sample(pools=SnapshotPools()) is None
    assert 'player_snapshot' in empty.sample(pools=populated_pools())
    fallback = SnapshotPools()
    fallback.add(dict(act=1, room='Elite', encounter='act2'), 'from-act2')
    cur = CombatCurriculum(catalog, replace(cfg, act1_fraction=1), seed=1)
    assert cur.sample(pools=fallback)['slot'] == 'act2'
    assert cur.sample(pools=SnapshotPools())['slot'] == 'mix'


@pytest.mark.parametrize('progress', [0, .5, 1])
def test_adaptive_sampling_interpolates_acts_and_second_boss(catalog, progress):
    pools = populated_pools()
    pools.add(dict(act=2, room='Boss', encounter='second'), 'second-snapshot', second=True)
    cur = CombatCurriculum(catalog, CurriculumConfig(adaptive_curriculum=True), seed=14)
    counts = Counter()
    for _ in range(8000):
        sample = cur.sample(progress=progress, pools=pools)
        counts[sample['slot'], sample['act']] += 1
        if sample.get('second'):
            counts['second'] += 1
    bosses = [counts['boss', act] for act in range(3)]
    expected_boss = (1 - progress) * np.array([.30, .45, .25]) + progress * np.array([.05, .20, .75])
    np.testing.assert_allclose(np.array(bosses) / sum(bosses), expected_boss, atol=.035)
    assert counts['second'] / bosses[2] == pytest.approx(.35 * progress, abs=.045)
    expected_fights = (1 - progress) * np.array([.08, .47, .10]) + progress * np.array([.04, .21, .40])
    actual_fights = np.array([counts[f'act{act + 1}', act] for act in range(3)]) / 8000
    np.testing.assert_allclose(actual_fights, expected_fights, atol=.02)
    assert actual_fights.sum() == pytest.approx(.65, abs=.025)


@pytest.mark.parametrize('adaptive, progress, expected', [(False, 0, .6), (True, .5, .3), (True, 1, .6)])
def test_second_boss_share_uses_explicit_target(catalog, adaptive, progress, expected):
    pools = populated_pools()
    pools.add(dict(act=2, room='Boss', encounter='second'), 'second-snapshot', second=True)
    cfg = CurriculumConfig(boss_fraction=1, boss_act_probs=(0, 0, 2), second_boss_share=.6,
                           adaptive_curriculum=adaptive)
    cur = CombatCurriculum(catalog, cfg, seed=3)
    samples = [cur.sample(progress=progress, pools=pools) for _ in range(3000)]
    act3 = [spec for spec in samples if spec['act'] == 2]
    assert sum(bool(spec.get('second')) for spec in act3) / len(act3) == pytest.approx(expected, abs=.035)


def observation(*, act=0, floor=1, hp=80, maximum=100, in_combat=True, enemy=100,
                done=False, victory=False, won=0, stuck=False, room='Monster', action=1,
                pots=0, stage=0, extra=None):
    header = np.zeros(34, dtype=np.int32)
    header[:16] = [22, 1 if in_combat else 11, 2 + pots, 0 if done else 1, done, victory,
                   act, floor, hp, maximum, 0, in_combat, won, 0, 0, stuck]
    header[23] = stage
    ti = np.zeros((2 + pots, 5), dtype=np.int32)
    tf = np.zeros((2 + pots, 20), dtype=np.float32)
    ti[0, 0] = 1
    tf[0, 14] = {'Monster': 1, 'Elite': 2, 'Boss': 3}[room]
    ti[1, :3] = [2, 9, 2]
    tf[1, :6] = [enemy, 100, 0, int(enemy > 0), 0, 0]
    ti[2:, :3] = [6, 16, 1]
    candidates = np.zeros((0 if done else 1, 5), dtype=np.int32)
    candidates[:, 0] = action
    candidates[:, 1] = 2 if pots else -1
    return STS2Frame(header, ti, tf, np.zeros((len(ti), 2), np.float32), candidates,
                     np.zeros((len(candidates), 12), np.float32), extra=extra or {})


def settings(**kwargs):
    return replace(ActorSettings(1, 11, 12, 0, 4, 0, 6000, 5), shaped_rewards=True, **kwargs)


def actor_with(cfg, first, spec=None, capacity=20):
    model = STS2ModelConfig(max_tokens=8, max_actions=4)
    rows = {key: np.zeros((capacity, *shape), dtype=dtype) for key, (dtype, shape) in
            rollout_fields(model.max_tokens, model.max_actions).items()}
    env = SimpleNamespace(config=STS2BinaryConfig(), send=Mock())
    actor = RolloutActor(env, rows, model, cfg, Mock())
    actor._send_reset(0, {'mode': 'combat' if spec else 'run'}, spec)
    actor._receive_reset(0, first)
    return actor, rows


def test_adaptive_progress_uses_resolved_early_act_combat_results():
    actor, _ = actor_with(settings(adaptive_curriculum=True), observation(act=0))
    for row, (act, room, won, stuck) in enumerate([
        (0, 'Monster', True, False), (1, 'Elite', True, False), (1, 'Boss', False, False),
        (2, 'Boss', True, False), (1, 'Boss', False, True),
    ]):
        spec = {'act': act, 'room': room, 'encounter': 'fixture', 'slot': f'act{act + 1}'}
        actor._send_reset(0, {'mode': 'combat', 'spec': spec}, spec)
        actor._receive_reset(0, observation(act=act, room=room))
        actor._record_transition(0, row, observation(act=act, in_combat=False, done=True, victory=won,
                                                     won=int(won), stuck=stuck), 0)
    assert actor.progress_wins == [True, True, False]
    assert actor.curriculum.update_progress(actor.progress_wins) == 0
    for _ in range(60):
        actor.curriculum.update_progress([True] * 4)
    assert actor.curriculum.progress == 1
    assert actor.curriculum.update_progress([False] * 4) == pytest.approx(.98)
    for _ in range(60):
        actor.curriculum.update_progress([False] * 4)
    assert actor.curriculum.progress == 0


def test_full_run_reward_milestones_and_telemetry():
    first = observation(act=0, floor=15, room='Boss', extra={'combat': dict(act=0, room='Boss', encounter='b1')})
    actor, rows = actor_with(settings(), first)
    frames = [
        observation(act=1, floor=16, in_combat=False, won=1),
        observation(act=1, floor=32, room='Boss', won=1, extra={'combat': dict(act=1, room='Boss', encounter='b2')}),
        observation(act=2, floor=33, in_combat=False, won=2),
        observation(act=2, floor=49, room='Boss', won=2, extra={'combat': dict(act=2, room='Boss', encounter='b3')}),
        observation(act=2, floor=49, in_combat=False, won=3),
        observation(act=2, floor=50, room='Boss', won=3, extra={'combat': dict(act=2, room='Boss', encounter='b4')}),
        observation(act=2, floor=50, in_combat=False, hp=20, won=4, done=True, victory=True),
    ]
    for row, after in enumerate(frames):
        actor._record_transition(0, row, after, 1)
    expected = [.52, .32, .52, .32, 1.5, .02, 4.0]
    np.testing.assert_allclose(rows['reward'][:7], expected, atol=1e-6)
    assert rows['run_return'][6] == pytest.approx(sum(expected))
    assert rows['hp_delta'][6] == pytest.approx(-.6)
    assert rows['run_end'][6] and rows['win'][6]
    assert rows['mode'][:7].tolist() == [1] * 7
    assert rows['combat_end'][:7].tolist() == [True, False, True, False, True, False, True]
    assert rows['combat_win'][:7].tolist() == rows['combat_end'][:7].tolist()
    assert rows['combat_room'][:7].tolist() == [3, 0, 3, 0, 3, 0, 3]
    assert rows['combat_act'][[0, 2, 4, 6]].tolist() == [0, 1, 2, 2]


@pytest.mark.parametrize('room,win,expected', [('Monster', True, .75), ('Elite', False, -1.85),
                                                ('Boss', True, 1.3), ('Boss', False, -1.5)])
def test_standalone_rewards(room, win, expected):
    spec = dict(act=0, room=room, encounter=room, slot='boss' if room == 'Boss' else 'mix')
    actor, rows = actor_with(settings(run_fraction=0), observation(room=room, action=3, pots=1), spec)
    actor._record_transition(0, 0, observation(room=room, enemy=40, hp=60), 0)
    actor._record_transition(0, 1, observation(room=room, in_combat=False, done=True, victory=win,
                                               hp=60 if win else 0, won=int(win)), 0)
    assert rows['reward'][0] == 0
    assert rows['reward'][1] == pytest.approx(expected)
    assert rows['mode'][:2].tolist() == [0, 0]
    assert rows['practice_end'][1] and rows['practice_win'][1] == win and not rows['run_end'][1]
    assert rows['combat_end'][1] and rows['combat_win'][1] == win
    assert rows['run_return'][1] == pytest.approx(expected)


def test_run_loss_and_discard_settlement():
    actor, rows = actor_with(settings(), observation(in_combat=False, pots=1, action=4))
    next_frame = observation(in_combat=False, pots=0)
    next_frame.header[1] = 8  # shop: the scene has not ended yet
    actor._record_transition(0, 0, next_frame, 0)
    actor._record_transition(0, 1, observation(in_combat=False, pots=0), 0)
    actor._record_transition(0, 2, observation(in_combat=False, hp=0, done=True), 0)
    np.testing.assert_allclose(rows['reward'][:3], [-.1, 0, -1])
    assert rows['run_return'][2] == pytest.approx(-1.1)
    assert not rows['stuck'][2]
    actor, rows = actor_with(settings(), observation(in_combat=False, pots=1, action=4))
    actor._record_transition(0, 0, next_frame, 0)
    actor._record_transition(0, 1, observation(in_combat=False, pots=1), 0)
    np.testing.assert_allclose(rows['reward'][:2], [0, 0])
    # Once a chunk has been published, settle still-pending discards in the
    # next chunk without writing into the learner-owned previous slot.
    actor, rows = actor_with(settings(), observation(in_combat=False, pots=1, action=4))
    actor._record_transition(0, 0, next_frame, 0)
    actor.collection += 1
    actor._record_transition(0, 1, observation(in_combat=False, pots=0, done=True), 1)
    np.testing.assert_allclose(rows['reward'][:2], [0, -1.1])
    assert rows['run_return'][1] == pytest.approx(-1.1)


def test_chain_episode_and_phase_aware_boss_reward():
    spec = dict(act=2, room='Boss', slot='boss', encounter='first', next_encounter='second')
    actor, rows = actor_with(settings(run_fraction=0), observation(act=2, room='Boss'), spec)
    terminal, end = actor._record_transition(0, 0, observation(act=2, room='Boss', stage=1, won=1, hp=70), 0)
    assert not terminal and not end and rows['combat_win'][0]
    actor._record_transition(0, 1, observation(act=2, room='Boss', stage=1, won=1, enemy=50, hp=40), 0)
    actor._record_transition(0, 2, observation(act=2, room='Boss', stage=1, won=1, hp=0, done=True), 0)
    np.testing.assert_allclose(rows['reward'][:3], [0, 0, -.625])
    assert rows['practice_end'][2] and not rows['practice_win'][2]

    def phased(frame, later, summon=False):
        phase_ints = np.array([[15, 0, 2, 1, 0]], dtype=np.int32)
        phase_feats = np.zeros((1, 20), dtype=np.float32)
        phase_feats[0, [0, 3]] = [1, later]
        if summon:
            phase_ints = np.vstack((phase_ints, [2, 999, 2, 0, 0]))
            phase_feats = np.vstack((phase_feats, np.zeros(20)))
            phase_feats[1, [0, 1, 3]] = [50, 50, 1]
        return replace(frame, tok_ints=np.vstack((frame.tok_ints, phase_ints)),
                       tok_feats=np.vstack((frame.tok_feats, phase_feats)))

    spec.pop('next_encounter')
    actor, rows = actor_with(settings(run_fraction=0), phased(observation(room='Boss'), 100), spec)
    actor._record_transition(0, 0, phased(observation(room='Boss', enemy=40), 100, True), 0)
    actor._record_transition(0, 1, observation(room='Boss', hp=0, done=True), 0)
    assert rows['reward'][1] == pytest.approx(-1.65)


def test_potion_free_and_failure_boss_bonus_rules():
    spec = dict(act=0, room='Monster', slot='mix', encounter='monster')
    actor, rows = actor_with(settings(run_fraction=0), observation(action=3, pots=1), spec)
    actor.free_potions.add(16)
    actor._record_transition(0, 0, observation(hp=60, done=True, victory=True), 0)
    assert rows['reward'][0] == pytest.approx(.8)
    spec.update(room='Boss', slot='failure')
    actor, rows = actor_with(settings(run_fraction=0), observation(room='Boss'), spec)
    actor._record_transition(0, 0, observation(room='Boss', hp=80, done=True, victory=True), 0)
    assert rows['reward'][0] == 1.0


def test_loop_flags_max_steps_and_failure_snapshot_rules():
    cfg = settings(run_fraction=0, failure_restart_frac=.25, max_steps_combat=1)
    spec = dict(act=0, room='Monster', slot='mix')
    actor, rows = actor_with(cfg, observation(), spec)
    assert actor._run_reset_params(0)['loop_cut'] is True and actor._run_reset_params(0)['stall_turns'] == 6
    terminal, end = actor._record_transition(0, 0, observation(), 0)
    assert terminal and end and rows['stuck'][0] and not rows['combat_end'][0]
    assert rows['reward'][0] == -1
    combat = dict(act=0, room='Elite', encounter='fixture')
    for fraction, stale in [(0, False), (.25, True), (.25, False)]:
        actor, rows = actor_with(settings(failure_restart_frac=fraction), observation(in_combat=False, extra={'snapshot': 'snap'}))
        row = 0
        if stale:
            actor._record_transition(0, row, observation(in_combat=False), 0)
            row += 1
        actor._record_transition(0, row, observation(room='Elite', extra={'combat': combat}), 0)
        actor._record_transition(0, row + 1, observation(in_combat=False, done=True, hp=0), 0)
        assert actor.pools.failure_count() == int(fraction > 0 and not stale)
        assert len(actor.pools.elite[0]) == int(not stale)
    actor, rows = actor_with(settings(failure_restart_frac=.25), observation(in_combat=False, extra={'snapshot': 'snap'}))
    actor._record_transition(0, 0, observation(in_combat=False, hp=0, done=True, extra={'combat': combat}), 0)
    assert actor.pools.failure_count() == 1 and rows['combat_end'][0] and not rows['combat_win'][0]


@pytest.mark.parametrize('shared', [False, True], ids=['array-layout', 'shared-memory'])
def test_future_labels_and_shared_memory_alignment(shared):
    obs = [observation(hp=80, enemy=100), observation(hp=70, enemy=60), observation(hp=60, enemy=20)]
    final = observation(hp=55, in_combat=False)
    values, rewards = np.array([.1, .2, .3]), np.array([0., .1, 1.])
    valid, target = future_labels(obs, values, rewards, .4, final, 2)
    assert valid.tolist() == [True, True, True]
    np.testing.assert_allclose(target, [[.3, -.2, -.8, 0, 0], [1.3, -.15, -.6, 1, 0],
                                        [1.1, -.05, -.2, 1, 0]], atol=1e-6)
    lost = observation(hp=0, done=True, in_combat=False)
    valid, target_loss = future_labels(obs, values, rewards, 0, lost, 2)
    assert valid.all() and target_loss[-1, 4] == 1 and target_loss[-1, 2] == 0
    assert not future_labels(obs, values, rewards, 0, observation(stuck=True), 2)[0].any()
    layout, _ = _rollout_layout(2, 8, 8, 4)
    assert all(offset % 64 == 0 for _, _, offset in layout.values())
    with ExitStack() as stack:
        if shared:
            ring = stack.enter_context(RolloutShmRing(2, 8, 8, 4))
            attached = stack.enter_context(RolloutShmRing.attach(ring.spec))
            rows = attached.slot(1, 6)
        else:
            rows = {key: np.zeros((6, *shape), dtype=dtype) for key, (dtype, shape) in rollout_fields(8, 4).items()}
        # Interleave two lanes; the second ends mid-fight at the chunk boundary.
        rows['lane_id'][:] = [0, 1, 0, 1, 0, 1]
        rows['value'][:] = np.repeat(values, 2)
        rows['reward'][:] = np.repeat(rewards, 2)
        rows['next_value'][:] = [.2, .2, .3, .3, .4, .4]
        rows['combat_end'].fill(False)
        rows['combat_win'].fill(False)
        rows['episode_end'].fill(False)
        rows['done'].fill(False)
        rows['stuck'].fill(False)
        rows['combat_end'][4] = rows['combat_win'][4] = True
        transitions = []
        for i, before in enumerate(obs):
            next_frame = obs[i + 1] if i < 2 else final
            transitions.append((FutureObservation.from_frame(before), FutureObservation.from_frame(next_frame)))
            transitions.append((FutureObservation.from_frame(before), FutureObservation.from_frame(obs[min(i + 1, 2)])))
        rollout_future_labels(rows, transitions, 6, 2, 2)
        gaussian_advantage(rows, 6, 2, 1, .95)
        reader = ring.slot(1, 6) if shared else rows
        assert reader['fh_valid'].tolist() == [True, True, True, True, True, False]
        np.testing.assert_allclose(reader['fh_target'][[0, 2, 4]], target, atol=1e-6)
        assert np.all(reader['fh_target'][5] == 0)
        if shared:
            assert all(array.ctypes.data % 64 == 0 for array in ring.arrays.values())
        del rows, reader


def test_pipelined_snapshot_practice_and_lane_recovery(tmp_path):
    from fake_sts2_binary_host import PLAYER_SNAPSHOT
    manifest = tmp_path / 'runtime.json'
    manifest.write_text(json.dumps({'dotnet': sys.executable, 'dll': str(Path(__file__).with_name('fake_sts2_binary_host.py')), 'game_dir': '.'}))
    runtime = STS2Runtime.resolve(manifest)
    model = STS2ModelConfig(max_tokens=8, max_actions=4)
    rows = {key: np.zeros((18, *shape), dtype=dtype) for key, (dtype, shape) in
            rollout_fields(model.max_tokens, model.max_actions).items()}
    cfg = replace(settings(run_fraction=.5, failure_restart_frac=1.0), envs=2, async_collect=False)
    with STS2PipelinedVecEnv(runtime, num_envs=2) as env:
        actor = RolloutActor(env, rows, model, cfg, lambda *args, **kwargs: None)
        actor.pools.add_failure(dict(act=0, room='Boss', encounter='fixture'), PLAYER_SNAPSHOT)
        actor.collect(8, 1)
        assert np.any(rows['mode'][:8] == 0) and np.any(rows['mode'][:8] == 1)
        assert rows['restart'][:8].any()
        assert env.hosts[1].timing()['reset']['mode'] == 'combat'
        assert env.hosts[0].timing()['reset']['snapshots'] is True
    # A rejected spec must respawn only the practice lane and start a run.
    with STS2PipelinedVecEnv(runtime, num_envs=2) as env:
        actor = RolloutActor(env, rows, model, cfg, lambda *args, **kwargs: None)
        actor.pools.add_failure(dict(act=0, room='Invalid', encounter='fixture'), PLAYER_SNAPSHOT)
        sibling, old = env.hosts
        actor.collect(2, 2)
        assert env.hosts[0] is sibling
        assert env.hosts[1] is not old
        assert np.all(rows['version'][:2] == 2)
        assert rows['mode'][:2].tolist() == [1, 1]
