"""Combat curriculum using a locally supplied catalog and observed run snapshots.

Acts in combat specifications are zero-indexed. The host resolves the generic
encounter selectors weak, regular, elite and boss to the current game catalog.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path

import numpy as np


def validate_boss_act_probs(values):
    message = 'boss_act_probs must contain three finite, nonnegative weights with a positive sum'
    try:
        weights = tuple(values)
        if (len(weights) != 3 or any(not isfinite(w) or w < 0 for w in weights)
                or not 0 < sum(weights) < float('inf')):
            raise ValueError(message)
    except TypeError as exc:
        raise ValueError(message) from exc
    return tuple(float(w) for w in weights)


class GameCatalog:
    def __init__(self, catalog_path=None):
        doc = {}
        if catalog_path is not None:
            path = Path(catalog_path)
            if path.is_dir():
                path = path / 'catalog.json'
            doc = json.loads(path.read_text(encoding='utf-8'))
        self.version = doc.get('game_version')
        self.vocab_size = doc.get('vocab_size', 0)
        self.entities = {e['key']: e for e in doc.get('entities', [])}
        self.ids = {int(e['id']): e['key'] for e in self.entities.values() if 'id' in e}
        self.key_ids = {key: ident for ident, key in self.ids.items()}

    def of(self, category):
        return [e for e in self.entities.values() if e['category'] == category]

    @staticmethod
    def name(entity):
        return entity['key'].split('.', 1)[-1]

    def card_pool(self, pool, rarities):
        return sorted(self.name(e) for e in self.of('CARD')
                      if e.get('pool') == pool and e.get('rarity') in rarities)

    def relic_pool(self, pools, rarities, exclude_obtain_effects=True):
        return sorted(self.name(e) for e in self.of('RELIC')
                      if e.get('pool') in pools and e.get('rarity') in rarities
                      and not (exclude_obtain_effects and 'hook:AfterObtained' in (e.get('signature') or [])))

    def potion_pool(self, pools, rarities):
        return sorted(self.name(e) for e in self.of('POTION')
                      if set(e.get('pools') or []) & set(pools) and e.get('rarity') in rarities)

    def encounter_pool(self, act, room):
        result = []
        for entity in self.of('ENCOUNTER'):
            acts = entity.get('acts', entity.get('act'))
            if not isinstance(acts, (list, tuple)):
                acts = [acts]
            if entity.get('room', '').lower() == room.lower() and act in acts:
                result.append(self.name(entity))
        return sorted(result)

    @property
    def vocab(self):
        """Reconstruct the vocabulary index from the supplied entity IDs."""
        size = max(self.vocab_size, max(self.ids, default=-1) + 1)
        return [self.ids.get(i, '') for i in range(size)]

    def monster_encounters(self, act):
        return self.encounter_pool(act, 'Monster')

    def elite_encounters(self, act):
        return self.encounter_pool(act, 'Elite')

    def boss_encounters(self, act):
        return self.encounter_pool(act, 'Boss')

    def encounter_name(self, vocab_id):
        key = self.ids.get(int(vocab_id), '')
        return key if key.startswith('ENCOUNTER.') else None

    def encounter_id(self, name):
        if not name:
            return 0
        return self.key_ids.get(name, self.key_ids.get(f'ENCOUNTER.{name}', 0))


# Host identifiers for the starting deck; no catalog or game assets are bundled.
STARTING_DECK = {
    'DEFECT': ['STRIKE_DEFECT'] * 4 + ['DEFEND_DEFECT'] * 4 + ['ZAP', 'DUALCAST'],
    'REGENT': ['STRIKE_REGENT'] * 4 + ['DEFEND_REGENT'] * 4 + ['FALLING_STAR', 'VENERATE'],
    'SILENT': ['STRIKE_SILENT'] * 5 + ['DEFEND_SILENT'] * 5 + ['NEUTRALIZE', 'SURVIVOR'],
    'FOOL': ['STRIKE_FOOL'] * 5 + ['DEFEND_FOOL'] * 4 + ['FOOLISH_SHOT'],
    'IRONCLAD': ['STRIKE_IRONCLAD'] * 5 + ['DEFEND_IRONCLAD'] * 4 + ['BASH'],
    'NECROBINDER': ['STRIKE_NECROBINDER'] * 4 + ['DEFEND_NECROBINDER'] * 4 + ['BODYGUARD', 'UNLEASH'],
}


@dataclass
class CurriculumConfig:
    character: str = 'IRONCLAD'
    ascension: int = 10
    run_fraction: float = 0.5
    boss_fraction: float = 0.2
    boss_act_probs: tuple[float, float, float] = (0.3, 0.45, 0.25)
    boss_real_share: float = 0.75
    act1_fraction: float = 0.08
    act2_fraction: float = 0.47
    act3_fraction: float = 0.10
    mix_fraction: float = 0.15
    act1_elite_share: float = 0.5
    act2_elite_share: float = 0.574
    act3_elite_share: float = 0.4
    mix_elite_share: float = 0.4
    progress_init: float = 0.0
    progress_step: float = 0.02
    progress_up_winrate: float = 0.75
    progress_down_winrate: float = 0.45
    probe_share: float = 0.3
    second_boss_share: float = 0.0
    boss_chain_share: float = 1.0
    failure_restart_frac: float = 0.0
    boss_loss_power: float = 0.0
    adaptive_curriculum: bool = False

    @classmethod
    def for_character(cls, character, ascension=10):
        if character not in STARTING_DECK:
            raise ValueError(f"No starting deck is defined for {character}")
        return cls(character=character, ascension=ascension)


class SnapshotPools:
    """Bounded per-actor, per-act pools of actual combat and map snapshots."""

    def __init__(self, size=200, failure_pool_size=512):
        self.boss = [deque(maxlen=size) for _ in range(3)]
        self.probe = [deque(maxlen=size) for _ in range(3)]
        self.monster = [deque(maxlen=size) for _ in range(3)]
        self.elite = [deque(maxlen=size) for _ in range(3)]
        self.boss2 = deque(maxlen=size)
        self.failures = deque(maxlen=failure_pool_size)

    def add_failure(self, combat, snap, view=None, *, floor=0, second=False, next_encounter=None, prev_encounter=None):
        self.failures.append({'act': combat['act'], 'encounter': combat['encounter'], 'room': combat['room'],
                              'snap': snap, 'view': view, 'floor': floor, 'second': second,
                              'next': next_encounter, 'prev': prev_encounter})

    def failure_count(self):
        return len(self.failures)

    def sample_failure(self, rng, boss_loss_power=0.0):
        if not self.failures:
            return None
        if boss_loss_power > 0:
            room_weights = {'Boss': 3.0, 'Elite': 1.8}
            bases = np.array([room_weights.get(entry['room'], 1.0) for entry in self.failures])
            weights = (bases / bases.max()) ** boss_loss_power
            return self.failures[int(rng.choice(len(weights), p=weights / weights.sum()))]
        return self.failures[int(rng.integers(len(self.failures)))]

    def add(self, combat, snap, view=None, second=False, next_encounter=None, prev_encounter=None):
        e = {'act': combat['act'], 'encounter': combat['encounter'], 'room': combat['room'], 'snap': snap, 'view': view}
        if next_encounter:
            e['next'] = next_encounter
        if prev_encounter:
            e['prev'] = prev_encounter
        act = combat['act']
        if 0 <= act < 3:
            if combat['room'] == 'Boss':
                self.boss[act].append(e)
                if second and act == 2:
                    e['second'] = True
                    self.boss2.append(e)
            elif combat['room'] == 'Monster':
                self.monster[act].append(e)
            elif combat['room'] == 'Elite':
                self.elite[act].append(e)
        return e

    def add_probe(self, act, snap, view=None):
        if 0 <= act < 3:
            self.probe[act].append({'act': act, 'encounter': None, 'room': 'Boss', 'snap': snap, 'view': view})


class CombatCurriculum:
    """Baseline combat sampling and optional failure restarts.

    Fixed run lanes mirror the reference actor. The combat sampler's shares
    are fractions of combat episodes, including snapshot and synthetic slots.
    """

    def __init__(self, catalog, cfg=None, seed=0):
        self.cfg = cfg or CurriculumConfig()
        self.catalog = catalog or GameCatalog()
        self.rng = np.random.default_rng(seed)
        self.failure_rng = np.random.default_rng(seed)
        c = self.cfg
        character = c.character
        self.cards = {r: self.catalog.card_pool(f'{character}_CARD_POOL', (r,)) for r in ('Common', 'Uncommon', 'Rare')}
        self.relics = {r: self.catalog.relic_pool(('SHARED_RELIC_POOL', f'{character}_RELIC_POOL'), (r,))
                       for r in ('Common', 'Uncommon', 'Rare', 'Shop')}
        self.potions = self.catalog.potion_pool(('SHARED_POTION_POOL', f'{character}_POTION_POOL'), ('Common', 'Uncommon', 'Rare'))
        self.synthetic = character in STARTING_DECK and all(self.cards.values()) and bool(self.potions)
        self.counter = 0
        self.progress = c.progress_init
        self.loss = {}
        self.loss_power = c.boss_loss_power
        weights = np.asarray(validate_boss_act_probs(c.boss_act_probs))
        self.boss_act_probs = weights / weights.sum()

    def is_run_lane(self, lane, lanes):
        return lane < round(lanes * self.cfg.run_fraction)

    def update_progress(self, wins):
        if len(wins):
            winrate = np.mean(wins)
            if winrate > self.cfg.progress_up_winrate:
                self.progress = min(1.0, self.progress + self.cfg.progress_step)
            elif winrate < self.cfg.progress_down_winrate:
                self.progress = max(0.0, self.progress - self.cfg.progress_step)
        return self.progress

    def sample(self, progress=None, boss_fraction=None, pools=None, real_share=None,
               real_fractions=None, probe_share=None, elite_shares=None,
               solver=None, solver_share=0.0, mix_fraction=None, mix_elite_share=None,
               second_share=None, chain_share=None):
        c, r = self.cfg, self.rng
        if (c.failure_restart_frac > 0 and pools is not None and pools.failure_count()
                and self.failure_rng.random() < c.failure_restart_frac):
            return self.real_spec(pools.sample_failure(self.failure_rng, c.boss_loss_power), 'failure')
        progress = self.progress if progress is None else progress
        boss_fraction = c.boss_fraction if boss_fraction is None else boss_fraction
        real_share = c.boss_real_share if real_share is None else real_share
        real_fractions = (c.act1_fraction, c.act2_fraction, c.act3_fraction) if real_fractions is None else real_fractions
        elite_shares = (c.act1_elite_share, c.act2_elite_share, c.act3_elite_share) if elite_shares is None else elite_shares
        probe_share = c.probe_share if probe_share is None else probe_share
        mix_fraction = c.mix_fraction if mix_fraction is None else mix_fraction
        mix_elite_share = c.mix_elite_share if mix_elite_share is None else mix_elite_share
        chain_share = c.boss_chain_share if chain_share is None else chain_share
        boss_act_probs = self.boss_act_probs
        if c.adaptive_curriculum:
            progress = float(np.clip(progress, 0, 1))
            boss_act_probs = (1 - progress) * boss_act_probs + progress * np.array((0.05, 0.20, 0.75))
            real_fractions = tuple((1 - progress) * base + progress * target
                                   for base, target in zip(real_fractions, (0.04, 0.21, 0.40)))
            if second_share is None:
                second_share = progress * (c.second_boss_share or 0.35)
        elif second_share is None:
            second_share = c.second_boss_share
        if boss_fraction > 0 and r.random() < boss_fraction:
            act = int(r.choice(3, p=boss_act_probs))
            if act == 2 and second_share > 0 and pools is not None and pools.boss2 and r.random() < second_share:
                return self._real(pools.boss2, 'boss', weight_key=lambda e: ('b2', e['encounter']))
            share = real_share[act] if isinstance(real_share, (list, tuple)) else real_share
            if pools is not None and pools.boss[act] and (r.random() < share or not self.synthetic):
                if solver is not None and r.random() < solver_share:
                    self.counter += 1
                    spec = solver.sample(act, r, self.counter)
                    if spec is not None:
                        return spec
                if pools.probe[act] and r.random() < probe_share:
                    boss = pools.boss[act][int(r.integers(len(pools.boss[act])))]
                    return self._real(pools.probe[act], 'boss', encounter=boss['encounter'])
                if act == 2 and chain_share > 0:
                    firsts = [e for e in pools.boss[2] if e.get('next')]
                    if firsts and r.random() < chain_share:
                        return self._real(firsts, 'boss', weight_key=lambda e: ('chain', e['encounter'], e['next']), chain=True)
                return self._real(pools.boss[act], 'boss')
            return self._boss(act) if self.synthetic else self._snapshot_fallback(pools)
        if sum(real_fractions) + mix_fraction > 0:
            u, pick = r.random() * (1 - boss_fraction), None
            for act, fraction in enumerate(real_fractions):
                if u < fraction:
                    pick = act
                    break
                u -= fraction
            if pick is not None:
                for act in dict.fromkeys((pick, 1)):
                    spec = self._fight(pools, act, elite_shares[act])
                    if spec is not None:
                        return spec
                return self._mix(mix_elite_share) if self.synthetic else self._snapshot_fallback(pools)
            if u < mix_fraction:
                return self._mix(mix_elite_share) if self.synthetic else self._snapshot_fallback(pools)
        return self._progress_spec(progress) if self.synthetic else self._snapshot_fallback(pools)

    def _snapshot_fallback(self, pools):
        if pools is not None:
            entries = [e for groups in (pools.monster, pools.elite, pools.boss) for pool in groups for e in pool]
            if entries:
                e = entries[int(self.rng.integers(len(entries)))]
                return self.real_spec(e, 'boss' if e['room'] == 'Boss' else f"act{e['act'] + 1}")
        return None

    def record(self, key, win):
        self.loss[key] = self.loss.get(key, 0.5) * 0.98 + 0.02 * (0.0 if win else 1.0)

    def _real(self, pool, slot, encounter=None, weight_key=None, chain=False):
        if weight_key is None or self.loss_power <= 0 or len(pool) < 2:
            entry = pool[int(self.rng.integers(len(pool)))]
        else:
            weights = np.array([max(0.05, self.loss.get(weight_key(e), 0.5)) ** self.loss_power for e in pool])
            entry = pool[int(self.rng.choice(len(pool), p=weights / weights.sum()))]
        return self.real_spec(entry, slot, encounter, chain)

    def _seed(self, prefix):
        self.counter += 1
        return f'{prefix}{self.counter}_{int(self.rng.integers(1 << 30))}'

    def real_spec(self, e, slot, encounter=None, chain=False):
        spec = {'character': self.cfg.character, 'ascension': self.cfg.ascension, 'seed': self._seed('S'),
                'act': e['act'], 'encounter': encounter or e['encounter'], 'room': 'Boss' if encounter else e['room'],
                'player_snapshot': e['snap'], 'slot': slot}
        if encounter:
            spec['probe'] = True
        if e.get('second'):
            spec['second'] = True
            if e.get('prev'):
                spec['prev_encounter'] = e['prev']
        if chain:
            spec['next_encounter'] = e['next']
            if e.get('v') is not None:
                spec['_pv'] = e['v']
        if slot == 'boss' and e.get('view') is not None:
            spec['_view'] = e['view']
        return spec

    def _fight(self, pools, act, elite_share):
        if pools is None or not (pools.monster[act] or pools.elite[act]):
            return None
        elite = bool(pools.elite[act]) and (not pools.monster[act] or self.rng.random() < elite_share)
        return self._real(pools.elite[act] if elite else pools.monster[act], f'act{act + 1}')

    def _boss(self, act):
        return self._end_spec(act, 'boss', 'Boss', 'boss', 'C')

    def _mix(self, elite_share):
        act = int(self.rng.choice(3, p=(0.4, 0.4, 0.2)))
        elite = self.rng.random() < elite_share
        return self._end_spec(act, 'elite' if elite else 'regular', 'Elite' if elite else 'Monster', 'mix', 'M')

    def _end_spec(self, act, encounter, room, slot, prefix):
        deck, relics, potions = self._act_end_deck(act)
        return {'character': self.cfg.character, 'ascension': self.cfg.ascension, 'seed': self._seed(prefix),
                'act': act, 'encounter': encounter, 'deck': deck, 'relics': relics, 'potions': potions,
                'hp_fraction': float(self.rng.uniform(0.5, 1.0)), 'room': room, 'slot': slot}

    def _starting_deck(self):
        deck = [{'id': cid, 'upgrades': 0} for cid in STARTING_DECK[self.cfg.character]]
        if self.cfg.ascension >= 5:
            deck.append({'id': 'ASCENDERS_BANE', 'upgrades': 0})
        return deck

    def _build_deck(self, deck, removed, added, upgrade_prob):
        r = self.rng
        for _ in range(removed):
            basics = [i for i, d in enumerate(deck) if d['id'].startswith(('STRIKE_', 'DEFEND_'))]
            if len(basics) > 4:
                deck.pop(int(r.choice(basics)))
        for _ in range(added):
            rarity = str(r.choice(['Common', 'Uncommon', 'Rare'], p=[0.55, 0.35, 0.10]))
            deck.append({'id': str(r.choice(self.cards[rarity])), 'upgrades': 0})
        for d in deck:
            if r.random() < upgrade_prob:
                d['upgrades'] = 1

    def _inventory(self, n_relics, max_potions):
        r = self.rng
        relics = []
        for _ in range(n_relics):
            rarity = str(r.choice(['Common', 'Uncommon', 'Rare', 'Shop'], p=[0.45, 0.3, 0.15, 0.1]))
            if self.relics[rarity]:
                relics.append(str(r.choice(self.relics[rarity])))
        potions = [str(x) for x in r.choice(self.potions, size=int(r.integers(0, max_potions + 1)))]
        return sorted(set(relics)), potions

    def _act_end_deck(self, act):
        r = self.rng
        deck = self._starting_deck()
        # The reference samples card count after removing basic cards.
        for _ in range(int(r.integers(0, 2 + act))):
            basics = [i for i, d in enumerate(deck) if d['id'].startswith(('STRIKE_', 'DEFEND_'))]
            if len(basics) > 4:
                deck.pop(int(r.choice(basics)))
        self._build_deck(deck, 0, int(r.integers(5 + 6 * act, 10 + 7 * act)), 0.15 + 0.2 * act)
        relics, potions = self._inventory(int(r.integers(1 + 2 * act, 4 + 3 * act)), 2)
        return deck, relics, potions

    def _progress_spec(self, progress):
        r, p = self.rng, float(np.clip(progress, 0, 1))
        act = int(r.choice(3, p=self._act_probs(p)))
        encounter = str(r.choice(['weak', 'regular', 'elite', 'boss'], p=self._enc_probs(p, act)))
        added = int(r.integers(0, 1 + round(p * (4 + 6 * act))))
        deck = self._starting_deck()
        self._build_deck(deck, int(r.integers(0, 1 + round(p * (1 + 2 * act)))), added, p * (0.15 + 0.2 * act))
        relics, potions = self._inventory(int(r.integers(0, 1 + round(p * (1 + 3 * act)))), round(p * 3))
        hp = float(r.uniform(0.45, 1.0)) if p > 0 else 1.0
        return {'character': self.cfg.character, 'ascension': self.cfg.ascension, 'seed': self._seed('C'),
                'act': act, 'encounter': encounter, 'deck': deck, 'relics': relics, 'potions': potions, 'hp_fraction': hp}

    @staticmethod
    def _act_probs(p):
        w = np.array([1.0, p, p * p]) + 1e-9
        return w / w.sum()

    @staticmethod
    def _enc_probs(p, act):
        w = np.array([1.0, 0.5 + p, 0.4 * p, 0.25 * p]) if act == 0 else np.array([0.3, 1.0, 0.5, 0.3])
        return w / w.sum()
