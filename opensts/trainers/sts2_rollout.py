"""Vectorized STS2 collection shared by local actors and the TCP collector."""

from collections import deque
from dataclasses import dataclass, field, fields, replace
import json
from math import isfinite
import signal
from time import monotonic

import numpy as np
import torch

from ..env.backends.sts2_csharp import STS2LaneError, STS2PipelinedVecEnv
from ..env.backends.sts2_protocol import STS2HostError
from ..env.shm_ring import OBS_FIELDS, ROLLOUT_TOKEN, RolloutShmRing, pack_observation
from .sts2_curriculum import CombatCurriculum, CurriculumConfig, GameCatalog, SnapshotPools

COLLECT, STOP = 1, 2
INFER = 2**32 - 1
RECOVER = INFER - 1
MAX_CONSECUTIVE_LANE_FAILURES = 16
MODE_COMBAT, MODE_RUN = 0, 1
# Compact protocol enum values.
USE_POTION, DISCARD_POTION, MAP = 3, 4, 11
REWARDS, SHOP = 5, 8
CLAIM_REWARD, BUY = 10, 14
REFERENCE_MAP = 1
CREATURE, POTION, COMBAT_STAT, ALLY, ENEMY = 2, 6, 15, 1, 2
ROOM_IDS = {"Monster": 1, "Elite": 2, "Boss": 3}
ACTOR_GAE_OPTIONS = ("macro_lam", "two_clock_gae", "combat_fight_boot", "combat_fight_boot_map")
COOP_EPISODE_METRICS = ("both_alive_win_rate", "single_survivor_win_rate", "p0_alive_rate", "p1_alive_rate",
                        "p0_hp_frac", "p1_hp_frac", "team_hp_frac", "p0_deck", "p1_deck", "p0_gold", "p1_gold",
                        "p0_deaths_mean", "p1_deaths_mean", "revives_mean", "p0_turns_mean", "p1_turns_mean")
COOP_COMBAT_METRICS = ("combats_both_alive_rate", "combats_single_survivor_rate")
COOP_TOTALS_WIDTH = 2 + len(COOP_EPISODE_METRICS) + len(COOP_COMBAT_METRICS)


def add_coop_episode(totals, coop, win):
    """Accumulate episode sums and combat counts before averaging across actors or ranks."""
    p0_alive, p1_alive = coop["p0_alive"] == 1, coop["p1_alive"] == 1
    p0_hp, p1_hp = coop["p0_hp"], coop["p1_hp"]
    p0_max_hp, p1_max_hp = coop["p0_max_hp"], coop["p1_max_hp"]
    episode = (1, win and p0_alive and p1_alive, win and p0_alive != p1_alive, p0_alive, p1_alive,
               p0_hp / max(1, p0_max_hp), p1_hp / max(1, p1_max_hp), (p0_hp + p1_hp) / max(1, p0_max_hp + p1_max_hp),
               coop["p0_deck"], coop["p1_deck"], coop["p0_gold"], coop["p1_gold"], coop["p0_deaths"], coop["p1_deaths"],
               coop["revives"], coop["p0_turns"], coop["p1_turns"], coop["combats_both_alive"],
               coop["combats_single_survivor"], coop["combats_total"])
    if totals is None:
        return list(episode)
    for index, value in enumerate(episode):
        totals[index] += value
    return totals


def coop_metrics(totals):
    if totals is None or not totals[0]:
        return {}
    episodes, *sums, combats = totals
    episode_values = sums[:len(COOP_EPISODE_METRICS)]
    combat_values = sums[len(COOP_EPISODE_METRICS):]
    return {"coop_episodes": int(episodes),
            **{f"coop_{name}": value / episodes for name, value in zip(COOP_EPISODE_METRICS, episode_values, strict=True)},
            **{f"coop_{name}": value / max(1, combats) for name, value in zip(COOP_COMBAT_METRICS, combat_values, strict=True)}}


@dataclass(frozen=True, slots=True)
class ActorSettings:
    envs: int
    seed: int
    action_seed: int
    failure_fraction: float
    pool_size: int
    boss_loss_power: float
    max_episode_steps: int
    timeout: float
    async_collect: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    shaped_rewards: bool = False
    catalog_path: str | None = None
    run_fraction: float = 1.0
    boss_fraction: float = 0.2
    act1_fraction: float = 0.08
    act2_fraction: float = 0.47
    act3_fraction: float = 0.10
    mix_fraction: float = 0.15
    act1_elite_share: float = 0.5
    act2_elite_share: float = 0.574
    act3_elite_share: float = 0.4
    mix_elite_share: float = 0.4
    boss_act_probs: tuple[float, float, float] = (0.3, 0.45, 0.25)
    boss_real_share: float = 0.75
    act_start_pool: int = 200
    snapshot_pool: int = 256
    run_start_probs: tuple[float, float, float] = (1.0, 0.0, 0.0)
    probe_prob: float = 0.2
    probe_share: float = 0.3
    second_boss_share: float = 0.0
    boss_chain_share: float = 1.0
    failure_restart_frac: float = 0.0
    failure_pool_size: int = 512
    progress_init: float = 0.0
    progress_step: float = 0.02
    progress_up_winrate: float = 0.75
    progress_down_winrate: float = 0.45
    win_reward: float = 1.0
    lose_reward: float = -1.0
    hp_coef: float = 1.0
    hp_concavity: float = 0.5
    potion_coef: float = 0.05
    potion_discard_penalty: float = 0.1
    floor_reward: float = 0.02
    act1_boss_reward: float = 0.5
    act2_boss_reward: float = 0.5
    act3_boss_reward: float = 1.5
    act3_boss2_reward: float = 2.0
    victory_reward: float = 2.0
    boss_win_bonus: float = 0.5
    boss_dmg_coef: float = 0.5
    loop_cut: bool = True
    stall_turns: int = 6
    max_steps_combat: int = 600
    future_horizon: int = 8
    run_hp_shaping: float = 0.0
    potion_free: tuple[str, ...] = ("POTION_SHAPED_ROCK",)
    adaptive_curriculum: bool = False
    macro_lam: float = 0.95
    two_clock_gae: bool = False
    combat_fight_boot: bool = False
    combat_fight_boot_map: bool = False


def _room(spec):
    if not spec:
        return 0
    room = ROOM_IDS.get(spec.get("room"))
    if room is not None:
        return room
    encounter = str(spec.get("encounter", "")).lower()
    if spec.get("slot") == "boss" or encounter == "boss":
        return 3
    if encounter == "elite":
        return 2
    return 1 if encounter in ("weak", "regular") else 0


def _enemy_hp(frame):
    """Starting enemies, including the HP of later phases of multi-phase enemies."""
    ti, tf = frame.tok_ints, frame.tok_feats
    later = {int(ti[j, 3]): float(tf[j, 3]) for j in
             np.flatnonzero((ti[:, 0] == COMBAT_STAT) & (ti[:, 2] == ENEMY) & (tf[:, 0] == 1))}
    out = {}
    for j in np.flatnonzero((ti[:, 0] == CREATURE) & (ti[:, 2] == ENEMY)):
        f = tf[j]
        rest = later.get(int(j), 0.0)
        out.setdefault(int(ti[j, 1]), []).append((float(f[1]) + rest, (float(f[0]) if f[3] else 0.0) + rest))
    return out


def _boss_damage(start, end):
    total = sum(m for entries in start.values() for m, _ in entries)
    left = sum(hp for key, entries in start.items() for _, hp in end.get(key, [])[:len(entries)])
    return float(np.clip(1 - left / total, 0, 1)) if total > 0 else 0.0


def _enemy_left(frame):
    ti, tf = getattr(frame, "tok_ints", None), getattr(frame, "tok_feats", None)
    if ti is None or tf is None or not len(ti):
        return 0.0
    mask = (ti[:, 0] == CREATURE) & (tf[:, 5] == 0) & (tf[:, 3] > 0)
    hp, maximum = float(tf[mask, 0].sum()), float(tf[mask, 1].sum())
    return hp / maximum if maximum > 0 else 0.0


def _held_potion_mask(frame):
    ti = frame.tok_ints
    return (ti[:, 0] == POTION) & (ti[:, 2] == ALLY)


def _potions_held(frame):
    return int(_held_potion_mask(frame).sum())


def _picked_potion(before, after, action, actor_slot=0):
    if (before.decision_kind, action[0]) not in ((REWARDS, CLAIM_REWARD), (SHOP, BUY)):
        return False
    ref, content = action[1], action[3]
    ids = {content}
    if 0 <= ref < len(before.tok_ints):
        ids.add(before.tok_ints[ref, 1])

    def held_ids(frame):
        held = _held_potion_mask(frame)
        if actor_slot:
            players = _player_creature_rows(frame)
            owners = players[(frame.tok_feats[players, 15] > 0.5) == (actor_slot == 2)]
            held &= np.isin(frame.tok_ints[:, 3], owners)
        return frame.tok_ints[held, 1]

    before_ids = held_ids(before)
    after_ids = held_ids(after)
    return any((after_ids == ident).sum() > (before_ids == ident).sum() for ident in ids if ident > 0)


def _player_creature_rows(frame):
    ti, tf = getattr(frame, "tok_ints", None), getattr(frame, "tok_feats", None)
    if ti is None or tf is None or not len(ti):
        return ()
    return np.flatnonzero((ti[:, 0] == CREATURE) & (ti[:, 2] == ALLY) & (tf[:, 5] > 0.5))


def _team_player_vitals(frame) -> list[tuple[float, float]] | None:
    players = _player_creature_rows(frame)
    if len(players) == 1:
        return None
    if getattr(frame, "done", False) and getattr(frame, "victory", False):
        # VictoryRoom clears creature HP (and may omit creature tokens). The trailer preserves the final vitals.
        coop = (getattr(frame, "extra", None) or {}).get("coop")
        if isinstance(coop, dict) and (len(players) >= 2 or coop.get("players", 0) >= 2):
            vitals = [(coop.get(f"p{i}_hp"), coop.get(f"p{i}_max_hp")) for i in range(2)]
            if all(isinstance(hp, (int, float)) and isinstance(mhp, (int, float)) and mhp > 0
                   for hp, mhp in vitals):
                return [(max(0.0, float(hp)), float(mhp)) for hp, mhp in vitals]
    if len(players) < 2:
        return None
    return [(max(0.0, float(frame.tok_feats[i, 0])), max(1.0, float(frame.tok_feats[i, 1]))) for i in players]


def _player_signatures(frame, players):
    """Put the active creature first regardless of its token position."""
    return tuple(signature for _, signature in sorted(
        (frame.tok_feats[i, 15] > 0.5,
         (int(frame.tok_ints[i, 1]), float(frame.tok_feats[i, 0]), float(frame.tok_feats[i, 1])))
        for i in players))


def _potion_discard_window_ended(before, after, action, gained):
    players = _player_creature_rows(before)
    if len(players) < 2:
        return False
    next_players = _player_creature_rows(after)
    if before.floor != after.floor or before.act != after.act or len(next_players) != len(players):
        return True
    if len(action) > 4 and action[4] > 0:
        return after.decision_kind not in (REWARDS, SHOP)
    previous = _player_signatures(before, players)
    current = _player_signatures(after, next_players)
    # Distinct creature IDs identify the current player even if their HP changes.
    if sum(ident == previous[0][0] for ident, _, _ in previous) == 1:
        return current[0][0] != previous[0][0]
    if current != previous:
        return True
    if previous.count(previous[0]) == 1:
        return False
    # If both creatures look identical, only a confirmed pickup can explain an
    # increase in held potions without assuming which player owns them.
    if gained == 1 and _picked_potion(before, after, action):
        return False
    return gained > 0 or before.decision_kind != after.decision_kind


def _deck_view(frame):
    """Keep only the player and inventory records needed by snapshot consumers."""
    kind, zone = frame.tok_ints[:, 0], frame.tok_ints[:, 2]
    keep = ((kind == 1) | ((kind == CREATURE) & (zone == ALLY)) | ((kind == 4) & (zone == 7))
            | (((kind == 5) | (kind == POTION)) & (zone == ALLY)))
    ints, feats = frame.tok_ints[keep].copy(), frame.tok_feats[keep].copy()
    owners = ints[:, 3].copy()
    ints[:, 3] = -1
    players = _player_creature_rows(frame)
    if len(players) >= 2:
        remapped = keep.cumsum() - 1
        player_owned = np.isin(owners, players)
        ints[player_owned, 3] = remapped[owners[player_owned]]
    feats[ints[:, 0] == 1, 14:] = 0
    header = frame.header.copy()
    header[1:4] = 13, len(ints), 0
    return replace(frame, header=header, tok_ints=ints, tok_feats=feats, tok_priv=frame.tok_priv[keep].copy(),
                   cand_ints=frame.cand_ints[:0].copy(), cand_feats=frame.cand_feats[:0].copy(), labels=None, extra={})


def hp_potential(settings, hp, maximum, initial_max):
    fraction = min(1.0, max(0.0, hp / max(1.0, maximum)))
    return settings.run_hp_shaping * maximum / initial_max * (
        fraction + settings.hp_concavity * fraction * (1.0 - fraction))


def _frame_hp_potential(settings, frame, initial_max):
    vitals = _team_player_vitals(frame)
    if vitals is None:
        return hp_potential(settings, frame.hp, frame.max_hp, initial_max)
    return sum(hp_potential(settings, hp, maximum, initial_max) for hp, maximum in vitals) / len(vitals)


@dataclass
class EpisodeState:
    spec: dict = field(default_factory=dict)
    hp_start: int = 0
    max_hp: int = 1
    floor: int = 0
    act: int = 0
    total_reward: float = 0.0
    potions: int = 0
    held: int = 0
    pending_discards: list = field(default_factory=list)
    snapshot_step: int = -10
    snapshot_view: object = None
    combat_entry: dict | None = None
    room: int = 0
    combat_act: int = 0
    combat_encounter: int = 0
    encounter: str | None = None
    bosses: list = field(default_factory=list)
    enemy_start: dict = field(default_factory=dict)
    stage: int = 0
    team_hp_start: float | None = None


def combat_reward(settings, state, before, after, win):
    spec = state.spec
    damage = _boss_damage(state.enemy_start, _enemy_hp(before)) if state.room == 3 and not win else 0.0
    if spec.get("next_encounter"):
        if win:
            return settings.win_reward + settings.boss_win_bonus
        stage = max(state.stage, int(after.header[23]))
        if stage > state.stage:
            damage = 0.0
        return settings.lose_reward + settings.boss_dmg_coef * (int(stage > 0) + damage) / 2
    boss = state.room == 3
    return ((settings.win_reward if win else settings.lose_reward)
            + settings.hp_coef * (after.hp - state.hp_start) / state.max_hp
            - (0.0 if boss else settings.potion_coef * state.potions)
            + (settings.boss_win_bonus if win and spec.get("slot") == "boss" else 0.0)
            + (settings.boss_dmg_coef * damage if boss and not win else 0.0))


def run_reward(settings, state, before, after, terminal, win, combat_win):
    reward = settings.floor_reward * max(0, after.floor - state.floor)
    milestones = {1: settings.act1_boss_reward, 2: settings.act2_boss_reward}
    reward += sum(milestones.get(act, 0.0) for act in range(state.act + 1, after.act + 1))
    if state.room == 3 and state.combat_act == 2 and combat_win and not terminal:
        if not any(act == 2 for act, _ in state.bosses):
            reward += settings.act3_boss_reward
    if settings.run_hp_shaping:
        reward += _frame_hp_potential(settings, after, state.max_hp) - _frame_hp_potential(
            settings, before, state.max_hp)
    if terminal:
        reward += settings.victory_reward + settings.act3_boss2_reward if win else settings.lose_reward
    return reward


def infer(model, inputs, generator=None, *, greedy=False):
    output = model(*inputs)
    log_probs = output.logits.log_softmax(-1)
    if greedy:
        actions = output.logits.argmax(-1)
    else:
        # Exponential races are equivalent to a categorical sample and work in batches.
        noise = torch.empty_like(log_probs).exponential_(generator=generator)
        actions = (log_probs - noise.log()).argmax(-1)
    return actions, log_probs.gather(1, actions[:, None]).squeeze(1), output.value


class CPUInference:
    def __init__(self, model, rows, seed):
        self.model = model.eval()
        self.inputs = tuple(torch.from_numpy(rows[field]) for field in OBS_FIELDS)
        self.outputs = tuple(torch.from_numpy(rows[field]) for field in ("action", "logp", "value"))
        self.generator = torch.Generator().manual_seed(seed)

    @torch.inference_mode()
    def __call__(self, start, count, *, bootstrap=False):
        inputs = tuple(value[start:start + count] for value in self.inputs)
        if bootstrap:
            self.outputs[2][start:start + count].copy_(self.model(*inputs).value)
            return
        for target, value in zip(self.outputs, infer(self.model, inputs, self.generator), strict=True):
            target[start:start + count].copy_(value)


def reset_request(seed):
    return "reset", {"seed": seed}


def status_of(frame, previous, limit):
    if frame.done:
        return True, True
    if frame.stuck or not frame.num_actions:
        return True, True
    return False, previous >= limit


def transition_reward(before, after, terminal):
    if "reward" in after.extra:
        try:
            reward = float(after.extra["reward"])
        except (ValueError, TypeError) as exc:
            raise STS2HostError("The STS2 host returned an invalid reward") from exc
        if not isfinite(reward):
            raise STS2HostError("The STS2 host returned a non-finite reward")
        return reward
    # The compact header has no reward column. Use a documented training reward
    # when the host supplies no explicit one.
    return (float(after.combats_won - before.combats_won)
            + (1.0 if after.victory else -1.0) * terminal)


def encounter_weight(entry, power):
    combat = entry[1]
    kind = str(combat.get("kind", combat.get("type", combat.get("encounter_type", "")))).lower()
    room = str(combat.get("room", "")).lower()
    if room == "boss" or combat.get("boss") is True or combat.get("is_boss") is True or "boss" in kind:
        return 3.0 ** power
    if room == "elite" or combat.get("elite") is True or combat.get("is_elite") is True or "elite" in kind:
        return 2.0 ** power
    return 1.0


class RolloutActor:
    def __init__(self, env, rows, model, settings, policy, on_recovery=None):
        self.env, self.rows, self.model, self.settings, self.policy = env, rows, model, settings, policy
        self.on_recovery = on_recovery
        self.coop_totals = None
        streams = np.random.SeedSequence(settings.seed).spawn(settings.envs + 1)
        self.rng = np.random.default_rng(streams[0])
        self.scenarios = [np.random.default_rng(stream) for stream in streams[1:]]
        self.pool = deque(maxlen=settings.pool_size)
        self.frames = [None] * settings.envs
        self.resetting = set()
        self.practice_reset = [None] * settings.envs
        self.lane_failures = [0] * settings.envs
        self.practice = [False] * settings.envs
        self.practice_capable = np.zeros(settings.envs, dtype=bool)
        eligible = settings.envs * settings.failure_fraction
        if eligible:
            count = int(eligible)
            self.practice_capable[:count] = True
            if count < settings.envs and eligible > count:
                self.practice_capable[count] = True
            self.practice_probability = np.clip(eligible - np.arange(settings.envs), 0.0, 1.0)
        else:
            self.practice_probability = np.zeros(settings.envs)
        self.last_snapshot = [None] * settings.envs
        self.combat = [None] * settings.envs
        self.lengths = [0] * settings.envs
        self.restarted = [False] * settings.envs
        self.tail = len(rows["action"]) - settings.envs
        self.repro = (settings.shaped_rewards or settings.run_fraction != 1.0
                      or settings.failure_restart_frac > 0 or settings.catalog_path is not None
                      or settings.adaptive_curriculum)
        self.episodes = [EpisodeState() for _ in range(settings.envs)]
        self.collection = 0
        self.progress_wins = []
        self.progress_version = None
        self.catalog = GameCatalog(settings.catalog_path)
        self.curriculum = None
        if self.repro:
            binary = getattr(env, "config", None) or env.hosts[0].config
            cfg = CurriculumConfig(character=binary.character, ascension=binary.ascension,
                                   **{f.name: getattr(settings, f.name) for f in fields(CurriculumConfig)
                                      if f.name not in ("character", "ascension")})
            self.curriculum = CombatCurriculum(self.catalog, cfg, settings.seed)
            self.curriculum.failure_rng = self.rng
        self.pools = SnapshotPools(settings.snapshot_pool, settings.failure_pool_size if settings.failure_restart_frac else 0)
        self.act_pools = {a: deque(maxlen=settings.act_start_pool) for a in (1, 2)}
        self.free_potions = {i for i, key in self.catalog.ids.items()
                             if key.startswith("POTION.") and key.split(".", 1)[1] in settings.potion_free}
        self._future = None
        self._future_current = [None] * settings.envs

    def seed(self, lane):
        return str(self.scenarios[lane].integers(0, 2**63, dtype=np.int64))

    def start_episodes(self, lanes):
        for lane in lanes:
            if self.repro:
                spec = None
                if not self.curriculum.is_run_lane(lane, self.settings.envs):
                    spec = self.curriculum.sample(pools=self.pools)
                if spec is None:
                    params = self._run_reset_params(lane)
                else:
                    params = {"mode": "combat", "spec": {k: v for k, v in spec.items() if not k.startswith("_")}}
                    params.update(self._cut_flags())
                self._send_reset(lane, params, spec)
                continue
            practice = bool(self.pool and self.practice_capable[lane]
                            and self.rng.random() < self.practice_probability[lane])
            entry = None
            if practice:
                weights = np.asarray([encounter_weight(entry, self.settings.boss_loss_power) for entry in self.pool])
                entry = self.pool[self.rng.choice(len(self.pool), p=weights / weights.sum())]
                snapshot, combat = entry
                binary = self.env.hosts[lane].config
                combat_spec = {k: v for k, v in combat.items()
                               if k not in ("deck", "relics", "potions") or isinstance(v, list)}
                spec = {"character": binary.character, "ascension": binary.ascension, **combat_spec,
                        "player_snapshot": snapshot}
                if "seed" not in spec:
                    spec["seed"] = self.seed(lane)
                params = {"mode": "combat", "spec": spec}
            else:
                params = {"seed": self.seed(lane)}
            self._send_reset(lane, params, entry)

    def _drop_practice_reset(self, lane):
        entry = self.practice_reset[lane]
        self.practice_reset[lane] = None
        if self.repro:
            if entry and "player_snapshot" in entry:
                groups = (*self.pools.monster, *self.pools.elite, *self.pools.boss, *self.pools.probe,
                          self.pools.boss2, self.pools.failures)
                for pool in groups:
                    retained = [candidate for candidate in pool
                                if not (candidate["snap"] == entry["player_snapshot"] and candidate["act"] == entry["act"]
                                        and (candidate["encounter"] == entry["encounter"] or entry.get("probe")))]
                    pool.clear()
                    pool.extend(retained)
            return
        while entry is not None and entry in self.pool:
            self.pool.remove(entry)

    def _respawn(self, lane, error):
        while True:
            self.lane_failures[lane] += 1
            if self.lane_failures[lane] > MAX_CONSECUTIVE_LANE_FAILURES:
                raise STS2LaneError(lane, f"{self.lane_failures[lane]} consecutive host failures: {error}") from error
            if self.on_recovery is not None:
                self.on_recovery(lane)
            try:
                self.env.respawn_lane(lane)
                return
            except STS2HostError as exc:
                error = exc

    def _run_reset_params(self, lane):
        params = {"mode": "run", "seed": self.seed(lane)}
        if self.repro:
            params.update(self._cut_flags(), snapshots=True)
            probs = self.settings.run_start_probs
            if probs[0] < 1:
                act = int(self.rng.choice(3, p=np.asarray(probs) / sum(probs)))
                if self.act_pools.get(act):
                    params["act_start"] = self.act_pools[act][int(self.rng.integers(len(self.act_pools[act])))]
        return params

    def _cut_flags(self):
        return {"loop_cut": self.settings.loop_cut, "stall_turns": self.settings.stall_turns}

    def _send_reset(self, lane, params, entry=None):
        self.resetting.add(lane)
        self.frames[lane] = None
        self.lengths[lane] = 0
        self.last_snapshot[lane] = None
        self.combat[lane] = None
        while True:
            self.practice_reset[lane] = entry
            self.practice[lane] = entry is not None
            self.restarted[lane] = (entry is not None and entry.get("slot") == "failure"
                                    if self.repro else entry is not None)
            self.episodes[lane] = EpisodeState(spec=entry if self.repro and entry is not None else
                                               params.get("spec", {}))
            try:
                self.env.send(lane, "reset", params)
                return
            except STS2HostError as exc:
                self._drop_practice_reset(lane)
                self._respawn(lane, exc)
                params, entry = self._run_reset_params(lane), None

    def _capture_combat(self, lane, frame):
        if frame.extra.get("snapshot") is not None:
            self.last_snapshot[lane] = frame.extra["snapshot"]
        snapshot = frame.extra.get("snapshot", self.last_snapshot[lane])
        combat = frame.extra.get("combat")
        if snapshot is not None and isinstance(combat, dict):
            self.combat[lane] = snapshot, combat

    def _observe(self, lane, frame):
        state = self.episodes[lane]
        if not self.practice[lane]:
            extra = frame.extra
            ast = extra.get("act_start")
            if self.repro and isinstance(ast, dict) and ast.get("Act") in self.act_pools:
                self.act_pools[ast["Act"]].append(ast)
            if "snapshot" in extra:
                self.last_snapshot[lane] = extra["snapshot"]
                state.snapshot_step = self.lengths[lane]
                if self.repro:
                    # The snapshot view is only retained while it is eligible
                    # for reuse. No observation is serialized into the reset.
                    state.snapshot_view = _deck_view(frame)
                    if self.rng.random() < self.settings.probe_prob:
                        self.pools.add_probe(frame.act, extra["snapshot"], state.snapshot_view)
            combat = extra.get("combat")
            if isinstance(combat, dict):
                state.room = _room(combat)
                state.combat_act = int(combat.get("act", frame.act))
                state.encounter = combat.get("encounter")
                state.combat_encounter = self.catalog.encounter_id(state.encounter)
                state.combat_entry = None
                snapshot = self.last_snapshot[lane]
                fresh = self.lengths[lane] - state.snapshot_step in (0, 1)
                if self.repro and snapshot is not None and fresh and all(k in combat for k in ("act", "room", "encounter")):
                    previous = next((enc for act, enc in state.bosses if act == state.combat_act), None)
                    second = state.room == 3 and any(act == state.combat_act for act, _ in state.bosses)
                    nxt = (self.catalog.encounter_name(frame.header[17])
                           if state.room == 3 and not second else None)
                    state.combat_entry = self.pools.add(
                        combat, snapshot, state.snapshot_view, second=second, next_encounter=nxt,
                        prev_encounter=previous if second else None)
        elif not self.lengths[lane]:
            state.room = _room(state.spec) or _room(frame.extra.get("combat"))
            state.combat_act = int(state.spec.get("act", frame.act))
            state.encounter = state.spec.get("encounter")
            state.combat_encounter = self.catalog.encounter_id(state.encounter)
            if self.settings.shaped_rewards and state.room == 3:
                state.enemy_start = _enemy_hp(frame)
        if frame.in_combat and not state.room:
            state.combat_act = frame.act
            # The compact global token carries the room code even when the
            # host's optional combat metadata is disabled.
            global_rows = np.flatnonzero(frame.tok_ints[:, 0] == 1)
            if len(global_rows):
                value = int(frame.tok_feats[global_rows[0], 14])
                if value in (1, 2, 3):
                    state.room = value
        if frame.in_combat and state.room == 3 and not state.combat_encounter:
            state.combat_encounter = int(frame.header[16])

    def _receive_reset(self, lane, frame):
        self.resetting.remove(lane)
        if isinstance(frame, STS2HostError):
            self._drop_practice_reset(lane)
            self._respawn(lane, frame)
            self._send_reset(lane, self._run_reset_params(lane))
            return
        if frame.done or frame.stuck or not frame.num_actions:
            if self.practice_reset[lane] is None:
                self._respawn(lane, STS2HostError("STS2 run reset did not return a legal decision"))
            self._drop_practice_reset(lane)
            self._send_reset(lane, self._run_reset_params(lane))
            return
        self.practice_reset[lane] = None
        self.frames[lane] = frame
        self._future_current[lane] = None
        state = self.episodes[lane]
        vitals = _team_player_vitals(frame)
        if vitals is None:
            state.hp_start, state.max_hp = frame.hp, max(1, frame.max_hp)
        else:
            state.team_hp_start = sum(hp for hp, _ in vitals) / len(vitals)
            state.hp_start = int(round(state.team_hp_start))
            state.max_hp = max(1, int(round(sum(maximum for _, maximum in vitals) / len(vitals))))
        state.floor, state.act = frame.floor, frame.act
        if self.settings.shaped_rewards:
            state.held = _potions_held(frame)
        self._observe(lane, frame)
        if not self.repro and self.settings.failure_fraction:
            self._capture_combat(lane, frame)

    def _settle_potion_discards(self, state, row, reward):
        for collection, pending, _ in state.pending_discards:
            if collection == self.collection and pending != row:
                self.rows["reward"][pending] -= self.settings.potion_discard_penalty
                state.total_reward -= self.settings.potion_discard_penalty
            else:
                # Earlier slots may already belong to the learner.
                reward -= self.settings.potion_discard_penalty
        state.pending_discards.clear()
        return reward

    def _record_transition(self, lane, row, after, version):
        rows, before = self.rows, self.frames[lane]
        state, settings = self.episodes[lane], self.settings
        length = self.lengths[lane] + 1
        limit = settings.max_steps_combat if self.repro and self.practice[lane] else settings.max_episode_steps
        terminal, end = status_of(after, length, limit)
        combat_win = after.combats_won > before.combats_won or (after.victory and not before.victory)
        practice = self.practice[lane]
        stuck = after.stuck or (not after.done and not after.num_actions)
        if self.repro and end and not terminal:
            terminal = stuck = True
        stage = int(after.header[23])
        chain = bool(state.spec.get("next_encounter"))
        practice_end = practice and (end or combat_win and not chain)
        if practice_end and combat_win:
            terminal = True
        end = end or practice_end
        win = not stuck and (after.victory or (practice_end and combat_win and not chain))
        if end and (coop := after.extra.get("coop")) is not None:
            self.coop_totals = add_coop_episode(self.coop_totals, coop, after.victory and not stuck)
        instantaneous = (not practice and not before.in_combat and isinstance(after.extra.get("combat"), dict)
                         and (after.done or combat_win))
        if instantaneous:
            self.lengths[lane] = length
            self._observe(lane, after)
        combat_end = (before.in_combat or instantaneous) and (
            combat_win or not after.in_combat or end or int(before.header[23]) != stage)
        combat_win = not stuck and (combat_win or (combat_end and not terminal and not after.in_combat))
        # Legacy collection continues to accept explicit host rewards.
        if settings.shaped_rewards:
            action = before.cand_ints[int(rows["action"][row])]
            if action[0] == USE_POTION:
                target = int(action[1])
                if not (0 <= target < len(before.tok_ints) and int(before.tok_ints[target, 1]) in self.free_potions):
                    state.potions += 1
            if practice:
                if chain and int(before.header[23]) > 0 and not state.enemy_start:
                    state.enemy_start = _enemy_hp(before)
                reward = combat_reward(settings, state, before, after, win) if end else 0.0
            else:
                reward = run_reward(settings, state, before, after, terminal, win, combat_win)
                actor_slot = int(action[4]) if len(action) > 4 else 0
                if actor_slot and len(_player_creature_rows(before)) < 2:
                    actor_slot = 0
                if state.pending_discards and state.pending_discards[0][2] != actor_slot:
                    reward = self._settle_potion_discards(state, row, reward)
                if action[0] == DISCARD_POTION:
                    state.pending_discards.append((self.collection, row, actor_slot))
                held = _potions_held(after)
                gained = held - state.held
                discard_window_ended = bool(state.pending_discards) and _potion_discard_window_ended(
                    before, after, action, gained)
                if state.pending_discards:
                    if actor_slot:
                        if (gained == 1 and before.floor == after.floor and before.act == after.act
                                and len(_player_creature_rows(after)) >= 2
                                and _picked_potion(before, after, action, actor_slot)):
                            del state.pending_discards[:1]
                    elif gained > 0 and not discard_window_ended:
                        del state.pending_discards[:gained]
                state.held = held
                if end or after.decision_kind == MAP or discard_window_ended:
                    reward = self._settle_potion_discards(state, row, reward)
        else:
            reward = transition_reward(before, after, terminal and not (practice_end and combat_win))
        self.lengths[lane] = length
        state.total_reward += reward
        if not self.repro and self.settings.failure_fraction:
            if not practice and self.combat[lane] is not None and before.in_combat and terminal and not combat_win:
                self.pool.append(self.combat[lane])
            if combat_win or before.in_combat and not after.in_combat:
                self.combat[lane] = None
            self._capture_combat(lane, after)
        if self.repro and combat_end and not practice:
            entry = state.combat_entry
            if settings.failure_restart_frac > 0 and entry is not None and after.done and not after.victory and not stuck:
                self.pools.add_failure(entry, entry["snap"], entry["view"], floor=before.floor,
                                       second=bool(entry.get("second")), next_encounter=entry.get("next"),
                                       prev_encounter=entry.get("prev"))
            if state.room == 3 and combat_win:
                encounter = state.encounter or self.catalog.encounter_name(before.header[16])
                state.bosses.append((state.combat_act, encounter))
        resolved_combat = combat_end and not stuck and (terminal or not end or combat_win)
        if settings.adaptive_curriculum and resolved_combat and state.combat_act in (0, 1) and state.room in (1, 2, 3):
            self.progress_wins.append(combat_win)
        if self.repro and practice_end:
            spec = state.spec
            if not settings.adaptive_curriculum and spec.get("slot") is None:
                self.progress_wins.append(win)
            if not stuck and chain:
                self.curriculum.record(("chain", spec["encounter"], spec["next_encounter"]), win)
            elif not stuck and spec.get("second"):
                self.curriculum.record(("b2", spec["encounter"]), win)
        rows["reward"][row] = reward
        rows["done"][row] = terminal
        rows["episode_end"][row] = end
        rows["version"][row] = version
        rows["lane_id"][row] = lane
        rows["next_value"][row] = 0
        rows["combat"][row] = before.in_combat
        rows["run_end"][row] = end and not practice
        rows["act"][row] = after.act
        rows["floor"][row] = after.floor
        rows["win"][row] = after.victory and not stuck
        rows["practice_end"][row] = practice_end
        rows["practice_win"][row] = practice_end and win
        rows["restart"][row] = self.restarted[lane]
        rows["mode"][row] = MODE_COMBAT if practice else MODE_RUN
        rows["stuck"][row] = stuck
        rows["run_return"][row] = state.total_reward if end else 0.0
        hp_delta = 0.0
        if end:
            vitals = _team_player_vitals(after)
            if vitals is None:
                hp_delta = (after.hp - state.hp_start) / state.max_hp
            else:
                initial_hp = state.team_hp_start if state.team_hp_start is not None else state.hp_start
                hp_delta = (sum(hp for hp, _ in vitals) / len(vitals) - initial_hp) / state.max_hp
        rows["hp_delta"][row] = hp_delta
        rows["combat_end"][row] = resolved_combat
        rows["combat_win"][row] = combat_end and combat_win
        rows["combat_room"][row] = state.room if before.in_combat or instantaneous else 0
        rows["combat_act"][row] = state.combat_act if before.in_combat or instantaneous else before.act
        rows["combat_encounter"][row] = state.combat_encounter if before.in_combat or instantaneous else 0
        rows["decision_kind"][row] = before.decision_kind
        if self._future is not None:
            before_summary = self._future_current[lane] or FutureObservation.from_frame(before)
            after_summary = FutureObservation.from_frame(after, stuck=stuck)
            self._future[row] = (before_summary, after_summary)
            self._future_current[lane] = after_summary if not end else None
        self.restarted[lane] = False
        state.floor, state.act = max(state.floor, after.floor), after.act
        if not practice and combat_end:
            state.room = 0
            state.combat_encounter = 0
            state.encounter = None
            state.combat_entry = None
        if practice and chain and stage > state.stage:
            state.stage = stage
            state.enemy_start = _enemy_hp(after) if after.in_combat else {}
            state.combat_encounter = self.catalog.encounter_id(state.spec["next_encounter"])
        if not end and not instantaneous:
            self._observe(lane, after)
        self.frames[lane] = after
        return terminal, end

    def _bootstrap(self, transitions):
        if transitions:
            for index, (_, frame) in enumerate(transitions):
                pack_observation(frame, self.rows, self.tail + index, self.model)
            self.policy(self.tail, len(transitions), bootstrap=True)
            self.rows["next_value"][[row for row, _ in transitions]] = self.rows["value"][self.tail:self.tail + len(transitions)]

    def _poll(self, timeout=None):
        try:
            return self.env.poll_ready(timeout)
        except STS2LaneError as exc:
            return exc.replies | {exc.lane: exc}

    def collect(self, count, version):
        rows, lanes = self.rows, self.settings.envs
        self.coop_totals = None
        if not 0 <= count <= self.tail:
            raise ValueError("STS2 rollout does not fit its slot")
        if not count:
            return self.pools.failure_count() if self.repro else len(self.pool)
        self.collection += 1
        if self.repro and self.progress_version != version:
            self.curriculum.update_progress(self.progress_wins)
            self.progress_wins.clear()
            self.progress_version = version
        self._future = [None] * count if self.settings.future_horizon > 0 else None
        rows["fh_valid"][:count] = False
        rows["fh_target"][:count] = 0
        self.start_episodes(lane for lane in range(lanes) if self.frames[lane] is None and lane not in self.resetting)
        asynchronous = self.settings.async_collect and lanes > 1
        pending_steps, live_rows, retry_rows = {}, {}, {}

        def recover_step(lane, row, error):
            previous = live_rows.pop(lane, None)
            if previous is not None:
                # Truncate at the last confirmed observation and retain its
                # bootstrap value, computed before sending the failed action.
                rows["episode_end"][previous] = True
                rows["stuck"][previous] = True
            self._respawn(lane, error)
            self._send_reset(lane, self._run_reset_params(lane))
            # Keep this row reserved for the lane to preserve its time order.
            retry_rows[lane] = row

        def send_step(lane, row):
            previous = live_rows.get(lane)
            if previous is not None:
                rows["next_value"][previous] = rows["value"][row]
            try:
                self.env.send(lane, "step", {"action": int(rows["action"][row])})
            except STS2HostError as exc:
                recover_step(lane, row, exc)
            else:
                pending_steps[lane] = row

        start = 0
        while start < count or pending_steps or retry_rows or (not asynchronous and self.resetting):
            if asynchronous or not (pending_steps or self.resetting):
                if retry_rows:
                    for lane, row in list(retry_rows.items()):
                        if self.frames[lane] is not None:
                            del retry_rows[lane]
                            pack_observation(self.frames[lane], rows, row, self.model)
                            self.policy(row, 1)
                            send_step(lane, row)
                active = [lane for lane, frame in enumerate(self.frames)
                          if frame is not None and lane not in pending_steps][:count - start]
                if active:
                    for row, lane in enumerate(active, start):
                        pack_observation(self.frames[lane], rows, row, self.model)
                    self.policy(start, len(active))
                    for row, lane in enumerate(active, start):
                        send_step(lane, row)
                    start += len(active)
            replies = self._poll()
            if asynchronous:
                replies.update(self._poll(0))
            else:
                while len(replies) < len(pending_steps) + len(self.resetting):
                    replies.update(self._poll())
                replies = dict(sorted(replies.items()))
            resets, bootstrap = [], []
            for lane, frame in replies.items():
                if lane in self.resetting:
                    self._receive_reset(lane, frame)
                    continue
                row = pending_steps.pop(lane)
                try:
                    if isinstance(frame, STS2HostError):
                        raise frame
                    terminal, end = self._record_transition(lane, row, frame, version)
                except STS2HostError as exc:
                    recover_step(lane, row, exc)
                    continue
                self.lane_failures[lane] = 0
                live_rows.pop(lane, None)
                if end:
                    resets.append(lane)
                    if not terminal:
                        bootstrap.append((row, frame))
                else:
                    live_rows[lane] = row
            self.start_episodes(resets)
            self._bootstrap(bootstrap)
        self._bootstrap([(row, self.frames[lane]) for lane, row in live_rows.items()])
        if self._future is not None:
            rollout_future_labels(rows, self._future, count, lanes, self.settings.future_horizon)
            self._future = None
        return self.pools.failure_count() if self.repro else len(self.pool)


@dataclass(frozen=True, slots=True)
class FutureObservation:
    in_combat: bool
    key: tuple[int, int]
    hp: int | float | None
    max_hp: int | float
    done: bool
    victory: bool
    stuck: bool
    enemy_left: float

    @classmethod
    def from_frame(cls, frame, *, stuck=False):
        header = getattr(frame, "header", ())
        if header is None:
            header = ()
        in_combat = bool(header[11]) if len(header) > 11 else bool(getattr(frame, "in_combat", False))
        key = (int(header[7]) if len(header) > 7 else int(getattr(frame, "floor", 0)),
               int(header[23]) if len(header) > 23 else 0)
        vitals = _team_player_vitals(frame)
        if vitals is None:
            hp, max_hp = getattr(frame, "hp", None), getattr(frame, "max_hp", 1)
        else:
            hp = sum(h for h, _ in vitals)
            max_hp = max(1.0, sum(m for _, m in vitals))
        return cls(in_combat, key, hp, max_hp,
                   bool(getattr(frame, "done", False)), bool(getattr(frame, "victory", False)),
                   bool(getattr(frame, "stuck", False)) or stuck, _enemy_left(frame) if in_combat else 0.0)


def _label_fight(obs, values, rewards, after, boot, horizon, *, complete, lost):
    """The five reference targets on one contiguous combat segment.

    A collector chunk can end inside a combat. In that case only windows for
    which the complete horizon is available can be supervised.
    """
    n = len(obs)
    valid = np.zeros(n, dtype=bool)
    target = np.zeros((n, 5), dtype=np.float32)
    if after is None or after.stuck or after.hp is None or horizon <= 0:
        return valid, target
    starts = np.arange(n)
    stops = np.minimum(starts + horizon, n)
    valid[:] = complete | (starts + horizon <= n)
    hp = np.array([o.hp for o in obs] + [0 if lost else after.hp])
    max_hp = np.maximum([o.max_hp for o in obs], 1)
    left = np.array([o.enemy_left for o in obs] + [
        obs[-1].enemy_left if lost else 0.0 if complete else after.enemy_left])
    cumulative = np.concatenate(([0.0], np.cumsum(rewards, dtype=np.float64)))
    v = np.append(np.asarray(values, dtype=np.float64), boot)
    target[:, 0] = cumulative[stops] - cumulative[starts] + v[stops] - v[starts]
    target[:, 1] = (hp[stops] - hp[starts]) / max_hp
    target[:, 2] = left[stops] - left[starts]
    ended = complete & (stops == n)
    target[:, 3] = ended & (not lost)
    target[:, 4] = ended & lost
    target[~valid] = 0
    return valid, target


def future_labels(obs, values, rewards, boot, after, H):
    """Reference future-head labels for a trajectory ending at a fight boundary."""
    n = len(obs)
    valid, target = np.zeros(n, bool), np.zeros((n, 5), np.float32)
    if not n or H <= 0:
        return valid, target
    frames = [FutureObservation.from_frame(o) for o in obs]
    final = FutureObservation.from_frame(after) if after is not None else None
    i = 0
    while i < n:
        if not frames[i].in_combat:
            i += 1
            continue
        j = i + 1
        while j < n and frames[j].in_combat and frames[j].key == frames[i].key:
            j += 1
        nxt = frames[j] if j < n else final
        if nxt is not None:
            lost = nxt.done and not nxt.victory
            next_value = 0.0 if nxt.done else float(values[j]) if j < n else boot
            valid[i:j], target[i:j] = _label_fight(frames[i:j], values[i:j], rewards[i:j],
                                                   nxt, next_value, H, complete=True, lost=lost)
        i = j
    return valid, target


def rollout_future_labels(rows, transitions, count, lanes, horizon):
    """Compute labels on lane-local sequences after all next values are known."""
    order = np.argsort(rows["lane_id"][:count], kind="stable")
    lengths = np.bincount(rows["lane_id"][:count], minlength=lanes)
    start = 0
    for length in lengths:
        indices = order[start:start + length]
        start += length
        i = 0
        while i < length:
            first = int(indices[i])
            if not transitions[first][0].in_combat:
                i += 1
                continue
            j = i + 1
            key = transitions[first][0].key
            while j < length:
                previous, current = int(indices[j - 1]), int(indices[j])
                frame = transitions[current][0]
                if (rows["episode_end"][previous] or rows["combat_end"][previous]
                        or not frame.in_combat or frame.key != key):
                    break
                j += 1
            batch = indices[i:j]
            last = batch[-1]
            obs = [transitions[row][0] for row in batch]
            after = transitions[last][1]
            complete = bool(rows["combat_end"][last]) or not after.in_combat or after.key != obs[-1].key
            if not rows["stuck"][last] and not (rows["episode_end"][last] and not complete):
                lost = complete and after.done and not after.victory
                valid, target = _label_fight(obs, rows["value"][batch], rows["reward"][batch],
                                             after, float(rows["next_value"][last]), horizon,
                                             complete=complete, lost=lost)
                rows["fh_valid"][batch], rows["fh_target"][batch] = valid, target
            i = j


def _episode_starts(rows, order):
    starts = np.ones(len(order), dtype=bool)
    previous, current = order[:-1], order[1:]
    starts[1:] = ((rows["lane_id"][previous] != rows["lane_id"][current]) |
                  rows["episode_end"][previous] | rows["done"][previous])
    return starts


def fight_spans(rows, order, *, at_map, episode_starts=None):
    """Return fight starts, last combat rows, and carry cuts in lane-sorted coordinates."""
    if episode_starts is None:
        episode_starts = _episode_starts(rows, order)
    combat = rows["combat"][order]
    run = rows["mode"][order] == MODE_RUN
    same_fight = np.zeros(len(order), dtype=bool)
    floor, stage = (rows["header"][:, word][order] for word in (7, 23))
    same_fight[1:] = (~episode_starts[1:] & combat[:-1] & (floor[1:] == floor[:-1]) &
                     (stage[1:] == stage[:-1]) & run[:-1])
    post_fight = np.flatnonzero(combat[:-1] & run[:-1] & run[1:] & ~episode_starts[1:] &
                               (~combat[1:] | ~same_fight[1:])) + 1
    cuts = post_fight
    if at_map and len(cuts):
        # Include episode starts as sentinels so the search cannot cross a reset.
        decisions = rows["decision_kind"][order]
        targets = np.append(np.flatnonzero(episode_starts | combat | (decisions == MAP) |
                                          (decisions == REFERENCE_MAP)), len(order))
        cuts = targets[np.searchsorted(targets, post_fight)]
        keep = ~np.append(episode_starts, True)[cuts]
        post_fight, cuts = post_fight[keep], cuts[keep]
    starts = np.flatnonzero(combat & run & ~same_fight)
    last = post_fight - 1
    return starts[np.searchsorted(starts, last, side="right") - 1], last, cuts


def _backward_gae(advantage, order, lengths, delta, continuation, discount, cuts=None):
    ends = lengths.cumsum()
    carry = np.zeros(len(lengths), dtype=np.float32)
    for offset in range(1, int(lengths.max(initial=0)) + 1):
        active = lengths >= offset
        batch = order[ends[active] - offset]
        step = delta[batch] + discount * carry[active] * continuation[batch]
        advantage[batch] = step
        carry[active] = step if cuts is None else np.where(cuts[batch], 0, step)


def _macro_advantage(rows, order, episode_starts, lanes, macro_lam):
    macro = np.flatnonzero(~rows["combat"][order] & (rows["mode"][order] == MODE_RUN))
    if not len(macro):
        return
    count = len(order)
    ends = np.append(np.flatnonzero(episode_starts[1:]) + 1, count)
    episode_end = ends[np.searchsorted(ends, macro, side="right")]
    next_macro = np.append(macro[1:], count)
    continues = next_macro < episode_end
    stop = np.minimum(next_macro, episode_end)
    rewards = np.append(0, np.cumsum(rows["reward"][order], dtype=np.float64))
    last = order[episode_end - 1]
    boot = np.where(rows["done"][last], 0, rows["next_value"][last])
    boot[continues] = rows["value"][order[next_macro[continues]]]
    indices = order[macro]
    delta = (rewards[stop] - rewards[macro] + boot - rows["value"][indices]).astype(np.float32)
    lengths = np.bincount(rows["lane_id"][indices], minlength=lanes)
    advantage = np.empty(len(macro), dtype=np.float32)
    _backward_gae(advantage, np.arange(len(macro)), lengths, delta, continues, macro_lam)
    rows["advantage"][indices] = advantage


def gaussian_advantage(rows, count, lanes, gamma, gae_lambda, *, macro_lam=0.95, two_clock_gae=False,
                       combat_fight_boot=False, combat_fight_boot_map=False):
    # Group indices by lane while preserving the time order within each lane.
    lane_ids = rows["lane_id"][:count]
    order = np.argsort(lane_ids, kind="stable")
    lengths = np.bincount(lane_ids, minlength=lanes)
    delta = rows["reward"][:count] + gamma * rows["next_value"][:count] * ~rows["done"][:count] - rows["value"][:count]
    continuation = ~(rows["episode_end"][:count] | rows["done"][:count])
    episode_starts = _episode_starts(rows, order) if two_clock_gae or combat_fight_boot else None
    cuts = None
    if combat_fight_boot:
        _, _, cut = fight_spans(rows, order, at_map=combat_fight_boot_map, episode_starts=episode_starts)
        cuts = np.zeros(count, dtype=bool)
        cuts[order[cut]] = True
    _backward_gae(rows["advantage"], order, lengths, delta, continuation, gamma * gae_lambda, cuts)
    if two_clock_gae:
        _macro_advantage(rows, order, episode_starts, lanes, macro_lam)
    rows["returns"][:count] = rows["advantage"][:count] + rows["value"][:count]


def rollout_advantages(rows, count, lanes, settings):
    gaussian_advantage(rows, count, lanes, settings.gamma, settings.gae_lambda,
                       **{key: getattr(settings, key) for key in ACTOR_GAE_OPTIONS})


def local_worker(runtime, binary, model_config, settings, ring_spec, slot, policy_model, connection, banks=1):
    def stop(_signal, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    torch.set_num_threads(1)
    with connection, RolloutShmRing.attach(ring_spec) as ring, STS2PipelinedVecEnv(runtime, binary, settings.envs) as env:
        workers = ring.spec.num_slots // banks
        bank_rows = [ring.slot(slot + bank * workers) for bank in range(banks)]

        def learner_policy(start, count, *, bootstrap=False):
            connection.send_bytes(ROLLOUT_TOKEN.pack(INFER, count, (start << 1) | bootstrap))
            if connection.recv_bytes(16) != ROLLOUT_TOKEN.pack(INFER, count, (start << 1) | bootstrap):
                raise RuntimeError("Mismatched STS2 inference acknowledgement")

        def report_recovery(lane):
            connection.send_bytes(ROLLOUT_TOKEN.pack(RECOVER, lane, 0))

        if policy_model is not None:
            policies = [CPUInference(policy_model, rows, settings.action_seed) for rows in bank_rows]
            for policy in policies[1:]:
                policy.generator = policies[0].generator
        else:
            policies = [learner_policy] * banks
        actor = RolloutActor(env, bank_rows[0], model_config, settings, policies[0], report_recovery)
        while True:
            try:
                operation, count, version = ROLLOUT_TOKEN.unpack(connection.recv_bytes(16))
            except EOFError:
                return
            if operation == STOP:
                return
            if operation != COLLECT:
                raise RuntimeError("Invalid STS2 actor command")
            bank, version = divmod(version, 2**32)
            actor.rows, actor.policy = bank_rows[bank], policies[bank]
            pool_size = actor.collect(count, version)
            rollout_advantages(actor.rows, count, settings.envs, settings)
            token = ROLLOUT_TOKEN.pack(slot, count, (version << 32) | pool_size)
            if getattr(actor, "coop_totals", None) is not None:
                token += json.dumps({"coop_totals": actor.coop_totals}, separators=(",", ":")).encode()
            connection.send_bytes(token)
