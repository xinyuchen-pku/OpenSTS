"""Read-only training dashboard. Copy this file and static/ for standalone use.

The optional provenance JSON accepts these top-level sections:

* code_repositories: [{name, purpose, path, branch, commit, notes, source}]
* hyperparameters: [{name, config, source}], where config is a settings object
* jobs: [{run, phase, job_id, queue, queue_id, gpu_type, gpu_count, cpu,
          node, created_at, started_at, ended_at, wall_clock_seconds,
          throughput, metrics, source}]
* reproduction_commands: [{run, name, command, source}]
* changelog and notes: strings or [{text, source}] entries

Use full Git commit SHAs, timestamps with time zones, seconds for durations,
and include units in throughput and metric values. Without a separate file,
the dashboard uses each run's saved config for hyperparameters and reads the
other sections from the provenance object in its config or run manifest.
"""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache, partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
from random import Random
import re
import stat
from statistics import median
from threading import Lock
import time
from urllib.parse import parse_qs, urlsplit


TITLE = "OpenSTS Training Hub"
MILESTONES = (500_000_000, 1_000_000_000, 4_000_000_000)
PHASES = ("t_collect", "t_prep", "t_ppo")
ENCOUNTERS = tuple(f"act{act}_{kind}_win_rate" for act in (1, 2, 3) for kind in ("elite", "boss"))
ELITES = tuple(f"act{act}_elite" for act in (1, 2, 3))
MONSTERS = tuple(f"act{act}_monster" for act in (1, 2, 3))
BOSS_RATES = tuple(f"{prefix}boss_act{act}_win_rate" for prefix in ("actual_", "") for act in (1, 2, 3))
DEATH_ROOMS = ("Monster", "Elite", "Boss")
ACTION_SCREENS = ("CARD_REWARD", "SHOP", "EVENT", "REST_SITE", "MAP", "REWARDS")
COOP_FIELDS = (
    "coop_episodes", "coop_both_alive_win_rate", "coop_single_survivor_win_rate",
    "coop_p0_alive_rate", "coop_p1_alive_rate", "coop_p0_hp_frac", "coop_p1_hp_frac", "coop_team_hp_frac",
    "coop_p0_deck", "coop_p1_deck", "coop_p0_gold", "coop_p1_gold",
    "coop_p0_deaths_mean", "coop_p1_deaths_mean", "coop_revives_mean", "coop_p0_turns_mean", "coop_p1_turns_mean",
    "coop_combats_both_alive_rate", "coop_combats_single_survivor_rate",
)
COOP_SEED_LIMIT = 24
EVAL_FIELDS = ("win_rate", "floor_mean", "floor_median", "floor_p90", "floor_max", "runs", "stuck",
               "reach_act1_boss", "reach_act2", "reach_act2_boss", "reach_act3", "rooms_mean", "rooms_p90",
               *ENCOUNTERS, *COOP_FIELDS)
TRAIN_FIELDS = ("sps", "sps_per_gpu", *PHASES, "t_checkpoint", "elapsed_seconds", "optimizer_steps",
                "dt_version", "overlap_hidden_s", "overlap_efficiency", "overlap_exposed_s",
                "lag", "admitted", "stale_steps", "stale_frac", "macro_frac", "progress", "mix_monster", "mix_elite",
                "loss_pi", "loss_v", "entropy", "approx_kl", "clip_frac",
                "failure_restart_win_rate", "failure_pool_size", "failure_restarts", "remote_used", "local_steps",
                "ev_combat", "ev_macro", "loss_v_macro", "entropy_macro", "entropy_map",
                "grad_norm", "grad_clip", "lr_now", "muon_lr", "epochs", "nan_skipped", "fh_loss", "phi_loss",
                "prune_teacher_loss", "prune_teacher_rows", "prune_teacher_uses", "prune_teacher_coverage",
                "run_win_rate", "run_floor_mean", "floor_p90", "run_floor_max", "run_episodes", "combat_episodes", "stuck",
                "run_reach_act2", "run_reach_act3", "run_return", "hp_delta", "run_hp_shaped", "run_dmg_shaped",
                "run_rooms_mean", "run_rooms_coverage", "run_seconds_median", "run_seconds_p90",
                "elite_pots", "run_pot_wasted", "run_pot_cost", "boss_win_rate", *BOSS_RATES, *MONSTERS, *ELITES,
                *(f"deaths_{room.lower()}" for room in DEATH_ROOMS),
                *(f"actions_{screen.lower()}" for screen in ACTION_SCREENS), *COOP_FIELDS)
TRAIN_KEYS = frozenset(TRAIN_FIELDS)
SHARED_FIELDS = TRAIN_KEYS.intersection(EVAL_FIELDS)
AXIS_FIELDS = ("version", "time")
HARDWARE_FIELDS = ("gpu_util", "mem_used_gb", "power_w", "temp_c")
SERIES_FIELDS = tuple(dict.fromkeys(EVAL_FIELDS + TRAIN_FIELDS + AXIS_FIELDS + HARDWARE_FIELDS))
ALIASES = {
    "step": ("steps", "global_step", "global_steps", "total_steps", "env_steps", "env_step", "current_step", "latest_step"),
    "sps": ("live_sps", "steps_per_second", "accepted_sps"),
    "t_ppo": ("t_learn",), "lag": ("mean_lag", "policy_lag"), "stale_steps": ("stale_rows",),
    "floor_mean": ("mean_floor",), "reach_act2": ("act2_reach", "reach_act2_rate"),
    "reach_act3": ("act3_reach", "reach_act3_rate"), "loss_pi": ("policy_loss",), "loss_v": ("value_loss",),
    "failure_pool_size": ("pool_size",), "failure_restarts": ("restarts",),
    "failure_restart_win_rate": ("restart_win_rate",),
    "version": ("update_version", "updates", "policy_version"),
    "floor_max": ("max_floor",), "local_steps": ("local", "local_used"),
    "remote_used": ("remote_steps",), "hp_delta": ("mean_hp_delta",),
    "t_checkpoint": ("t_ckpt",), "overlap_exposed_s": ("t_ppo_wait",),
    "runs": ("episodes",), "admitted": ("fresh_steps", "accepted_rows", "training_rows"),
    "grad_clip": ("grad_clip_frac",),
}
LOGS = ("events.jsonl", "telemetry.jsonl", "metrics.jsonl", "eval.jsonl", "hardware.jsonl")
RUN_FILES = (*LOGS, "status.json", "run.json", "config.json", "checkpoints")
BATCH_FIELDS = ("batch_steps", "minibatch", "grad_accum", "epochs", "optimizer", "lr", "muon_lr", "ema_decay")
EXPORT_STREAMS = {"metrics": "metrics.jsonl", "eval": "eval.jsonl", "hardware": "hardware.jsonl"}
IDLE_AFTER_SECONDS = 300


def number(value):
    return value if type(value) in (int, float) and abs(value) <= 1e300 else None


def first_number(row, *keys):
    for key in keys:
        value = number(row.get(key))
        if value is not None:
            return value
    return None


def object_value(value):
    return value if isinstance(value, dict) else {}


def timestamp(row):
    for key in ("time", "timestamp"):
        value = row.get(key)
        if number(value) is not None:
            return value
        if isinstance(value, str):
            try:
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
                if parsed.tzinfo is not None:
                    return parsed.timestamp()
            except (ValueError, OverflowError, OSError):
                pass
    return None


def decode_object(data):
    try:
        return object_value(json.loads(data, parse_float=lambda value: number(float(value)),
                                       parse_constant=lambda _: None))
    except (ValueError, UnicodeError, RecursionError):
        return {}


def read_object(path):
    try:
        return decode_object(path.read_bytes())
    except OSError:
        return {}


def file_version(path):
    try:
        info = path.stat()
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
    except OSError:
        return None


@dataclass
class GrowingLog:
    """Keep a byte offset and retry a partial final record on the next read."""

    identity: tuple | None = None
    offset: int = 0
    rows: list = field(default_factory=list)
    version: tuple | None = None
    trailer: bytes = b""

    def read(self, path, normalize):
        try:
            with path.open("rb") as stream:
                info = os.fstat(stream.fileno())
                identity = (info.st_dev, info.st_ino)
                version = (info.st_size, info.st_mtime_ns, info.st_ctime_ns)
                if identity == self.identity and self.trailer and version != self.version:
                    stream.seek(self.offset - len(self.trailer))
                    prefix_changed = stream.read(len(self.trailer)) != self.trailer
                else:
                    prefix_changed = False
                if identity != self.identity or info.st_size < self.offset or (
                    self.version and info.st_size <= self.version[0] and version != self.version
                ) or prefix_changed:
                    self.offset = 0
                    self.rows.clear()
                self.identity, self.version = identity, version
                stream.seek(self.offset)
                partial_row = None
                while raw := stream.readline():
                    row = normalize(decode_object(raw))
                    if not raw.endswith(b"\n"):
                        partial_row = row
                        break
                    self.offset = stream.tell()
                    if row is not None:
                        self.rows.append(row)
                stream.seek(max(0, self.offset - 256))
                self.trailer = stream.read(min(256, self.offset))
                if partial_row is not None:
                    return [*self.rows, partial_row]
        except OSError:
            self.identity, self.offset, self.version = None, 0, None
            self.trailer = b""
            self.rows.clear()
        return self.rows


def seed_key(value):
    if isinstance(value, str):
        return json.dumps(value)
    if type(value) is int:
        return json.dumps(str(value))
    if isinstance(value, dict) and value:
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return None


def paired_episodes(row):
    wins, floors = row.get("wins"), row.get("floors")
    seeds = row.get("eval_seeds", row.get("seeds"))
    seed_results = row.get("seed_results")
    if isinstance(seed_results, list) and seed_results:
        records = (
            (ep.get("seed"), ep.get("win"), ep.get("floor"))
            for ep in seed_results
            if isinstance(ep, dict)
        )
    elif isinstance(wins, dict) and isinstance(floors, dict):
        records = ((seed, wins[seed], floors[seed]) for seed in wins.keys() & floors.keys())
    elif all(isinstance(values, list) for values in (seeds, wins, floors)) and len(seeds) == len(wins) == len(floors):
        records = zip(seeds, wins, floors)
    else:
        episodes = object_value(row.get("per_seed"))
        records = ((seed, object_value(ep).get("win"), object_value(ep).get("floor"))
                   for seed, ep in episodes.items())
    seen, pairs = set(), {}
    for seed, win, floor in records:
        key = seed_key(seed)
        if key is None or key in seen:
            pairs.pop(key, None)
        elif isinstance(win, (bool, int, float)) and win in (0, 1) and number(floor) is not None:
            pairs[key] = bool(win), floor
        seen.add(key)
    return pairs


def seed_coop_summary(episodes):
    def flag(value):
        return bool(value) if value in (0, 1) else None

    seeds = []
    total = wins = both_alive = carry = 0
    for episode in episodes:
        seed = episode.get("seed")
        key = seed_key(seed)
        if key is None:
            continue
        data = episode | object_value(episode.get("coop"))
        win = flag(episode.get("win"))
        if win and flag(episode.get("stuck")):
            win = False
        p0, p1 = (flag(data.get(key)) for key in ("p0_alive", "p1_alive"))
        total += 1
        if win:
            wins += 1
            if p0 is not None and p1 is not None:
                both_alive += p0 and p1
                carry += p0 != p1
        if len(seeds) < COOP_SEED_LIMIT:
            if isinstance(seed, str):
                seed = seed[:120]
            elif isinstance(seed, dict):
                seed = key[:120]
            seeds.append({"seed": seed, "win": win, "floor": first_number(episode, "floor"),
                          "p0_alive": p0, "p1_alive": p1,
                          **{key: first_number(data, key) for key in ("revives", "p0_deaths", "p1_deaths")}})
    return {"total": total, "wins": wins, "both_alive_wins": both_alive, "single_survivor_wins": carry,
            "seeds": seeds} if total else None


def encounter_rates(row):
    breakdown = object_value(row.get("encounters", row.get("encounter_breakdown")))
    rates = {}
    for key in ENCOUNTERS:
        act, kind, _ = key.split("_", 2)
        nested = object_value(breakdown.get(act, breakdown.get(act.replace("act", "act_"))))
        entry = breakdown.get(f"{act}_{kind}", nested.get(kind))
        value = first_number(row, key, key.replace("act", "act_", 1), f"{act}_{kind}")
        if value is None:
            value = win_fraction(row.get(f"{act}_{kind}"))
        if value is None:
            value = win_fraction(entry)
        if value is not None:
            rates[key] = value
    for act, pair in enumerate(boss_totals(row.get("bosses")), start=1):
        if (rate := win_fraction(pair)) is not None:
            rates.setdefault(f"act{act}_boss_win_rate", rate)
    return rates


def boss_totals(bosses):
    totals = [[0, 0] for _ in range(3)]
    for name, pair in object_value(bosses).items():
        act, separator, _ = name.partition(":")
        if separator and act in ("0", "1", "2") and isinstance(pair, (list, tuple)) and len(pair) >= 2:
            wins, attempts = number(pair[0]), number(pair[1])
            if wins is not None and attempts is not None:
                total = totals[int(act)]
                total[0] += wins
                total[1] += attempts
    return totals


def win_fraction(value):
    if isinstance(value, dict):
        return first_number(value, "win_rate")
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        wins, total = number(value[0]), number(value[1])
        if wins is not None and total is not None and 0 <= wins <= total and total > 0:
            return wins / total
    return number(value)


def indexed_value(values, index):
    if isinstance(values, (list, tuple)):
        return values[index] if index < len(values) else None
    return object_value(values).get(str(index))


def percentile(sorted_values, fraction):
    rank = (len(sorted_values) - 1) * fraction
    low, high = sorted_values[math.floor(rank)], sorted_values[math.ceil(rank)]
    return low + (high - low) * (rank % 1)


def derive_train_metrics(row, values):
    def fill(key, value):
        if number(value) is not None:
            values.setdefault(key, value)

    actual_bosses = row.get("actual_bosses")
    if actual_bosses is None:
        actual_bosses = boss_totals(row.get("run_bosses"))
    for index, (monster, elite) in enumerate(zip(MONSTERS, ELITES)):
        act = index + 1
        fill(f"actual_boss_act{act}_win_rate", win_fraction(indexed_value(actual_bosses, index)))
        fill(f"boss_act{act}_win_rate", win_fraction(
            (indexed_value(row.get("boss_wins"), index), indexed_value(row.get("boss_n"), index))))
        fill(monster, win_fraction(row.get(monster)))
        fill(elite, values.get(f"{elite}_win_rate"))
    for key in ("mix_monster", "mix_elite"):
        rate = win_fraction(row.get(key))
        if rate is not None and 0 <= rate <= 1:
            fill(key, rate)

    deaths = object_value(row.get("deaths"))
    actions = object_value(row.get("actions"))
    for room in DEATH_ROOMS:
        fill(f"deaths_{room.lower()}", first_number(deaths, room))
    for screen in ACTION_SCREENS:
        fill(f"actions_{screen.lower()}", first_number(actions, screen))

    raw_deaths, raw_choices = row.get("run_deaths"), row.get("run_choices")
    if isinstance(raw_deaths, dict):
        for room in DEATH_ROOMS:
            fill(f"deaths_{room.lower()}", sum(number(count) or 0 for key, count in raw_deaths.items()
                                               if f":{room}:" in key))
    if isinstance(raw_choices, dict):
        for screen in ACTION_SCREENS:
            fill(f"actions_{screen.lower()}", sum(number(count) or 0 for key, count in raw_choices.items()
                                                  if key.startswith(f"{screen}:")))

    health = object_value(row.get("health"))
    ev = object_value(health.get("ev"))
    for key, data, label in (("grad_norm", health, "grad_norm"), ("grad_clip", health, "grad_clip_frac"),
                             ("ev_combat", ev, "combat"), ("ev_macro", ev, "macro")):
        fill(key, first_number(data, label))
    if isinstance(row.get("run_floors"), list):
        floors = sorted(floor for floor in row["run_floors"] if number(floor) is not None)
        if floors:
            fill("floor_p90", percentile(floors, 0.9))
            fill("run_floor_max", floors[-1])

    for key, count, total in (("run_rooms_coverage", row.get("run_rooms_count"), values.get("run_episodes")),
                              ("prune_teacher_coverage", values.get("prune_teacher_rows"),
                               first_number(row, "training_rows", "admitted", "fresh_steps"))):
        fill(key, win_fraction((count, total)))
    elite_runs = row.get("run_elite")
    count, potions = (number(indexed_value(elite_runs, index)) for index in (0, 1))
    if count is not None and count > 0 and potions is not None:
        fill("elite_pots", potions / count)


def derive_eval_metrics(row, values, pairs):
    seed_results = row.get("seed_results")
    episodes = [ep for ep in seed_results if isinstance(ep, dict)] if isinstance(seed_results, list) else []
    if isinstance(seed_results, list):
        values.update(runs=len(episodes), stuck=sum(ep.get("stuck") == 1 for ep in episodes))
    if episodes:
        if (coop := seed_coop_summary(episodes)) is not None:
            values["seed_coop"] = coop
        progress = [(first_number(ep, "act"), first_number(ep, "floor")) for ep in episodes]
        floors = sorted(floor for _, floor in progress if floor is not None)
        wins = [ep.get("win") for ep in episodes]
        if all(win in (0, 1) for win in wins):
            values["win_count"] = sum(wins)
            values.setdefault("win_rate", values["win_count"] / len(episodes))
        if floors:
            values.update(floor_median=median(floors), floor_p90=percentile(floors, 0.9), floor_max=floors[-1],
                          reach_act1_boss=sum(floor >= 16 for floor in floors) / len(floors),
                          reach_act2_boss=sum(floor >= 33 for floor in floors) / len(floors))
        zero_indexed = any(act == 0 or (act == 1 and floor is not None and floor >= 18) for act, floor in progress)
        if zero_indexed:
            known = [(act, floor) for act, floor in progress if act is not None or floor is not None]
            if known:
                for act, floor, key in ((1, 18, "reach_act2"), (2, 35, "reach_act3")):
                    computed = sum(
                        (a is not None and a >= act) or (f is not None and f >= floor) for a, f in known
                    ) / len(known)
                    if not values.get(key) or values[key] < computed:
                        values[key] = computed
        elif all(act is not None for act, _ in progress):
            for act in (2, 3):
                values.setdefault(f"reach_act{act}", sum(a >= act for a, _ in progress) / len(progress))
    elif not isinstance(seed_results, list):
        floors = row.get("floors")
        if isinstance(floors, dict):
            floors = list(floors.values())
        if not isinstance(floors, list) or not floors or any(number(floor) is None for floor in floors):
            floors = [floor for _, floor in pairs.values()]
        if floors:
            floors = sorted(floors)
            values.setdefault("floor_median", median(floors))
            values.setdefault("floor_p90", percentile(floors, 0.9))
            values.setdefault("floor_max", floors[-1])
            values.setdefault("runs", len(floors))
    if "runs" in values:
        values["episodes"] = values["runs"]


def event_kind(row):
    return row.get("kind", row.get("type", row.get("event")))


def valid_step(step):
    return step is not None and step >= 0 and int(step) == step


def event_payload(row):
    row = row | object_value(row.get("data")) | object_value(row.get("metrics")) | object_value(row.get("eval"))
    return object_value(row.get("curriculum")) | row


def insight_record(raw):
    if not raw:
        return None
    row = event_payload(raw)
    return {
        "version": first_number(row, "version", *ALIASES["version"]),
        "cards": row.get("cards", row.get("run_cards")),
        "relics": row.get("relics", row.get("relic")),
        "events": row.get("events"),
        "rest": row.get("rest"),
        "shop": row.get("shop"),
        "choices": row.get("choices", row.get("run_choices")),
        "encounters": row.get("encounters"),
        "bosses": row.get("bosses"),
        "deaths": row.get("deaths", row.get("run_deaths")),
        "deck_at": row.get("deck_at"),
    }


def count(value):
    value = number(value)
    return int(value) if valid_step(value) else None


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def act_counts(values):
    return [count(indexed_value(values, index)) or 0 for index in range(3)]


def insight_offers(records, field):
    totals = {}
    for row in records:
        for name, entry in object_value(row[field]).items():
            if isinstance(entry, list) and len(entry) >= 6:
                shown, picked = act_counts(entry[:3]), act_counts(entry[3:6])
                offered, chosen = sum(shown), sum(picked)
            elif isinstance(entry, dict):
                shown, picked = (act_counts(entry.get(f"acts_{key}")) for key in ("offered", "picked"))
                offered = count(entry.get("offered"))
                chosen = count(entry.get("skipped", entry.get("picked"))) if name == "_SCREEN" else count(entry.get("picked"))
                offered = sum(shown) if offered is None else offered
                chosen = sum(picked) if chosen is None else chosen
            else:
                continue
            if not 0 <= chosen <= offered or any(p > s for s, p in zip(shown, picked)):
                continue
            item = totals.setdefault(name, dict(name=name, offered=0, picked=0, acts_offered=[0] * 3, acts_picked=[0] * 3))
            item["offered"] += offered
            item["picked"] += chosen
            for index, (s, p) in enumerate(zip(shown, picked)):
                item["acts_offered"][index] += s
                item["acts_picked"][index] += p
    screen = totals.pop("_SCREEN", None)
    for item in totals.values():
        item["rate"] = ratio(item["picked"], item["offered"])
    return sorted(totals.values(), key=lambda row: (-row["offered"], row["name"])), screen


def insight_choices(records, field, prefix, aliases):
    totals = {}
    for row in records:
        choices = row[field]
        if not isinstance(choices, dict):
            choices = {key[len(prefix):]: value for key, value in object_value(row["choices"]).items()
                       if key.startswith(prefix)}
        for key, value in choices.items():
            key = key.strip().casefold().replace("-", "_").replace(" ", "_")
            key = aliases.get(key, key)
            amount = count(value.get("count") if isinstance(value, dict) else value)
            by_act = act_counts(value.get("acts") if isinstance(value, dict) else value)
            if amount is None:
                amount = sum(by_act)
            if amount and sum(by_act) <= amount:
                item = totals.setdefault(key, {"count": 0, "acts": [0] * 3})
                item["count"] += amount
                item["acts"] = [a + b for a, b in zip(item["acts"], by_act)]
    total = sum(item["count"] for item in totals.values())
    return {key: dict(item, fraction=ratio(item["count"], total)) for key, item in sorted(totals.items())}


def encounter_identity(key, entry, default_room=None):
    parts = key.split(":", 2)
    act = count(entry.get("act"))
    keyed_act = len(parts) > 1 and parts[0] in ("0", "1", "2", "act1", "act2", "act3")
    if keyed_act:
        act = act or (int(parts[0][-1]) if parts[0].startswith("act") else int(parts[0]) + 1)
        parts = parts[1:]
    keyed_room = parts[0].casefold() in {"monster", "normal", "elite", "boss"} or (
        not default_room and keyed_act and len(parts) > 1)
    room = entry.get("room", parts[0] if keyed_room else default_room)
    if isinstance(room, str):
        room = room.casefold()
        room = "monster" if room == "normal" else room
    else:
        room = default_room
    name = entry.get("name")
    if not isinstance(name, str) or not name:
        name = ":".join(parts[1:] if keyed_room and len(parts) > 1 else parts)
    act = act if act in (1, 2, 3) else None
    identity = ":".join(part for part in (f"act{act}" if act else None, room and room.title(), name) if part is not None)
    return identity, act, room, name


def encounter_samples(entries, default_room=None):
    for key, entry in object_value(entries).items():
        metadata = object_value(entry)
        if isinstance(entry, list) and len(entry) >= 2:
            wins, total = count(entry[0]), count(entry[1])
            hp_sum = number(indexed_value(entry, 2))
            hp_count = total
        else:
            wins = count(first_number(metadata, "wins", "won"))
            total = count(first_number(metadata, "total", "attempts", "n", "count"))
            hp_count = count(first_number(metadata, "hp_count", "hp_n"))
            hp_count = total if hp_count is None else hp_count
            hp_sum = first_number(metadata, "hp_delta_sum", "sum_hp_delta")
            hp_mean = first_number(metadata, "avg_hp_delta", "mean_hp_delta", "hp_delta")
            if hp_sum is None and hp_mean is not None and hp_count:
                hp_sum = number(hp_mean * hp_count)
        if wins is not None and total and wins <= total:
            yield encounter_identity(key, metadata, default_room), (wins, total, hp_sum, hp_count)


def insight_encounters(records):
    totals = {}
    for row in records:
        # Boss summary counts can repeat encounters already logged with HP data.
        samples = dict(encounter_samples(row["bosses"], "boss"))
        samples.update(encounter_samples(row["encounters"]))
        for identity, (wins, total, hp_sum, hp_count) in samples.items():
            values = totals.setdefault(identity, [0, 0, 0, 0])
            values[0] += wins
            values[1] += total
            if hp_sum is not None and hp_count:
                values[2] += hp_sum
                values[3] += hp_count
    return [dict(key=key, act=act, room=room, name=name, wins=wins, total=total,
                 win_rate=ratio(wins, total), avg_hp_delta=number(ratio(hp_sum, hp_count)))
            for (key, act, room, name), (wins, total, hp_sum, hp_count) in sorted(totals.items(), key=lambda item: item[0][0])]


def insight_deaths(records):
    totals = {}
    for row in records:
        for key, value in object_value(row["deaths"]).items():
            entry = object_value(value)
            amount = count(entry.get("count") if entry else value)
            if amount:
                identity = encounter_identity(key, entry)
                totals[identity] = totals.get(identity, 0) + amount
    total = sum(totals.values())
    return [dict(key=key, act=act, room=room, name=name, count=amount, share=ratio(amount, total))
            for (key, act, room, name), amount in sorted(totals.items(), key=lambda item: (-item[1], item[0][0]))]


def insight_deck(records):
    totals = {}
    for row in records:
        deck = row["deck_at"]
        zero_indexed = isinstance(deck, dict) and "0" in deck
        for act in (1, 2, 3):
            key = f"act{act}"
            if isinstance(deck, list):
                entry = indexed_value(deck, act - 1)
            else:
                entries = object_value(deck)
                entry = entries.get(key, entries.get(str(act - int(zero_indexed))))
            values = object_value(entry)
            samples = count(indexed_value(entry, 0) if isinstance(entry, list) else first_number(values, "count", "n"))
            if not samples:
                continue
            result = totals.setdefault(key, {"count": 0})
            result["count"] += samples
            for index, field in enumerate(("deck", "hp", "gold"), 1):
                avg = number(indexed_value(entry, index)) if isinstance(entry, list) else first_number(values, f"avg_{field}")
                summed = first_number(values, f"sum_{field}", f"{field}_sum")
                if avg is not None:
                    summed = number(avg * samples)
                if summed is not None:
                    subtotal = result.setdefault(f"avg_{field}", [0, 0])
                    subtotal[0] += summed
                    subtotal[1] += samples
    return {key: {"count": row["count"], **{field: number(ratio(*row.get(field, (0, 0))))
                                            for field in ("avg_deck", "avg_hp", "avg_gold")}}
            for key, row in sorted(totals.items())}


def aggregate_insights(name, records):
    result = dict(name=name, eval_count=len(records), latest_eval_version=records[-1]["version"] if records else None)
    for field in ("cards", "relics", "events"):
        result[field], screen = insight_offers(records, field)
        if field != "events":
            result[field] = dict(items=result[field], screen_offered=screen["offered"] if screen else 0,
                                 screen_skipped=screen["picked"] if screen else 0,
                                 acts_screen_offered=screen["acts_offered"] if screen else [0] * 3,
                                 acts_screen_skipped=screen["acts_picked"] if screen else [0] * 3)
    result["rest"] = insight_choices(records, "rest", "REST_SITE:", {"rest": "heal", "smith": "upgrade"})
    result["shop"] = insight_choices(records, "shop", "SHOP:", {
        "buy_card": "card", "buy_relic": "relic", "buy_potion": "potion", "buycard": "card",
        "buyrelic": "relic", "buypotion": "potion", "remove": "purge", "remove_card": "purge", "exit": "leave",
    })
    result.update(encounters=insight_encounters(records), deaths=insight_deaths(records), deck_at=insight_deck(records))
    return result


def media_url(value):
    if not isinstance(value, str):
        return None
    value = value.strip()
    if "\\" in value or any(ord(char) < 32 or ord(char) == 127 for char in value):
        return None
    if value.startswith("/") and not value.startswith("//"):
        return value
    if value.lower().startswith(("https://", "http://")):
        try:
            if urlsplit(value).hostname:
                return value
        except ValueError:
            pass
    return None


def media_id(group, name):
    name = name.strip().casefold()
    if group == "encounters":
        name = re.sub(r"^(?:(?:act[1-3]|[0-2]):)?(?:(?:monster|normal|elite|boss):)?", "", name)
        name = name.removeprefix("encounter.")
    return name


def media_text(entry, *fields):
    return {field: entry[field] for field in fields
            if isinstance(entry.get(field), str) and entry[field].strip()}


def load_media_catalog(path):
    if path is None:
        return {}
    catalog = {}
    source = read_object(Path(path))
    for group in ("cards", "relics", "encounters", "events"):
        entries = {}
        for name, raw in object_value(source.get(group)).items():
            raw = object_value(raw)
            entry = media_text(raw, "name", "meta", "desc")
            for field in ("image", "preview") if group == "cards" else ("image",):
                if url := media_url(raw.get(field)):
                    entry[field] = url
            if group == "encounters" and isinstance(raw.get("images"), list):
                images = [url for value in raw["images"] if (url := media_url(value))]
                if images:
                    entry["images"] = images
            if group == "events":
                options = {key.casefold(): media_text(object_value(option), "name", "desc")
                           for key, option in object_value(raw.get("options")).items()}
                if options:
                    entry["options"] = options
            if entry:
                entries[media_id(group, name)] = entry
        if entries:
            catalog[group] = entries
    return catalog


def event_media(events, key):
    event_id, pages, page = key.partition(".pages.")
    event = events.get(event_id, {})
    options = event.get("options", {})
    option = options.get(key)
    if option is None and pages:
        _, suffix, option_id = page.rpartition(".options.")
        if suffix:
            option = options.get(option_id)
    if option is None:
        event = events.get(key, event)
        option = {}
    resolved = {
        "event_name": event.get("name"), "option_name": option.get("name"),
        "image": event.get("image"), "desc": option.get("desc") or event.get("desc"), "meta": event.get("meta"),
    }
    return {field: value for field, value in resolved.items() if value is not None}


def insight_media(arms, catalog):
    media = {}
    for group, entries in catalog.items():
        found = {}
        for arm in arms:
            if group in ("cards", "relics"):
                rows = arm[group]["items"]
            elif group == "encounters":
                rows = (*arm[group], *arm["deaths"])
            else:
                rows = arm[group]
            for row in rows:
                raw = row["name"]
                if raw not in found:
                    key = media_id(group, raw)
                    found[raw] = event_media(entries, key) if group == "events" else entries.get(key)
        matched = {key: entry for key, entry in found.items() if entry}
        if matched:
            media[group] = matched
    return media


def normalize_event(row, source):
    if not row:
        return None
    kind = event_kind(row)
    if source in EXPORT_STREAMS.values():
        kind = source.removesuffix(".jsonl")
    elif kind in ("decision", "checkpoint"):
        return None
    row = event_payload(row)
    if kind is None and isinstance(row.get("seed_results"), list):
        kind = "eval"
    values = {}
    for key in ("step", "target_steps", *SERIES_FIELDS):
        value = first_number(row, key, *ALIASES.get(key, ()))
        if key in ("progress", "mix_monster", "mix_elite") and value is not None and not 0 <= value <= 1:
            continue
        if value is not None:
            values[key] = value
    if values.get("coop_episodes", 0) > 0 or row.get("coop_both_alive_win_rate") is not None:
        values["is_coop"] = True
    if (event_time := timestamp(row)) is not None:
        values["time"] = event_time
    step = values.pop("step", None)
    if kind == "hardware":
        hardware = hardware_summary(row)
        readings = row | object_value(row.get("hardware"))
        for key in HARDWARE_FIELDS:
            reading = first_number(readings, key)
            if reading is not None:
                values[key] = reading
        if hardware is not None or values.keys() & set(HARDWARE_FIELDS):
            values["hardware"] = hardware
            for key, field_name, aggregate in GPU_AGGREGATES:
                samples = [v for device in (hardware or {}).get("gpus", []) if (v := device.get(field_name)) is not None]
                if samples and key not in values:
                    values[key] = aggregate(samples)
            return kind, int(step) if valid_step(step) else None, values
        return None
    values.update(encounter_rates(row))
    if kind != "eval":
        derive_train_metrics(row, values)
        if any(key.startswith("t_prefetch_") and number(value) is not None for key, value in row.items()):
            values["has_prefetch_timing"] = True
    if "local_steps" not in values:
        admitted = values.get("admitted")
        remote = values.get("remote_used")
        if remote is not None and admitted is not None and 0 <= remote <= admitted:
            values["local_steps"] = admitted - remote
    if "sps" not in values:
        accepted = first_number(row, "accepted_rows")
        phases = [values.get(key) for key in PHASES]
        if accepted is not None and all(v is not None and v >= 0 for v in phases) and sum(phases) > 0:
            values["sps"] = number(accepted / sum(phases))
    pairs = paired_episodes(row)
    if pairs:
        values["pairs"] = pairs
    if kind == "eval":
        derive_eval_metrics(row, values, pairs)
    for key in ("mode", "weights", "seed_set"):
        if isinstance(row.get(key), str):
            values[key] = row[key]
    for field_name, raw_name in (("win_rate", "wins"), ("floor_mean", "floors")):
        raw = row.get(raw_name)
        if isinstance(raw, dict):
            raw = list(raw.values())
        if isinstance(raw, list) and raw and all(number(v) is not None or (
            field_name == "win_rate" and isinstance(v, bool)
        ) for v in raw):
            values.setdefault(field_name, sum(raw) / len(raw))
        elif pairs:
            index = int(field_name == "floor_mean")
            values.setdefault(field_name, sum(pair[index] for pair in pairs.values()) / len(pairs))
    if kind == "eval":
        bosses = object_value(row.get("bosses"))
        values["bosses"] = {
            name: {"wins": pair[0], "attempts": pair[1], "win_rate": win_fraction(pair)}
            for name, pair in bosses.items()
            if isinstance(pair, (tuple, list)) and win_fraction(pair) is not None
        }
    if step is None and kind == "eval" and values.get("version") == 0:
        step = 0
    if valid_step(step):
        return kind, int(step), values
    if kind == "eval" and valid_step(values.get("version")):
        return kind, None, values
    return None


def hardware_summary(row):
    row = row | object_value(row.get("hardware"))
    gpus = row.get("gpus", row.get("gpu"))
    if isinstance(gpus, dict):
        gpus = [gpus] if any(not isinstance(v, dict) for v in gpus.values()) else [
            {"id": key} | gpu for key, gpu in gpus.items()
        ]
    if not isinstance(gpus, list):
        gpus = [row] if any(key.startswith(("gpu_mem_", "vram_")) for key in row) else []
    devices = []
    for index, gpu in enumerate(gpus):
        if not isinstance(gpu, dict):
            continue
        name = gpu.get("name", gpu.get("id", gpu.get("index", index)))
        def memory(kind):
            mb = first_number(gpu, f"vram_{kind}_mb", f"memory_{kind}_mb", f"mem_{kind}_mb", f"gpu_mem_{kind}_mb")
            mib = first_number(gpu, f"vram_{kind}_mib", f"memory_{kind}_mib", f"mem_{kind}_mib", f"memory.{kind}")
            return mb if mb is not None else (mib * 1.048576 if mib is not None else None)

        device = {
            "name": str(name),
            "util_pct": first_number(gpu, "util_pct", "gpu_util_pct", "gpu_util", "utilization_gpu",
                                     "utilization", "util", "utilization.gpu"),
            "vram_used_mb": memory("used"),
            "vram_total_mb": memory("total"),
        }
        for key, aliases in (("index", ("index", "id")), ("power_w", ("power_w", "power_draw", "power.draw")),
                             ("temp_c", ("temp_c", "temperature", "temperature_gpu", "temperature.gpu"))):
            value = first_number(gpu, *aliases)
            if value is not None:
                device[key] = value
        if "index" not in device and str(gpu.get("index", gpu.get("id", ""))).isdigit():
            device["index"] = int(gpu.get("index", gpu.get("id")))
        devices.append(device)
    cpu = row | object_value(row.get("cpu"))
    load = cpu.get("cpu_load", cpu.get("load_average", cpu.get("loadavg", cpu.get("load"))))
    if isinstance(load, list):
        load = load[0] if load else None
    load = number(load)
    cpu_pct = first_number(cpu, "cpu_util_pct", "cpu_pct", "cpu_percent", "util_pct")
    return {"gpus": devices, "cpu_load": load, "cpu_util_pct": cpu_pct} if devices or load is not None or cpu_pct is not None else None


def mean(values):
    return sum(values) / len(values)


GPU_AGGREGATES = (("gpu_util", "util_pct", mean), ("mem_used_gb", "vram_used_mb", lambda samples: sum(samples) / 1024),
                  ("power_w", "power_w", sum), ("temp_c", "temp_c", max))


def gpu_breakdown(values):
    return [{"index": gpu.get("index", index), "name": gpu["name"], "util": gpu.get("util_pct"),
             "mem_used_mb": gpu.get("vram_used_mb"), "mem_total_mb": gpu.get("vram_total_mb"),
             "power_w": gpu.get("power_w"), "temp_c": gpu.get("temp_c")}
            for index, gpu in enumerate((values.get("hardware") or {}).get("gpus", []))]


def configured_devices(config):
    for key in ("device_list", "devices"):
        _, devices = config_value(config, key)
        if isinstance(devices, str):
            devices = [device.strip() for device in devices.split(",") if device.strip()]
        if isinstance(devices, list) and devices:
            return devices
    return []


def derive_overlap(values, enabled):
    ppo = values.get("t_ppo")
    if ppo is None or ppo < 0:
        return
    hidden = values.get("overlap_hidden_s")
    ratio = values.get("overlap_efficiency")
    exposed = values.get("overlap_exposed_s")
    interval, collect = number(values.get("dt_version")), values.get("t_collect")
    if hidden is not None and 0 <= hidden <= ppo:
        pass
    elif ratio is not None and 0 <= ratio <= 1:
        hidden = ppo * ratio
    elif exposed is not None and 0 <= exposed <= ppo:
        hidden = ppo - exposed
    elif enabled is False:
        hidden = 0
    elif enabled is True and not values.get("has_prefetch_timing") and ppo > 0 and interval is not None and collect is not None:
        overhead = (values.get("t_prep") or 0) + (values.get("t_checkpoint") or 0)
        hidden = min(ppo, max(0.0, interval - collect - overhead))
    else:
        return
    values.update(overlap_hidden_s=hidden, overlap_exposed_s=max(0.0, ppo - hidden))
    if ppo > 0:
        values["overlap_efficiency"] = hidden / ppo


def enrich_training(records, start, num_gpus, overlap_enabled):
    previous, previous_step = {}, None
    for step, values in records:
        if num_gpus and "sps" in values:
            values["sps_per_gpu"] = values["sps"] / num_gpus
        # A sample can span several versions after a logging gap or run restart.
        old_version, new_version = previous.get("version"), values.get("version")
        adjacent = old_version is None or new_version is None or new_version == old_version + 1
        if adjacent and "dt_version" not in values:
            for key in ("elapsed_seconds", "time"):
                before, after = previous.get(key), values.get(key)
                if before is not None and after is not None and after > before:
                    values["dt_version"] = after - before
                    break
        if adjacent and previous_step is not None and step > previous_step:
            values.setdefault("admitted", step - previous_step)
        admitted, stale = values.get("admitted"), values.get("stale_steps")
        if admitted is not None and admitted >= 0 and stale is not None and stale >= 0 and admitted + stale > 0:
            values.setdefault("stale_frac", stale / (admitted + stale))
        derive_overlap(values, overlap_enabled)
        if "elapsed_seconds" not in values and start is not None and "time" in values:
            inferred_elapsed = values["time"] - start
        else:
            inferred_elapsed = None
        previous, previous_step = values.copy(), step
        if inferred_elapsed is not None and inferred_elapsed >= 0:
            values["elapsed_seconds"] = inferred_elapsed


def hardware_duty(records):
    """Time-weighted utilization over sampled intervals, excluding telemetry gaps."""
    by_time = {row["time"]: row for _, row in records if "time" in row}
    ordered = sorted(by_time.items())
    intervals = [(later - earlier, row) for (earlier, row), (later, _) in zip(ordered, ordered[1:])]
    max_gap = 3 * median(dt for dt, _ in intervals) if intervals else 0
    totals = {}
    for dt, row in intervals:
        if dt > max_gap:
            continue
        readings = {gpu["index"]: gpu["util"] for gpu in gpu_breakdown(row)}
        readings[None] = row.get("gpu_util")
        for index, util in readings.items():
            if util is None:
                continue
            values = totals.setdefault(index, [0, 0, 0])
            values[0] += dt
            values[1] += dt * util
            if util < 20:
                values[2] += dt
    return [{"index": index, "sampled_seconds": dt, "mean_util_pct": integral / dt, "low_util_pct": 100 * low / dt}
            for index, (dt, integral, low) in totals.items()]


def stat_mtime(path):
    try:
        return path.stat().st_mtime
    except OSError:
        return 0


def regular_size(path):
    try:
        info = path.lstat()
        return info.st_size if stat.S_ISREG(info.st_mode) else None
    except OSError:
        return None


def checkpoint_entries(path):
    folder = path / "checkpoints"
    try:
        children = sorted(folder.iterdir()) if not folder.is_symlink() else []
    except OSError:
        children = []
    for child in children:
        if child.name.startswith(".") or child.is_symlink():
            continue
        if child.is_dir():
            yield child, "directory"
        elif child.suffix in {".pt", ".pth", ".ckpt", ".safetensors"} and regular_size(child) is not None:
            yield child, "file"
    for child in sorted(path.glob("*-step-*.pt")):
        if regular_size(child) is not None:
            yield child, "file"


def checkpoint_detail(root, entry, kind):
    files = []
    if kind == "directory":
        for directory, subdirs, names in os.walk(entry, followlinks=False):
            subdirs.sort()
            for name in sorted(names):
                path = Path(directory) / name
                size = regular_size(path)
                if size is not None:
                    files.append({"path": str(path.relative_to(entry)), "size_bytes": size})
    size = sum(file["size_bytes"] for file in files) if kind == "directory" else regular_size(entry)
    return {"path": str(entry.relative_to(root)), "kind": kind, "size_bytes": size, "files": files}


def same_config(a, b):
    # JSON types matter (e.g. true versus 1), and nested object order does not.
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def config_value(config, key):
    if key in config:
        return True, config[key]
    values = []
    for child in config.values():
        if isinstance(child, dict):
            found, value = config_value(child, key)
            if found:
                values.append(value)
    if values and all(same_config(value, values[0]) for value in values):
        return True, values[0]
    return False, None


def config_row(key, a, b, *, nested=False):
    if nested:
        has_a, value_a = config_value(a, key)
        has_b, value_b = config_value(b, key)
    else:
        has_a, has_b = key in a, key in b
        value_a, value_b = a.get(key), b.get(key)
    equal = has_a and has_b and same_config(value_a, value_b)
    return {"key": key, "a": value_a, "b": value_b, "a_present": has_a, "b_present": has_b,
            "equal": equal if has_a or has_b else None}


def config_diff(a, b, prefix=""):
    for key in sorted(a.keys() | b.keys()):
        row = config_row(key, a, b)
        row["key"] = prefix + key
        if isinstance(row["a"], dict) and isinstance(row["b"], dict) and (row["a"] or row["b"]):
            yield from config_diff(row["a"], row["b"], row["key"] + ".")
        else:
            yield row


def eta(step, target, sps):
    if step is None or target is None:
        return None
    if step >= target:
        return 0
    return number((target - step) / sps) if sps is not None and sps > 0 else None


def activity(status, step, target, mtime, now):
    state = str(status.get("status", status.get("state", status.get("phase", "")))).lower()
    if state in {"idle", "completed", "finished", "done", "failed", "stopped", "paused", "cancelled", "canceled", "error"}:
        return "Idle"
    if state in {"starting", "initializing", "queued", "pending"}:
        return "Starting"
    if step is not None and target is not None and step >= target and state != "running":
        return "Idle"
    if mtime and now - mtime > IDLE_AFTER_SECONDS:
        return "Idle"
    if state in {"running", "training", "active", "evaluating"} or (step is not None and step > 0):
        return "Running"
    return "Starting"


def exact_mcnemar(a_only, b_only):
    n, k = a_only + b_only, min(a_only, b_only)
    if k == n // 2:
        return 1.0
    log_probability = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2)
    term = tail = 1.0
    for i in range(k, 0, -1):
        term *= i / (n - i + 1)
        tail += term
    return min(1.0, math.exp(log_probability + math.log(2 * tail)))


@lru_cache(maxsize=64)
def bootstrap_interval(a_only, b_only, matched):
    """Resample matched win differences. Only their three counts affect the CI."""
    rng = Random(29)
    counts = (a_only, matched - a_only - b_only, b_only)
    draws = []
    # A multinomial draw via two binomial draws is equivalent to sampling pairs.
    if hasattr(rng, "binomialvariate") and a_only + b_only:
        for _ in range(4000):
            discordant = rng.binomialvariate(matched, (a_only + b_only) / matched)
            b_wins = rng.binomialvariate(discordant, b_only / (a_only + b_only))
            draws.append((2 * b_wins - discordant) / matched)
    elif a_only + b_only:
        for _ in range(4000):
            draws.append(sum(rng.choices((-1, 0, 1), weights=counts, k=matched)) / matched)
    else:
        return (0.0, 0.0)
    draws.sort()
    bounds = []
    for q in (0.025, 0.975):
        position = q * (len(draws) - 1)
        index = int(position)
        bounds.append(draws[index] + (position - index) * (draws[index + 1] - draws[index]))
    return tuple(bounds)


def comparison(first, second):
    a_name, a_step, a_pairs, a_mode, a_weights = first
    b_name, b_step, b_pairs, b_mode, b_weights = second
    if any(a and b and a != b for a, b in ((a_mode, b_mode), (a_weights, b_weights))):
        return None
    shared = a_pairs.keys() & b_pairs.keys()
    if not shared:
        return None
    cells = {(True, False): 0, (False, True): 0, (True, True): 0, (False, False): 0}
    outcomes = {(True, False): "a_only", (False, True): "b_only", (True, True): "both_win", (False, False): "both_lose"}
    rows = []
    for seed in sorted(shared, key=lambda key: str(json.loads(key))):
        a_win, a_floor = a_pairs[seed]
        b_win, b_floor = b_pairs[seed]
        cells[a_win, b_win] += 1
        rows.append({"seed": json.loads(seed), "a_win": a_win, "a_floor": a_floor, "b_win": b_win, "b_floor": b_floor,
                     "delta_floor": b_floor - a_floor, "outcome": outcomes[a_win, b_win]})
    a_only, b_only, both_win, both_lose = cells.values()
    n = len(shared)
    return {
        "arm_a": a_name, "arm_b": b_name, "eval_step_a": a_step, "eval_step_b": b_step,
        "matched_seeds": n, "a_win_rate": (a_only + both_win) / n, "b_win_rate": (b_only + both_win) / n,
        "a_only": a_only, "b_only": b_only, "both_win": both_win, "both_lose": both_lose,
        "win_rate_diff": (b_only - a_only) / n, "win_rate_ci_95": bootstrap_interval(a_only, b_only, n),
        "mcnemar_p_value": exact_mcnemar(a_only, b_only),
        "per_seed_comparison": rows,
    }


def downsample(points, limit):
    """Keep endpoints and bucket extrema, including short-lived latency spikes."""
    if len(points) <= limit:
        return points
    if limit == 1:
        return points[-1:]
    if limit == 2:
        return [points[0], points[-1]]
    buckets = (limit - 2) // 2
    if not buckets:
        return [points[0], points[len(points) // 2], points[-1]]
    result = [points[0]]
    size = len(points) - 2
    for bucket in range(buckets):
        start, end = 1 + bucket * size // buckets, 1 + (bucket + 1) * size // buckets
        indices = range(start, end)
        low = min(indices, key=lambda index: points[index][1])
        high = max(indices, key=lambda index: points[index][1])
        result.extend(points[index] for index in sorted({low, high}))
    return result + [points[-1]]


def eval_order(item):
    (step, version), _ = item
    return step if step is not None else -1, version if version is not None else -1


class ArmRun:
    def __init__(self, name, path):
        self.name, self.path = name, path
        self.logs = {source: GrowingLog() for source in LOGS}
        self.insight_log = GrowingLog()
        self.signature = None
        self.training, self.evaluations = {}, {}
        self.latest_train_fields = {}
        self.series = {}
        self.chart_series = {}
        self.latest_step = self.latest_eval_step = self.latest_training_step = None
        self.median_sps = None
        self.logged_target = None
        self.hardware = {}
        self.duty = []
        self.devices = []
        self.num_gpus = None
        self.model_shape = {}
        self.configured_target = None
        self.is_coop = False

    def insights(self, window):
        records = self.insight_log.read(self.path / "eval.jsonl", insight_record)
        return aggregate_insights(self.name, records[-window:] if window else records)

    def refresh(self):
        log_signature = tuple(file_version(self.path / source) for source in LOGS)
        config_path, manifest_path = (self.path / name for name in ("config.json", "run.json"))
        signature = log_signature, file_version(config_path), file_version(manifest_path)
        if signature != self.signature:
            config = read_object(config_path) or object_value(read_object(manifest_path).get("config"))
            self.devices = configured_devices(config)
            _, model = config_value(config, "model")
            self.model_shape = {key: value for key in ("d_model", "n_layers", "n_heads", "max_tokens")
                                if (value := first_number(object_value(model), key)) is not None}
            self.configured_target = next((value for key in ("target_steps", "total_steps")
                                           if (value := number(config_value(config, key)[1])) is not None and value > 0), None)
            eval_config = object_value(config.get("evaluation"))
            _, overlap_enabled = config_value(config, "overlap_collect")
            training, evaluations = {}, {}
            hardware = []
            for source in LOGS:
                log = self.logs[source]
                for kind, step, values in log.read(self.path / source, partial(normalize_event, source=source)):
                    if kind == "hardware":
                        hardware.append((step, values))
                        continue
                    fields = set(values)
                    eval_signals = fields & {"win_rate", "floor_mean", "reach_act2", "reach_act3", "pairs"}
                    if kind == "eval" or (kind is None and eval_signals):
                        key = step, values.get("version")
                        if kind == "eval":
                            evaluations[key] = {}
                        evaluations.setdefault(key, {}).update({
                            k: v for k, v in values.items()
                            if k in EVAL_FIELDS or k in (*AXIS_FIELDS, "elapsed_seconds", "pairs", "mode", "weights",
                                                       "seed_set", "episodes", "win_count", "bosses", "is_coop", "seed_coop")
                        })
                    train_signals = fields & (TRAIN_KEYS - SHARED_FIELDS if eval_signals else TRAIN_KEYS)
                    if kind in {"metrics", "train", "training"} or kind is None and train_signals:
                        train_values = {k: v for k, v in values.items()
                                        if k in (*TRAIN_FIELDS, *EVAL_FIELDS, *AXIS_FIELDS, *HARDWARE_FIELDS,
                                                 "target_steps", "has_prefetch_timing", "is_coop")}
                        training.setdefault(step, {}).update(train_values)
            versioned_steps = {step for step, version in evaluations if version is not None}
            self.training = training
            self.evaluations = sorted(
                ((key, row) for key, row in evaluations.items() if key[1] is not None or key[0] not in versioned_steps),
                key=eval_order,
            )
            for _, values in self.evaluations:
                for key in ("weights", "mode", "seed_set"):
                    if isinstance(eval_config.get(key), str):
                        values.setdefault(key, eval_config[key])
            self.latest_train_fields = {}
            self.latest_training_step = max(training, default=None)
            self.latest_eval_step = self.evaluations[-1][0][0] if self.evaluations else None
            latest_train = training.get(self.latest_training_step, {})
            latest_eval = self.evaluations[-1][1] if self.evaluations else {}
            self.is_coop = bool(
                (number(config_value(config, "players")[1]) or 0) > 1
                or (first_number(object_value(config.get("binary")), "players") or 0) > 1
                or latest_train.get("is_coop") or latest_eval.get("is_coop")
                or any(tag in self.name.casefold() for tag in ("coop", "2p"))
            )
            eval_steps = {step for (step, _), _ in self.evaluations if step is not None}
            self.latest_step = max(training.keys() | eval_steps, default=None)
            history = {key: {} for key in SERIES_FIELDS}
            chart = {"train": {}, "eval": {}, "hardware": {}}
            train_rows = sorted(training.items())
            eval_rows = [(step, values) for (step, _), values in self.evaluations]
            sources = (("train", train_rows), ("eval", eval_rows), ("hardware", hardware))
            times = [values["time"] for _, records in sources for _, values in records if "time" in values]
            start = next((values["time"] - values["elapsed_seconds"] for _, values in train_rows
                          if "time" in values and "elapsed_seconds" in values), min(times, default=None))
            self.num_gpus = (sum(str(device).split(":")[0].lower() not in {"cpu", "mps"} for device in self.devices)
                             if self.devices else next((count for _, row in reversed(hardware)
                                                        if (count := len(gpu_breakdown(row)))), None))
            enrich_training(train_rows, start, self.num_gpus, overlap_enabled)
            non_ema = False
            ema_chart = {}
            for stream, records in sources:
                for step, values in records:
                    if stream == "train":
                        self.latest_train_fields.update({key: values[key] for key in values.keys() & TRAIN_KEYS})
                    elapsed = values.get("elapsed_seconds")
                    if elapsed is None and start is not None and values.get("time", -math.inf) >= start:
                        elapsed = values["time"] - start
                    if elapsed is None and stream == "eval":
                        elapsed = training.get(step, {}).get("elapsed_seconds")
                    coordinates = (values.get("version"), elapsed / 3600 if elapsed is not None else None)
                    if stream == "hardware":
                        for gpu in gpu_breakdown(values):
                            for key, field_name in (("gpu_util", "util"), ("mem_used_gb", "mem_used_mb"),
                                                    ("power_w", "power_w"), ("temp_c", "temp_c")):
                                reading = gpu[field_name]
                                if reading is not None:
                                    if key == "mem_used_gb":
                                        reading /= 1024
                                    chart[stream].setdefault(f"gpu.{gpu['index']}.{key}", []).append(
                                        (step, reading, *coordinates))
                    ema = stream == "eval" and str(values.get("weights", "ema")).casefold() == "ema"
                    non_ema |= stream == "eval" and not ema
                    for key in values.keys() & history.keys():
                        if step is not None and (stream != "train" or key in TRAIN_KEYS or key in ENCOUNTERS
                                                 or key not in EVAL_FIELDS):
                            history[key][step] = values[key]
                        point = (step, values[key], *coordinates)
                        chart[stream].setdefault(key, []).append(point)
                        if ema:
                            ema_chart.setdefault(key, []).append(point)
            if non_ema:
                chart["eval_ema"] = ema_chart
            self.series = {key: sorted(values.items()) for key, values in history.items()}
            self.chart_series = chart
            sps_values = [value for value in history["sps"].values() if value > 0]
            self.median_sps = median(sps_values) if sps_values else None
            target_steps = max((step for step, values in training.items() if values.get("target_steps", 0) > 0), default=None)
            self.logged_target = training.get(target_steps, {}).get("target_steps")
            self.hardware = hardware[-1][1] if hardware else {}
            self.duty = hardware_duty(hardware)
            self.signature = signature

    def overview(self, now):
        self.refresh()
        status_path = self.path / "status.json"
        status, manifest = read_object(status_path), read_object(self.path / "run.json")
        status = object_value(status.get("progress")) | object_value(status.get("training")) | status
        train = self.training.get(self.latest_training_step, {})
        evaluation = self.evaluations[-1][1] if self.evaluations else {}
        status_step = first_number(status, "step", *ALIASES["step"])
        step = max((v for v in (self.latest_step, status_step) if v is not None and v >= 0 and int(v) == v), default=None)
        if step is not None:
            step = int(step)
        latest = train if self.latest_training_step is not None and self.latest_training_step == self.latest_step else evaluation
        coordinates = {key: latest.get(key) for key in AXIS_FIELDS}
        if valid_step(status_step) and status_step == step:
            for key, value in (("version", first_number(status, "version", *ALIASES["version"])),
                               ("time", timestamp(status))):
                if value is not None:
                    coordinates[key] = value
        targets = (first_number(status, "target_steps", "total_target_steps", "max_steps", "steps_target"),
                   self.logged_target, first_number(manifest, "target_steps", "steps"), self.configured_target)
        target = next((v for v in targets if v is not None and v > 0), None)
        fields = {key: train.get(key) for key in TRAIN_FIELDS}
        for key in TRAIN_FIELDS:
            if fields[key] is None:
                current = first_number(status, key, *ALIASES.get(key, ()))
                if key in {"dt_version", "overlap_hidden_s", "overlap_efficiency", "overlap_exposed_s"}:
                    fields[key] = current if status_step == self.latest_training_step else None
                else:
                    fields[key] = self.latest_train_fields.get(key) if current is None else current
        sps = fields["sps"]
        if sps is None and self.series["sps"]:
            sps = self.series["sps"][-1][1]
        if self.num_gpus and sps is not None:
            fields["sps_per_gpu"] = sps / self.num_gpus
        mid = self.median_sps
        if mid is None:
            mid = first_number(status, "median_sps")
        entries = list(checkpoint_entries(self.path))
        directory_count = sum(kind == "directory" for _, kind in entries)
        mtime = max((stat_mtime(status_path), *(version[3] / 1e9 for version in self.signature[0][:-1] if version)))
        training_time = train.get("time")
        # Some writers use elapsed seconds instead of epoch seconds. Only an epoch
        # timestamp can establish that training stalled while status still updates.
        training_mtime = training_time if training_time is not None and 1e9 <= training_time <= now else mtime
        stale = self.latest_training_step is not None and now - training_mtime > IDLE_AFTER_SECONDS
        eval_fields = {key: evaluation.get(key, fields.get(key) if key in SHARED_FIELDS else train.get(key)
                                           if key in ENCOUNTERS else None) for key in EVAL_FIELDS if key not in COOP_FIELDS}
        eval_fields.update({key: evaluation.get(key) for key in COOP_FIELDS})
        return {
            "name": self.name, "is_coop": self.is_coop, "step": step, "target_steps": target,
            "progress_pct": min(100, 100 * step / target) if step is not None and target else None,
            **fields, **coordinates, "sps": sps, "median_sps": mid,
            "num_gpus": self.num_gpus, "devices": self.devices, "model_shape": self.model_shape,
            "eta_seconds": eta(step, target, sps), "eta_0_5b_seconds": eta(step, MILESTONES[0], sps),
            "eta_1_0b_seconds": eta(step, MILESTONES[1], sps),
            "eta_4_0b_seconds": eta(step, MILESTONES[2], sps),
            **eval_fields,
            **{f"train_{key}": fields[key] for key in SHARED_FIELDS},
            "train_step": self.latest_training_step, "train_version": train.get("version"),
            "eval_step": self.latest_eval_step, "eval_version": evaluation.get("version"),
            "latest_eval_seed_coop": evaluation.get("seed_coop") if self.is_coop else None,
            "eval_history": [{"step": key[0], **{field: value for field, value in row.items()
                                                if field not in {"pairs", "bosses", "is_coop", "seed_coop"}}}
                             for key, row in reversed(self.evaluations)],
            "bosses": evaluation.get("bosses", {}),
            "status": activity(status, step, target, training_mtime, now), "last_activity_at": mtime or None,
            "activity_stale": stale,
            "recorded_state": status.get("state", status.get("status")),
            "checkpoint_count": len(entries), "checkpoint_directory_count": directory_count,
            "hardware": self.hardware.get("hardware"),
            "gpus": gpu_breakdown(self.hardware), "gpu_duty": self.duty,
            **{key: self.hardware.get(key, train.get(key)) for key in HARDWARE_FIELDS},
        }

    def pair_input(self, version=None, step=None):
        match = next(((s, row) for (s, v), row in reversed(self.evaluations)
                      if (version is None or version == v) and (step is None or step == s)), None)
        if match is None:
            return self.name, None, {}, None, None
        s, row = match
        return self.name, s, row.get("pairs", {}), row.get("mode"), row.get("weights")

    def detail(self, stream, version, step):
        for filename in (EXPORT_STREAMS[stream], "telemetry.jsonl", "events.jsonl"):
            match = None
            try:
                path = self.path / filename
                if regular_size(path) is None:
                    continue
                with path.open("rb") as source:
                    for line in source:
                        raw = decode_object(line)
                        kind = event_kind(raw)
                        if not raw or (filename != EXPORT_STREAMS[stream] and kind != stream
                                       and not (stream == "metrics" and kind in ("train", "training"))):
                            continue
                        row = event_payload(raw)
                        row_step = first_number(row, "step", *ALIASES["step"])
                        row_version = first_number(row, "version", *ALIASES["version"])
                        if row_step is None and stream == "eval" and row_version == 0:
                            row_step = 0
                        if (version is None or row_version == version) and (step is None or step == row_step):
                            match = raw
            except OSError:
                continue
            if match is not None:
                return match
        return None

    def run_metadata(self):
        config_path = self.path / "config.json"
        manifest = read_object(self.path / "run.json")
        if config_path.is_file():
            return read_object(config_path), "config.json", manifest
        return object_value(manifest.get("config")) or manifest, "run.json" if manifest else None, manifest

    def run_details(self):
        config, source, _ = self.run_metadata()
        checkpoints = [checkpoint_detail(self.path, entry, kind) for entry, kind in checkpoint_entries(self.path)]
        raw_files = {}
        for filename in (*LOGS, "status.json", "config.json", "run.json"):
            size = regular_size(self.path / filename)
            if size is not None:
                raw_files[filename] = size
        return {"name": self.name, "config": config, "config_source": source,
                "checkpoint_count": len(checkpoints), "checkpoints": checkpoints, "raw_files": raw_files}


class DashboardState:
    def __init__(self, experiment_dir, arms=(), title=TITLE, catalog_media=None, provenance_path=None):
        self.root, self.explicit_arms, self.title = Path(experiment_dir), tuple(arms), title
        self.catalog_media = load_media_catalog(catalog_media)
        self.provenance_path = Path(provenance_path) if provenance_path is not None else None
        self.runs = {}
        self.lock = Lock()

    def discover(self):
        if self.explicit_arms:
            entries = [(name, Path(path)) for name, path in self.explicit_arms]
        elif any((self.root / name).exists() for name in RUN_FILES if name != "config.json"):
            entries = [(self.root.name or "Run", self.root)]
        else:
            try:
                entries = [(p.name, p) for p in self.root.iterdir() if p.is_dir() and (
                    p.name.lower().startswith(("arm_", "arm-")) or any((p / name).exists() for name in RUN_FILES)
                )]
            except OSError:
                entries = []
            entries.sort(key=lambda item: item[0].casefold())
            if not entries:
                entries = [(self.root.name or "Run", self.root)]
        self.runs = {(name, path): self.runs.get((name, path)) or ArmRun(name, path) for name, path in entries}
        return list(self.runs.values())

    def api(self, path, query):
        if path == "/api/health":
            return {"ok": True}
        if path == "/api/detail":
            index = query_int(query, "arm", required=True)
            stream = query.get("stream", [""])[0]
            version, step = (query_int(query, key) for key in ("version", "step"))
            if stream not in {"metrics", "eval"} or (version is None and step is None):
                raise QueryError("Specify stream=metrics or stream=eval and a version or step")
            with self.lock:
                arms = self.discover()
            return arms[index].detail(stream, version, step) if index < len(arms) else None
        if path not in {"/api/overview", "/api/series", "/api/runs", "/api/paired", "/api/insights", "/api/provenance"}:
            return None
        if path == "/api/runs":
            with self.lock:
                arms = self.discover()
            return self.runs_payload(arms)
        with self.lock:
            arms = self.discover()
            if path == "/api/provenance":
                return self.provenance_payload(arms)
            if path == "/api/insights":
                window = query_int(query, "window")
                window = 5 if window is None else window
                results = [arm.insights(window) for arm in arms]
                return {"window": window, "arms": results, "media": insight_media(results, self.catalog_media)}
            if path == "/api/overview":
                now = time.time()
                summaries = [arm.overview(now) for arm in arms]
                paired = comparison(arms[0].pair_input(), arms[1].pair_input()) if len(arms) >= 2 else None
                return {"title": self.title, "updated_at": now, "arms": summaries, "comparison": paired,
                        "provenance": self.provenance_payload(arms)}
            if path == "/api/paired":
                selections = [(query_int(query, f"arm_{side}", required=True),
                               query_int(query, f"version_{side}"), query_int(query, f"step_{side}")) for side in ("a", "b")]
                if any(index >= len(arms) for index, _, _ in selections):
                    return None
                pairs = []
                for index, version, step in selections:
                    arms[index].refresh()
                    pairs.append(arms[index].pair_input(version, step))
                paired = comparison(*pairs)
                if paired is not None:
                    rows = paired["per_seed_comparison"]
                    paired["floor_mean_diff"] = mean([row["delta_floor"] for row in rows])
                return {"comparison": paired}
            try:
                limit = max(1, min(5000, int(query.get("max_points", ["400"])[0])))
            except ValueError:
                raise QueryError("max_points must be an integer") from None
            for arm in arms:
                arm.refresh()
            return {"max_points": limit, "arms": [{"name": arm.name, "is_coop": arm.is_coop, "series": {
                key: downsample(points, limit) for key, points in arm.series.items()
            }, "chart_series": {
                stream: {key: downsample(points, limit) for key, points in fields.items()}
                for stream, fields in arm.chart_series.items()
            }} for arm in arms], "chart_point_fields": ["step", "value", "version", "elapsed_hours"]}

    def provenance_payload(self, arms):
        sections = ("code_repositories", "hyperparameters", "jobs", "reproduction_commands", "changelog", "notes")
        archive = {key: [] for key in sections}
        if self.provenance_path is not None:
            try:
                supplied = json.loads(self.provenance_path.read_bytes(),
                                      parse_float=lambda value: number(float(value)), parse_constant=lambda _: None)
                if isinstance(supplied, dict):
                    return supplied
            except (OSError, ValueError, RecursionError):
                pass
            archive["notes"].append("The supplied provenance file could not be read as a JSON object. Showing run records.")
        for arm in arms:
            config, source, manifest = arm.run_metadata()
            recorded = object_value(manifest.get("provenance")) | object_value(config.get("provenance"))
            if config:
                settings = {key: value for key, value in config.items() if key != "provenance"}
                archive["hyperparameters"].append({"name": arm.name, "config": settings, "source": source})
            for key in sections:
                if key == "hyperparameters":
                    continue
                entries = recorded.get(key)
                if isinstance(entries, list):
                    archive[key].extend({"run": arm.name, **entry} if key in ("jobs", "reproduction_commands")
                                        and isinstance(entry, dict) else entry for entry in entries)
        return archive

    @staticmethod
    def runs_payload(arms):
        details = [arm.run_details() for arm in arms]
        a, b = (details[i]["config"] if i < len(details) else {} for i in (0, 1))
        diff = list(config_diff(a, b))
        diff.sort(key=lambda row: row["equal"] is True)
        batch = [config_row(key, a, b, nested=True) for key in BATCH_FIELDS]
        return {"arms": details, "config_diff": diff, "batch_parity": batch}

    def export_sources(self, arm_name, stream):
        with self.lock:
            arms = self.discover()
        arm = next((run for run in arms if run.name == arm_name), None)
        if arm is None and arm_name.isascii() and arm_name.isdecimal() and len(arm_name) <= len(str(len(arms))):
            index = int(arm_name)
            arm = arms[index] if index < len(arms) else None
        if arm is None:
            return None
        path = arm.path / EXPORT_STREAMS[stream]
        if regular_size(path) is not None:
            return [path], False
        native = [arm.path / name for name in LOGS[:2] if regular_size(arm.path / name) is not None]
        return (native, True) if native else None


Dashboard = DashboardState


STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    **dict.fromkeys(("/provenance", "/provenance.html", "/settings"), ("provenance.html", "text/html; charset=utf-8")),
}


class QueryError(ValueError):
    pass


def query_int(query, key, *, required=False):
    if key not in query and not required:
        return None
    value = query.get(key, [""])[0]
    if not value.isascii() or not value.isdecimal() or len(value) > 18:
        raise QueryError(f"{key} must be a non-negative integer")
    return int(value)


class DashboardHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, dashboard, **kwargs):
        self.dashboard = dashboard
        super().__init__(*args, **kwargs)

    def reply(self, status, content_type, body, *, cache_control="no-store"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_control)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' https: http:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        request = urlsplit(self.path)
        if request.path in ("/coop", "/coop/"):
            body = (b'<!doctype html><html lang="en"><meta charset="utf-8"><title>Co-op 2P</title>'
                    b'<meta http-equiv="refresh" content="0; url=/#coop"><a href="/#coop">Co-op 2P</a></html>')
            self.reply(HTTPStatus.OK, "text/html; charset=utf-8", body, cache_control="no-cache")
            return
        if request.path in STATIC_FILES:
            filename, content_type = STATIC_FILES[request.path]
            body = (Path(__file__).resolve().parent / "static" / filename).read_bytes()
            self.reply(HTTPStatus.OK, content_type, body,
                       cache_control="no-cache" if filename == "provenance.html" else "no-store")
            return
        query = parse_qs(request.query, keep_blank_values=True)
        if request.path == "/api/export":
            self.export(query)
            return
        status = HTTPStatus.OK
        try:
            payload = self.dashboard.api(request.path, query)
        except QueryError as error:
            status, payload = HTTPStatus.BAD_REQUEST, {"error": str(error)}
        if payload is None:
            status, payload = HTTPStatus.NOT_FOUND, {"error": "Not found"}
        self.reply(status, "application/json; charset=utf-8", json.dumps(payload, allow_nan=False).encode())

    def export(self, query):
        stream = query.get("stream", [""])[0]
        arm = query.get("arm", [""])[0]
        if not arm or stream not in EXPORT_STREAMS:
            self.reply(HTTPStatus.BAD_REQUEST, "application/json", b'{"error":"Specify arm and metrics, eval, or hardware"}')
            return
        sources = self.dashboard.export_sources(arm, stream)
        if sources is None:
            self.reply(HTTPStatus.NOT_FOUND, "application/json", b'{"error":"Run or log not found"}')
            return
        paths, mixed = sources
        try:
            if mixed:
                self.close_connection = True
                self.export_headers(stream)
                for path in paths:
                    with path.open("rb") as source:
                        remaining = os.fstat(source.fileno()).st_size
                        while remaining > 0 and (line := source.readline(remaining)):
                            remaining -= len(line)
                            if not line.endswith(b"\n"):
                                break
                            kind = event_kind(decode_object(line))
                            if kind == stream or stream == "metrics" and kind in ("train", "training"):
                                self.wfile.write(line)
            else:
                with paths[0].open("rb") as source:
                    remaining = os.fstat(source.fileno()).st_size
                    self.export_headers(stream, remaining)
                    while remaining > 0 and (chunk := source.read(min(remaining, 64 * 1024))):
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
        except OSError:
            self.close_connection = True

    def export_headers(self, stream, size=None):
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Content-Disposition", f'attachment; filename="{EXPORT_STREAMS[stream]}"')
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if size is not None:
            self.send_header("Content-Length", str(size))
        self.end_headers()

    def log_request(self, code="-", size="-"):
        if isinstance(code, int) and code >= 400:
            super().log_request(code, size)


def make_server(dashboard, host="127.0.0.1", port=8765):
    return ThreadingHTTPServer((host, port), partial(DashboardHandler, dashboard=dashboard))


def create_server(experiment_dir, arms=(), title=TITLE, host="127.0.0.1", port=8765, catalog_media=None,
                  provenance_path=None):
    dashboard = DashboardState(experiment_dir, arms, title, catalog_media=catalog_media, provenance_path=provenance_path)
    return make_server(dashboard, host, port)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", required=True, type=Path, help="Run directory or parent of arm directories")
    parser.add_argument("--arm", action="append", default=[], metavar="NAME=PATH",
                        help="Repeat once per run. Relative paths are under experiment-dir.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--title", default=TITLE)
    parser.add_argument("--catalog-media", type=Path, help="Optional JSON media catalog for Insights")
    parser.add_argument("--provenance", type=Path, help="Optional experiment provenance JSON file")
    args = parser.parse_args(argv)
    arms = {}
    for spec in args.arm:
        name, separator, path = spec.partition("=")
        if not separator or not name.strip() or not path.strip() or name.strip() in arms:
            parser.error("--arm requires a unique NAME=PATH")
        arms[name.strip()] = args.experiment_dir / Path(path)
    with create_server(args.experiment_dir, arms.items(), args.title, args.host, args.port,
                       catalog_media=args.catalog_media, provenance_path=args.provenance) as server:
        print(f"{args.title} · http://{args.host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
