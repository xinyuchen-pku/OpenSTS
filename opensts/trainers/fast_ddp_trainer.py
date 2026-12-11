"""Train a compact STS2 policy with versioned rollouts and masked PPO."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from hashlib import file_digest
import json
from math import ceil, cos, isfinite, pi
import multiprocessing as mp
import os
import selectors
import shutil
import signal
import struct
from pathlib import Path
from time import monotonic, time
from uuid import uuid4

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel

from ..algos.muon import PartitionedOptimizer
from ..env.backends.sts2_csharp import STS2BinaryConfig, STS2PipelinedVecEnv, STS2Runtime
from ..env.shm_ring import OBS_FIELDS, ROLLOUT_TOKEN, RolloutShmRing, observation_fields, pack_observation
from ..models.ema import ExponentialMovingAverage
from ..models.sts2_entity_transformer import (STS2EntityTransformer, STS2ModelConfig, load_content_table_file,
                                             load_pretrained_weights)
from .gpu_policy_server import GPUInferenceServer
from .sts2_curriculum import GameCatalog, validate_boss_act_probs
from .sts2_rollout import (ACTOR_GAE_OPTIONS, COOP_TOTALS_WIDTH, ActorSettings, COLLECT, CPUInference, INFER, MODE_RUN,
                           RECOVER, ROOM_IDS, STOP, RolloutActor, add_coop_episode, coop_metrics, fight_spans,
                           local_worker, reset_request, rollout_advantages, status_of)

COMPILE_MODES = ("default", "reduce-overhead", "max-autotune-no-cudagraphs")
REMOTE_INFERENCE_MODES = ("auto", "cpu", "gpu")
LR_SCHEDULES = ("constant", "cosine")
_STANDARD_MAX_FLOOR = 51
_UNSET = object()
_PRESET = {
    # (compact default, reproduction default); explicitly supplied values always win.
    "shaped_rewards": (False, True), "run_fraction": (1.0, 0.5), "ent_coef_macro": (None, 0.05),
    "muon_lr": (0.014, 0.0006), "muon_momentum": (0.9, 0.95), "muon_nesterov": (False, True),
    "opt_warmup": (0, 50), "target_kl": (0.02, 0.03), "gamma": (0.99, 1.0),
    "fh_loss_coef": (0.0, 0.1), "max_episode_steps": (10000, 6000), "loop_cut": (False, True),
    "two_clock_gae": (False, True), "combat_fight_boot": (False, True), "combat_fight_boot_map": (False, True),
    "combat_fight_center": (False, True), "split_adv_norm": (False, True),
}
_ACTION_DECISIONS = {"CARD_REWARD": 3, "SHOP": 8, "EVENT": 6, "REST_SITE": 7}
_PRACTICE_GROUPS = tuple(f"{slot}_{room}" for slot in ("act1", "act2", "act3", "mix")
                         for room in ("monster", "elite"))
# Reserved compact header word. The local collector fills a copy so policy
# inference, bootstrap, replay and the learner all see the same episode mode.
_MODE_WORD = 14
_ACTOR_REPORT_BYTES = 4096
_EMPTY_COOP_TOTALS = (0.0,) * COOP_TOTALS_WIDTH


def _catalog_file(value):
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        if path.is_file():
            return str(path)
        raise ValueError(f"STS2 catalog does not exist: {path}")
    if (path / "catalog.json").is_file():
        return str(path / "catalog.json")
    versions = sorted(p for p in path.glob("*/catalog.json") if p.is_file())
    if len(versions) == 1:
        return str(versions[0])
    raise ValueError(f"Expected one STS2 catalog under {path}; pass --catalog-path to select a catalog.json")


@dataclass(frozen=True, slots=True)
class FastSTS2Config:
    run_dir: str
    actors: int = 2
    envs_per_actor: int = 4
    devices: str = "cpu"
    batch_steps: int = 4096
    minibatch: int = 256
    grad_accum: int = 1
    epochs: int = 3
    total_steps: int = 1_048_576
    gamma: float = _UNSET
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    target_kl: float = _UNSET
    max_grad_norm: float = 1.0
    adam_lr: float = 3e-4
    muon_lr: float = _UNSET
    ema_decay: float = 0.999
    compile: bool = False
    compile_mode: str = "default"
    async_collect: bool = True
    overlap_collect: bool = False
    coalesce_ms: float = 1.5
    bf16: bool = True
    seed: int = 7
    action_seed: int | None = None
    eval_every_s: float = 300.0
    eval_seeds: tuple[str, ...] | str = ()
    eval_runs: int = 48
    eval_envs: int = 4
    max_episode_steps: int = _UNSET
    failure_restart_frac: float = 0.0
    failure_pool_size: int = 512
    boss_loss_power: float = 1.5
    worker_timeout: float = 180.0
    remote_bind: str = "127.0.0.1"
    remote_port: int = 0
    remote_token_file: str | None = None
    remote_actors: int = 1
    model: STS2ModelConfig = _UNSET
    binary: STS2BinaryConfig = field(default_factory=STS2BinaryConfig)
    remote_inference: str = "auto"
    resume: str | None = None
    reproduction: bool = False
    catalog_path: str | None = None
    run_fraction: float = _UNSET
    shaped_rewards: bool = _UNSET
    ent_coef_macro: float | None = _UNSET
    muon_momentum: float = _UNSET
    muon_nesterov: bool = _UNSET
    opt_warmup: int = _UNSET
    fh_loss_coef: float = _UNSET
    max_steps_combat: int = 600
    loop_cut: bool = _UNSET
    stall_turns: int = 6
    boss_fraction: float = 0.2
    act1_fraction: float = 0.08
    act2_fraction: float = 0.47
    act3_fraction: float = 0.10
    mix_fraction: float = 0.15
    act1_elite_share: float = 0.5
    act2_elite_share: float = 0.574
    act3_elite_share: float = 0.4
    mix_elite_share: float = 0.4
    boss_real_share: float = 0.75
    act_start_pool: int = 200
    clip_high: float | None = None
    lr_schedule: str = "constant"
    lr_min_ratio: float = 0.1
    minibatch_kl_guard: bool = False
    second_boss_share: float = 0.0
    boss_act_probs: tuple[float, float, float] = (0.3, 0.45, 0.25)
    adaptive_curriculum: bool = False
    macro_lam: float = 0.95
    two_clock_gae: bool = _UNSET
    combat_fight_boot: bool = _UNSET
    combat_fight_boot_map: bool = _UNSET
    combat_fight_center: bool = _UNSET
    split_adv_norm: bool = _UNSET
    init_from: str | None = None
    content_table_path: str | None = None

    def __post_init__(self):
        if type(self.reproduction) is not bool:
            raise ValueError("reproduction must be boolean")
        for name, defaults in _PRESET.items():
            if getattr(self, name) is _UNSET:
                object.__setattr__(self, name, defaults[self.reproduction])
        if self.model is _UNSET:
            compact = STS2ModelConfig()
            object.__setattr__(self, "model", STS2ModelConfig.reproduction(
                max_tokens=compact.max_tokens, max_actions=compact.max_actions) if self.reproduction else compact)
        if self.catalog_path is not None:
            object.__setattr__(self, "catalog_path", _catalog_file(self.catalog_path))
        positive = (self.actors, self.envs_per_actor, self.batch_steps, self.minibatch, self.epochs, self.total_steps,
                    self.failure_pool_size, self.eval_envs, self.max_episode_steps, self.remote_actors, self.grad_accum,
                    self.max_steps_combat, self.stall_turns, self.act_start_pool)
        if any(type(value) is not int or value < 1 for value in positive):
            raise ValueError("STS2 actor counts, step budgets, and dimensions must be positive integers")
        if not self.run_dir:
            raise ValueError("An STS2 run directory is required")
        devices = len(self.device_list)
        if self.batch_steps % devices:
            raise ValueError("Global batch_steps must be divisible by the number of devices")
        if self.minibatch % (devices * self.grad_accum):
            raise ValueError("Global minibatch must be divisible by the number of devices times grad_accum")
        if self.compile_mode not in COMPILE_MODES:
            raise ValueError(f"Invalid STS2 compile mode: {self.compile_mode}")
        if self.remote_inference not in REMOTE_INFERENCE_MODES:
            raise ValueError(f"Invalid STS2 remote inference mode: {self.remote_inference}")
        if self.lr_schedule not in LR_SCHEDULES:
            raise ValueError("lr_schedule must be constant or cosine")
        if not isfinite(self.lr_min_ratio) or not 0 < self.lr_min_ratio <= 1:
            raise ValueError("lr_min_ratio must be finite and in (0, 1]")
        if not 0 <= self.second_boss_share <= 1:
            raise ValueError("second_boss_share must be in [0, 1]")
        object.__setattr__(self, "boss_act_probs", validate_boss_act_probs(self.boss_act_probs))
        fractions = (self.failure_restart_frac, self.gamma, self.gae_lambda, self.run_fraction, self.boss_fraction,
                     self.act1_fraction, self.act2_fraction, self.act3_fraction, self.mix_fraction,
                     self.act1_elite_share, self.act2_elite_share, self.act3_elite_share, self.mix_elite_share,
                     self.boss_real_share)
        if any(not 0 <= v <= 1 for v in fractions):
            raise ValueError("STS2 curriculum fractions, restart fraction, gamma, and GAE lambda must be in [0, 1]")
        if type(self.macro_lam) not in (int, float) or not 0 <= self.macro_lam <= 1:
            raise ValueError("STS2 macro_lam must be finite and in [0, 1]")
        if not 0 <= self.muon_momentum < 1 or type(self.opt_warmup) is not int or self.opt_warmup < 0:
            raise ValueError("Invalid STS2 Muon momentum or optimizer warmup")
        if not isfinite(self.fh_loss_coef) or self.fh_loss_coef < 0 or (
                self.fh_loss_coef and self.model.future_head and self.model.fh_dims != 5):
            raise ValueError("STS2 future loss needs a nonnegative finite coefficient and five prediction dimensions")
        if not 0 <= self.ema_decay < 1:
            raise ValueError("EMA decay must be in [0, 1)")
        if any(not isfinite(v) or v < 0 for v in (self.eval_every_s, self.boss_loss_power, self.target_kl,
                                                  self.value_coef, self.entropy_coef, self.coalesce_ms,
                                                  self.ent_coef_macro or 0)) or self.boss_loss_power > 100:
            raise ValueError("Invalid STS2 evaluation, PPO, or failure weighting setting")
        if any(not isfinite(v) or v <= 0 for v in (self.clip_ratio, self.max_grad_norm, self.adam_lr,
                                                  self.muon_lr, self.worker_timeout)):
            raise ValueError("STS2 PPO parameters and worker timeout must be positive and finite")
        if self.clip_high is not None and (type(self.clip_high) not in (int, float) or not 0 < self.clip_high < 10.0):
            raise ValueError("STS2 clip_high must be finite and in (0, 10)")
        if type(self.eval_runs) is not int or self.eval_runs < 0 or type(self.remote_port) is not int or not 0 <= self.remote_port <= 65535:
            raise ValueError("Invalid STS2 evaluation count or remote port")
        if self.remote_port and self.remote_port + devices - 1 > 65535:
            raise ValueError("STS2 remote port range exceeds 65535")
        if self.remote_port and not self.remote_token_file:
            raise ValueError("--remote-token-file is required when enabling remote STS2 collection")
        if self.seeds and (len(set(self.seeds)) != len(self.seeds) or any(not isinstance(s, str) or not s for s in self.seeds)):
            raise ValueError("Evaluation seeds must be distinct, nonempty strings")
        if any(type(seed) is not int or not 0 <= seed < 2**63 for seed in
               (self.seed, self.action_seed if self.action_seed is not None else self.seed)):
            raise ValueError("STS2 scenario and action seeds must be nonnegative 63-bit integers")
        if any(type(getattr(self, key)) is not bool for key in
               ("compile", "bf16", "async_collect", "overlap_collect", "shaped_rewards", "muon_nesterov", "loop_cut",
                "minibatch_kl_guard", "adaptive_curriculum", "two_clock_gae", "combat_fight_boot",
                "combat_fight_boot_map", "combat_fight_center", "split_adv_norm")):
            raise ValueError("STS2 on/off settings must be boolean")

    @property
    def device_list(self):
        if self.devices == "cpu":
            return ("cpu",)
        parts = self.devices.split(",")
        if any(not part.isascii() or not part.isdecimal() for part in parts) or len(set(map(int, parts))) != len(parts):
            raise ValueError("Devices must be cpu or a comma-separated list of distinct CUDA indices")
        return tuple(f"cuda:{int(part)}" for part in parts)

    @property
    def seeds(self):
        if self.eval_seeds:
            return tuple(seed.strip() for seed in self.eval_seeds.split(",")) if isinstance(self.eval_seeds, str) else tuple(self.eval_seeds)
        return tuple(f"EVAL{i:03d}" for i in range(self.eval_runs))

    @property
    def actor_binary(self):
        if self.run_fraction < 1.0 or self.failure_restart_frac > 0 or self.adaptive_curriculum:
            return replace(self.binary, snapshots=True, allow_checkpoints=True)
        return self.binary

    @property
    def curriculum_enabled(self):
        return self.run_fraction < 1.0 or self.shaped_rewards or self.catalog_path is not None or self.adaptive_curriculum

    @property
    def actor_reports(self):
        return self.curriculum_enabled or self.failure_restart_frac > 0 or self.loop_cut or self.model.reference_features

    @property
    def center_fight_ends(self):
        return self.combat_fight_center and self.combat_fight_boot and self.combat_fight_boot_map

    @property
    def remote_actors_per_rank(self):
        world = len(self.device_list)
        return (self.remote_actors + world - 1) // world

    def resolved_remote_inference(self, device):
        return "gpu" if self.remote_inference == "gpu" or (self.remote_inference == "auto" and device.type == "cuda") else "cpu"

    def actor_settings(self, identity, pool_slot=None):
        base_action = self.action_seed if self.action_seed is not None else self.seed + 1_000_003
        world = len(self.device_list)
        seats = self.actors * world + (self.remote_actors_per_rank * world if self.remote_port else 0)
        width, remainder = divmod(self.failure_pool_size, seats)
        pool_size = width + ((identity if pool_slot is None else pool_slot) < remainder)
        curriculum = {key: getattr(self, key) for key in (
            "shaped_rewards", "catalog_path", "run_fraction", "boss_fraction", "boss_real_share",
            "act1_fraction", "act2_fraction", "act3_fraction", "mix_fraction", "act1_elite_share",
            "act2_elite_share", "act3_elite_share", "mix_elite_share", "act_start_pool", "loop_cut",
            "stall_turns", "max_steps_combat", "second_boss_share", "boss_act_probs", "adaptive_curriculum",
            *ACTOR_GAE_OPTIONS)}
        # Without practice lanes, keep the compact path's failure-retry lanes available.
        return ActorSettings(
            self.envs_per_actor, self.seed + 1009 * identity, (base_action + identity) % 2**63,
            self.failure_restart_frac, pool_size, self.boss_loss_power, self.max_episode_steps, self.worker_timeout,
            self.async_collect, self.gamma, self.gae_lambda, **curriculum,
            failure_restart_frac=self.failure_restart_frac if self.curriculum_enabled else 0.0,
            failure_pool_size=pool_size, future_horizon=(12 if self.reproduction else 8)
            if self.model.future_head and self.fh_loss_coef else 0,
        )


def masked_ppo_loss(output, actions, logp, advantage, returns, valid, config, value_targets=None, *,
                    combat=None, fh_valid=None, fh_target=None, fh_scale=None):
    """Return sums so DDP can normalize a padded final batch by its global row count."""
    distribution = output.logits.log_softmax(-1)
    new_logp = distribution.gather(1, actions[:, None]).squeeze(1)
    log_ratio = new_logp - logp
    ratio = log_ratio.exp()
    upper = config.clip_ratio if config.clip_high is None else config.clip_high
    low, high = 1.0 - config.clip_ratio, 1.0 + upper
    policy = -torch.minimum(ratio * advantage, ratio.clamp(low, high) * advantage)
    split_value = output.value_macro is not None and combat is not None
    split_entropy = config.ent_coef_macro is not None
    future = output.fh_pred is not None and config.fh_loss_coef > 0 and fh_valid is not None
    if output.value_logits is None:
        values = (torch.where(combat, output.value, output.value_macro) if split_value else output.value)
        value = (values - returns).square() * (1.0 if split_value else 0.5)
    else:
        value = -(value_targets * output.value_logits.log_softmax(-1)).sum(-1)
    entropy = -(distribution.exp() * distribution).sum(-1)
    clip = ((ratio < low) | (ratio > high)).float()
    core = (policy, value, entropy, (ratio - 1) - log_ratio, clip)
    if combat is None or not (split_value or split_entropy or future):
        metrics = torch.stack(core).masked_fill(~valid, 0).sum(-1)
        return metrics[0] + config.value_coef * metrics[1] - config.entropy_coef * metrics[2], metrics.detach()

    macro = valid & ~combat
    value_macro = value.masked_fill(~macro, 0) if split_value else torch.zeros_like(value)
    entropy_macro = entropy.masked_fill(~macro, 0)
    combat_value = value.masked_fill(macro, 0) if split_value else value
    combat_entropy = entropy.masked_fill(macro, 0) if split_entropy else entropy
    label = valid & combat & fh_valid if future else torch.zeros_like(valid)
    if future:
        pred = output.fh_pred.gather(1, actions[:, None, None].expand(-1, 1, 5)).squeeze(1).float()
        # Keep padded/missing targets out of both the forward and backward computations.
        target = fh_target.float().masked_fill(~label[:, None], 0)
        fh = (pred[:, :3] - target[:, :3]).square().mean(-1)
        fh = fh + torch.nn.functional.binary_cross_entropy_with_logits(
            pred[:, 3:], target[:, 3:], reduction="none").mean(-1)
        fh = fh.masked_fill(~label, 0)
    else:
        fh = torch.zeros_like(value)
    metrics = torch.stack((policy, combat_value, combat_entropy, *core[3:], value_macro, entropy_macro,
                           macro, fh, label)).masked_fill(~valid, 0).sum(-1)
    loss = metrics[0] + config.value_coef * (metrics[1] + metrics[5]) - config.entropy_coef * metrics[2]
    if split_entropy:
        loss = loss - config.ent_coef_macro * metrics[6]
    if future:
        if fh_scale is None:
            fh_scale = valid.sum() / label.sum().clamp_min(1)
        loss = loss + config.fh_loss_coef * metrics[8] * fh_scale
    return loss, metrics.detach()


def _atomic(path, write, *, immutable=False):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        if immutable:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary.exists():
            temporary.unlink()


def archive_checkpoint(directory, version, state):
    checkpoints = directory / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    path = checkpoints / f"ckpt-v{version:06d}.pt"
    _atomic(path, lambda stream: torch.save(state, stream), immutable=True)
    latest = directory / "latest.pt"
    if latest.is_file() and not latest.is_symlink():
        # Older or imported runs can have a full checkpoint at latest.pt.
        os.link(latest, checkpoints / f"latest-before-v{version:06d}.pt")
    temporary = directory / f".latest-{uuid4().hex}"
    try:
        temporary.symlink_to(path.relative_to(directory))
        temporary.replace(latest)
    finally:
        if temporary.is_symlink():
            temporary.unlink()
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return path


def _checkpoint_snapshot(state):
    tensors = torch.utils._pytree.tree_leaves(state)
    cpu_copies = {id(tensor): tensor.detach().to(device="cpu", copy=True)
                  for tensor in tensors if isinstance(tensor, torch.Tensor)}
    return deepcopy(state, cpu_copies)


def _archive_training_checkpoint(directory, version, state, row, status):
    checkpoint = archive_checkpoint(directory, version, state)
    append_json(directory / "metrics.jsonl", row)
    status.update(row, checkpoint=checkpoint.name)
    write_json(directory / "status.json", status)
    print(f"STS2 version {version}: {row['total_steps']}/{status['target_steps']} steps, "
          f"{row['optimizer_steps']} optimizer updates, {row['sps']:.1f} steps/s", flush=True)


def write_json(path, row, *, immutable=False):
    payload = json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
    _atomic(path, lambda stream: stream.write(payload.encode()), immutable=immutable)


def append_json(path, row):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


class RolloutStagingCache:
    """Reuse host buffers after the preceding PPO update has read its results."""

    def __init__(self, capacity, device):
        self.capacity = capacity
        self.pin_memory = device.type == "cuda"
        self.buffers = {}

    def stage(self, field, tensors, *, pad_row=False):
        count = sum(len(tensor) for tensor in tensors)
        if count > self.capacity:
            raise ValueError("STS2 rollout exceeds staging capacity")
        if field not in self.buffers:
            self.buffers[field] = torch.empty((self.capacity + 1, *tensors[0].shape[1:]),
                                              dtype=tensors[0].dtype, pin_memory=self.pin_memory)
        staging = self.buffers[field]
        start = 0
        for tensor in tensors:
            staging[start:start + len(tensor)].copy_(tensor)
            start += len(tensor)
        if pad_row:
            staging[count].zero_()
        return staging[:count + pad_row]


def _tensor_batch(rollouts, field, device, staging=None, *, pad_row=False):
    tensors = [torch.from_numpy(rows[field]) for rows in rollouts]
    if not tensors:
        raise ValueError("No STS2 rollout batches were supplied")
    if staging is not None:
        return staging.stage(field, tensors, pad_row=pad_row).to(device, non_blocking=True)
    values = (tensors[0] if len(tensors) == 1 else torch.cat(tensors)).to(device)
    if pad_row:
        values = torch.cat((values, values.new_zeros((1, *values.shape[1:]))))
    return values


def _global_sum(value):
    if dist.is_initialized():
        dist.all_reduce(value)
    return value


def _fight_center_rows(rows, discount):
    """Index complete combat spans and precompute their per-row decay."""
    order = np.argsort(rows["lane_id"], kind="stable")
    start, last, _ = fight_spans(rows, order, at_map=True)
    act = rows["header"][order[last], 6]
    valid = (act >= 0) & (act < 3)
    start, last, act = start[valid], last[valid], act[valid]
    lengths = last - start + 1
    offsets = lengths.cumsum() - lengths
    step = np.arange(lengths.sum()) - np.repeat(offsets, lengths)
    distance = np.repeat(lengths - 1, lengths) - step
    powers = np.power(discount, np.arange(lengths.max(initial=0), dtype=np.float64)).astype(np.float32)
    return order[last], act, order[np.repeat(start, lengths) + step], np.repeat(act, lengths), powers[distance]


def fight_end_center(advantage, returns, rollouts, discount, *, staging=None):
    ends, acts, indices, row_acts, weights = [], [], [], [], []
    offset = 0
    for rows in rollouts:
        spans = rows.get("_fight_center")
        if spans is None:
            spans = _fight_center_rows(rows, discount)
        last, act, positions, row_act, decay = spans
        ends.append(last + offset)
        acts.append(act)
        indices.append(positions + offset)
        row_acts.append(row_act)
        weights.append(decay)
        offset += len(rows["advantage"])

    def on_device(name, parts):
        if staging is not None:
            buffer = staging.stage(name, [torch.from_numpy(part) for part in parts])
            return buffer.to(advantage.device, non_blocking=True)
        return torch.from_numpy(np.concatenate(parts)).to(advantage.device)

    last, act = on_device("fight_last", ends), on_device("fight_act", acts)
    end_advantage = advantage[last]
    by_act = act == torch.arange(3, device=advantage.device)[:, None]
    sums = torch.where(by_act, end_advantage, 0).sum(dim=1)
    sums, counts = _global_sum(torch.stack((sums, by_act.sum(dim=1)))).unbind()
    mean = torch.where(counts >= 32, sums / counts.clamp_min(1), 0)
    positions = on_device("fight_row", indices)
    adjustment = -mean[on_device("fight_row_act", row_acts)] * on_device("fight_decay", weights)
    advantage.index_add_(0, positions, adjustment)
    returns.index_add_(0, positions, adjustment)


def _normalize_advantages(advantage, combat=None):
    if combat is None:
        moments = _global_sum(torch.stack((advantage.sum(), advantage.square().sum(),
                                           advantage.new_tensor(len(advantage)))))
        sums, squares, counts = moments.unbind()
    else:
        # Accumulate the two groups directly so a large group's moments cannot
        # erase the variance of a smaller group through subtraction.
        groups = torch.stack((~combat, combat))
        values = torch.where(groups, advantage.double(), 0)
        sums, squares, counts = _global_sum(torch.stack((values.sum(1), values.square().sum(1),
                                                        groups.sum(1)))).unbind()
    divisor = counts.clamp_min(1)
    mean = sums / divisor
    std = (squares / divisor - mean.square()).clamp_min(0).sqrt().clamp_min(1e-8)
    if combat is None:
        advantage.sub_(mean).div_(std)
    else:
        row_mean = torch.where(combat, mean[1], mean[0])
        row_std = torch.where(combat, std[1], std[0])
        advantage.copy_((advantage - row_mean) / row_std)
    return counts.sum()


def _minibatch_counts(total, width, world):
    base, extra = divmod(total, world)
    # The learner apportions one more transition to each of the first extra ranks.
    return [min(width, max(0, base - start)) * world + (extra if 0 <= base - start < width else 0)
            for start in range(0, base + bool(extra), width)]


def _cosine_lr_scale(config, version):
    if config.opt_warmup and version <= config.opt_warmup:
        return 0.1 + 0.9 * version / config.opt_warmup
    total_updates = max(1, ceil(config.total_steps / config.batch_steps))
    if version >= total_updates:
        return config.lr_min_ratio
    progress = (version - config.opt_warmup) / (total_updates - config.opt_warmup)
    return config.lr_min_ratio + (1 - config.lr_min_ratio) * (1 + cos(pi * progress)) / 2


def ppo_update(model, learner, optimizer, ema, rollouts, config, device, world, bf16, *, staging=None, total=None,
               version=1):
    lr_scale = 1
    if config.lr_schedule == "cosine":
        lr_scale = _cosine_lr_scale(config, version)
        optimizer.set_lr_scale(lr_scale)
    guard = config.minibatch_kl_guard and config.target_kl > 0
    fields = (*OBS_FIELDS, "action", "logp", "advantage", "returns", "value", "combat")
    future = model.config.future_head and config.fh_loss_coef > 0
    rich = model.config.dual_value_heads or config.ent_coef_macro is not None or future
    if future:
        fields += ("fh_valid", "fh_target")
    # The last row is a valid model input with action zero, excluded from PPO.
    data = {name: _tensor_batch(rollouts, name, device, staging, pad_row=True) for name in fields}
    advantage = data["advantage"][:-1]
    count = len(advantage)
    if config.center_fight_ends:
        fight_end_center(advantage, data["returns"][:-1], rollouts, config.gamma * config.gae_lambda, staging=staging)
    global_count = _normalize_advantages(advantage, data["combat"][:-1] if config.split_adv_norm else None)
    if total is None:
        total = count if world == 1 else int(global_count.item())
    width = config.minibatch // world
    micro = width // config.grad_accum
    distributed = isinstance(learner, DistributedDataParallel)
    batch_counts = _minibatch_counts(total, width, world)
    rounds = len(batch_counts)
    summary = torch.zeros(10 if rich else 5, device=device)
    finite = torch.ones((), device=device, dtype=torch.bool)
    samples = 0
    steps = 0
    grad_norms = []
    for epochs in range(1, config.epochs + 1):
        epoch_metrics = torch.zeros_like(summary)
        epoch_kl = 0.0
        epoch_samples = 0
        stop = False
        indices = torch.randperm(count, device=device)
        indices = torch.cat((indices, torch.full((rounds * width - count,), count, device=device, dtype=torch.long)))
        if future:
            labels = data["fh_valid"] & data["combat"]
            label_counts = _global_sum(labels[indices].view(rounds, width).sum(1, dtype=torch.float32))
            fh_denominators = label_counts.clamp_min(1).unbind()
        else:
            fh_denominators = (None,) * rounds
        for batch, global_count, fh_denominator in zip(indices.split(width), batch_counts, fh_denominators, strict=True):
            optimizer.zero_grad()
            mb_metrics = torch.zeros_like(summary) if guard else epoch_metrics
            for index, rows in enumerate(batch.split(micro), 1):
                sync = learner.no_sync() if distributed and index < config.grad_accum else nullcontext()
                autocast = torch.autocast("cuda", dtype=torch.bfloat16) if bf16 else nullcontext()
                with sync:
                    with autocast:
                        output = learner(*(data[field][rows] for field in OBS_FIELDS))
                    returns = data["returns"][rows]
                    targets = model.value_targets(returns) if model.config.value_bins else None
                    auxiliary = dict(fh_valid=data["fh_valid"][rows], fh_target=data["fh_target"][rows],
                                     fh_scale=global_count / fh_denominator) if future else {}
                    loss, metrics = masked_ppo_loss(output, data["action"][rows].long(), data["logp"][rows],
                                                    data["advantage"][rows], returns, rows != count, config, targets,
                                                    combat=data["combat"][rows] if rich else None, **auxiliary)
                    (loss * world / global_count).backward()
                mb_metrics += metrics
            if guard:
                # Backward has finished on every rank. The forward KL measures
                # the current policy drift, before this minibatch can change it.
                mb_kl = _global_sum(mb_metrics[3].clone()).item()
                epoch_kl += mb_kl
                epoch_samples += global_count
                epoch_metrics += mb_metrics
                if not isfinite(mb_kl):
                    optimizer.zero_grad()
                    raise RuntimeError("Non-finite STS2 minibatch KL during PPO update")
                # Allow the first step even if its rollout came from a stale policy.
                if steps and (mb_kl / global_count > 1.5 * config.target_kl
                              or epoch_kl / epoch_samples > config.target_kl):
                    optimizer.zero_grad()
                    stop = True
                    break
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm,
                                                  error_if_nonfinite=device.type != "cuda")
            grad_norms.append(norm)
            if device.type == "cuda":
                finite.logical_and_(norm.isfinite())
            optimizer.step()
            ema.update(model)
            steps += 1
        summary += epoch_metrics
        samples += epoch_samples if guard else total
        if guard:
            if stop or epoch_kl / epoch_samples > config.target_kl:
                break
        elif config.target_kl and _global_sum(epoch_metrics[3].clone()).item() / total > config.target_kl:
            break
    combat, returns = data["combat"], data["returns"]
    residual = returns - data["value"]
    # Reuse the pre-clip norms in the existing summary reduction.
    norms = torch.stack(grad_norms) if grad_norms else summary.new_empty(0)
    def variance_inputs(mask):
        return (mask.sum(), (returns * mask).sum(), (returns.square() * mask).sum(),
                (residual * mask).sum(), (residual.square() * mask).sum())

    diagnostics = (~finite, norms.sum(), (norms > config.max_grad_norm).sum(), *variance_inputs(combat))
    if rich:
        macro = ~combat
        macro[-1] = False
        diagnostics += variance_inputs(macro)
    nonfinite, norm_sum, clipped, *report = _global_sum(
        torch.cat((torch.stack(diagnostics), summary))).cpu().tolist()
    if nonfinite:
        raise RuntimeError("Non-finite STS2 gradient norm during PPO update")

    def explained(n, y, yy, e, ee):
        variance = yy - y * y / n if n else 0
        return 1 - (ee - e * e / n) / variance if variance > 0 else 0.0

    metrics = report[10 if rich else 5:]
    pi, v, entropy, kl, clip = metrics[:5]
    v_macro, entropy_macro, macro_n, fh, fh_n = metrics[5:] if rich else (0,) * 5

    def current_lr(name, default):
        part = optimizer.optimizers.get(name)
        return part.param_groups[0]["lr"] if part is not None else default * lr_scale

    grad_samples = max(1, world * steps)
    return {
        "loss_pi": pi / samples,
        "loss_v": v / max(1, samples - macro_n) if model.config.dual_value_heads else v / samples,
        "loss_v_macro": v_macro / max(1, macro_n),
        "entropy": entropy / max(1, samples - macro_n) if config.ent_coef_macro is not None else entropy / samples,
        "entropy_macro": entropy_macro / max(1, macro_n),
        "approx_kl": kl / samples, "clip_frac": clip / samples,
        "ev_combat": explained(*report[:5]), "ev_macro": explained(*report[5:10]) if rich else 0.0,
        "fh_loss": fh / max(1, fh_n), "grad_norm": norm_sum / grad_samples,
        "grad_clip": clipped / grad_samples, "lr_now": current_lr("adamw", config.adam_lr),
        "muon_lr": current_lr("muon", config.muon_lr), "epochs": epochs,
    } | ({"macro_frac": macro_n / samples} if rich else {}), steps


class _TrainingPolicy(STS2EntityTransformer):
    def forward(self, header, *observations, mode=None, tok_priv=None):
        if self.config.reference_features and mode is None:
            mode = header[:, _MODE_WORD]
        return super().forward(header, *observations, mode=mode, tok_priv=tok_priv)


class _ReportingActor(RolloutActor):
    """Record metadata that is not present in the fixed rollout wire format."""

    def __init__(self, *args):
        super().__init__(*args)
        self.tally = Counter()
        self.failure_lane = [False] * self.settings.envs

    def start_episodes(self, lanes):
        # An explicitly all-run curriculum has no dedicated practice lanes.
        # Keep optional failure retries available without changing other lanes.
        if not self.repro or self.settings.run_fraction != 1 or not self.settings.failure_restart_frac:
            return super().start_episodes(lanes)
        for lane in lanes:
            entry = None
            if self.pools.failure_count() and self.rng.random() < self.practice_probability[lane]:
                failure = self.pools.sample_failure(self.rng, self.settings.boss_loss_power)
                entry = self.curriculum.real_spec(failure, "failure")
            if entry is None:
                self._send_reset(lane, self._run_reset_params(lane))
            else:
                params = {"mode": "combat", "spec": {k: v for k, v in entry.items() if not k.startswith("_")}}
                self._send_reset(lane, params | self._cut_flags(), entry)

    def _send_reset(self, lane, params, entry=None):
        if self.settings.loop_cut and not self.repro:
            params = params | self._cut_flags()
        super()._send_reset(lane, params, entry)

    def _receive_reset(self, lane, frame):
        super()._receive_reset(lane, frame)
        current = self.frames[lane]
        self.failure_lane[lane] = self.restarted[lane]
        if current is not None:
            self.frames[lane] = self._mode_frame(lane, current)

    def _mode_frame(self, lane, frame):
        if not self.model.reference_features:
            return frame
        header = frame.header.copy()
        header[_MODE_WORD] = 0 if self.practice[lane] else MODE_RUN
        return replace(frame, header=header)

    def _record_transition(self, lane, row, after, version):
        spec = self.episodes[lane].spec
        terminal, end = super()._record_transition(lane, row, after, version)
        self.frames[lane] = self._mode_frame(lane, after)
        if self.rows["practice_end"][row]:
            winner = int(self.rows["practice_win"][row])
            if self.failure_lane[lane]:
                self.tally["restart_ends"] += 1
                self.tally["restart_wins"] += winner
            if self.rows["combat_room"][row] in (1, 2) and spec.get("slot") in ("act1", "act2", "act3", "mix"):
                group = spec["slot"] + ("_monster" if self.rows["combat_room"][row] == 1 else "_elite")
                self.tally[group] += 1
                self.tally[group + "_wins"] += winner
        return terminal, end

    def _bootstrap(self, transitions):
        if self.model.reference_features:
            # Use the mode of the transition even if the lane is now resetting.
            items = []
            for row, frame in transitions:
                header = frame.header.copy()
                header[_MODE_WORD] = self.rows["mode"][row]
                items.append((row, replace(frame, header=header)))
            transitions = items
        super()._bootstrap(transitions)


def _reporting_worker(runtime, binary, model_config, settings, ring_spec, slot, policy_model, connection, banks):
    def stop(_signal, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    torch.set_num_threads(1)
    with connection, RolloutShmRing.attach(ring_spec) as ring, STS2PipelinedVecEnv(runtime, binary, settings.envs) as env:
        workers = ring.spec.num_slots // banks
        bank_rows = [ring.slot(slot + bank * workers) for bank in range(banks)]

        def learner_policy(start, count, *, bootstrap=False):
            token = ROLLOUT_TOKEN.pack(INFER, count, (start << 1) | bootstrap)
            connection.send_bytes(token)
            if connection.recv_bytes(16) != token:
                raise RuntimeError("Mismatched STS2 inference acknowledgement")

        def report_recovery(lane):
            connection.send_bytes(ROLLOUT_TOKEN.pack(RECOVER, lane, 0))

        if policy_model is None:
            policies = [learner_policy] * banks
        else:
            policies = [CPUInference(policy_model, rows, settings.action_seed) for rows in bank_rows]
            for policy in policies[1:]:
                policy.generator = policies[0].generator
        actor = _ReportingActor(env, bank_rows[0], model_config, settings, policies[0], report_recovery)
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
            actor.tally.clear()
            pool_size = actor.collect(count, version)
            rollout_advantages(actor.rows, count, settings.envs, settings)
            report = dict(actor.tally)
            if actor.curriculum is not None:
                report["progress"] = actor.curriculum.progress
            if actor.coop_totals is not None:
                report["coop_totals"] = actor.coop_totals
            connection.send_bytes(ROLLOUT_TOKEN.pack(slot, count, (version << 32) | pool_size)
                                  + json.dumps(report, separators=(",", ":")).encode())


class LocalActors:
    def __init__(self, runtime, config, rank, raw, inference_model, device, bf16, capacity, stack):
        self.config = config
        ctx = mp.get_context("spawn")
        self.lanes = config.envs_per_actor
        self.tail = ceil(capacity / config.actors)
        banks = 2 if config.overlap_collect else 1
        slots = banks * config.actors
        self.ring = stack.enter_context(RolloutShmRing(slots, self.tail + self.lanes, config.model.max_tokens,
                                                     config.model.max_actions))
        self.rows = [self.ring.slot(slot) for slot in range(slots)]
        self.raw = raw
        self.inference_model = deepcopy(raw).eval() if config.overlap_collect else raw
        self.shared_policy = None
        if device.type == "cpu":
            policy = (self.inference_model if config.overlap_collect else
                      type(raw)(config.model, content_table=raw.content_table))
            self.shared_policy = policy.share_memory()
        self.stream = None
        self.executor = None
        self.connections, self.processes = [], []
        self.selector = selectors.DefaultSelector()
        stack.callback(self.close)
        for slot in range(config.actors):
            parent, child = ctx.Pipe()
            self.connections.append(parent)
            self.selector.register(parent.fileno(), selectors.EVENT_READ, parent)
            worker = _reporting_worker if config.actor_reports else local_worker
            process = ctx.Process(target=worker, args=(runtime, config.actor_binary, config.model,
                                  config.actor_settings(rank * config.actors + slot), self.ring.spec, slot,
                                  self.shared_policy, child, banks), name=f"sts2-actor-{rank}-{slot}")
            try:
                process.start()
                self.processes.append(process)
            finally:
                child.close()
        if config.overlap_collect and device.type == "cuda":
            self.stream = torch.cuda.Stream(device=device, priority=-1)
            # Keep background inference eager BF16 so TorchDynamo/Inductor never
            # compiles concurrently with the main training thread's torch.compile.
            inference_model = self.inference_model
        base_action = config.actor_settings(rank * config.actors).action_seed
        remote_workers = (config.remote_actors_per_rank
                          if config.remote_port and config.resolved_remote_inference(device) == "gpu" else 0)
        self.gpu = (GPUInferenceServer(inference_model, config.model, config.actors, self.lanes, device, bf16,
                                       base_action, stream=self.stream, remote_workers=remote_workers)
                    if device.type == "cuda" else None)
        remote_gpu = self.gpu
        if remote_workers and remote_gpu is None:
            remote_gpu = GPUInferenceServer(inference_model, config.model, config.actors, self.lanes, device, bf16,
                                            base_action, remote_workers=remote_workers)
        self.remote_infer = remote_gpu.serve_remote if remote_workers else None
        if self.stream is not None:
            self.stream.wait_stream(torch.cuda.current_stream(device))
        if config.overlap_collect:
            self.source = tuple(raw.state_dict().values())
            self.destination = tuple(self.inference_model.state_dict().values())
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sts2-collect")

    def refresh_policy(self):
        # The learner stream orders the copy between optimizer updates. Inference
        # waits for that copy without waiting for the next PPO update.
        torch._foreach_copy_(self.destination, self.source)
        if self.stream is not None:
            self.stream.wait_stream(torch.cuda.current_stream(self.stream.device))

    def prefetch(self, count, version, bank, remote):
        return self.executor.submit(self.collect_rollouts, count, version, bank, remote)

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
        for connection in self.connections:
            if connection.fileno() in self.selector.get_map():
                self.selector.unregister(connection.fileno())
            try:
                connection.send_bytes(ROLLOUT_TOKEN.pack(STOP, 0, 0))
            except OSError:
                pass
            connection.close()
        self.selector.close()
        for process in self.processes:
            process.join(timeout=1)
            if process.is_alive():
                process.terminate()
        for process in self.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()

    def collect_rollouts(self, count, version, bank, remote):
        stream = torch.cuda.stream(self.stream) if self.stream is not None else nullcontext()
        with stream:
            assignments = remote.submit(self.inference_model, version, count) if remote else ()
            remote_size = sum(size for _, size in assignments)
            rollouts = self.collect(count - remote_size, version, bank)
            if assignments:
                remote_rows, missing = remote.results(assignments)
                if remote.remote_inference == "cpu":
                    for rows, size, lanes, _ in remote_rows:
                        rollout_advantages(rows, size, lanes, self.config)
                if missing:
                    # Preserve the completed rows before refilling the local slots.
                    rollouts = [({key: value.copy() for key, value in rows.items()}, size, lanes, pool)
                                for rows, size, lanes, pool in rollouts if size]
                    rollouts.extend(self.collect(missing, version, bank))
                rollouts += remote_rows
                remote_size -= missing
            if self.config.center_fight_ends:
                discount = self.config.gamma * self.config.gae_lambda
                for rows, *_ in rollouts:
                    rows["_fight_center"] = _fight_center_rows(rows, discount)
        return rollouts, remote_size

    def collect(self, count, version, bank=0):
        if self.shared_policy is not None and not self.config.overlap_collect:
            self.shared_policy.load_state_dict(self.raw.state_dict())
        sizes = [count // len(self.connections) + (slot < count % len(self.connections))
                 for slot in range(len(self.connections))]
        offset = bank * len(self.connections)
        pending, pools, reports, coop_reports = {}, {}, {}, {}
        for slot, (connection, size) in enumerate(zip(self.connections, sizes, strict=True)):
            if size:
                connection.send_bytes(ROLLOUT_TOKEN.pack(COLLECT, size, (bank << 32) | version))
                pending[connection] = slot
        # Leave time for a host request to reach its own deadline, tear down
        # the failed process, and report recovery to the learner.
        worker_timeout = max(self.config.worker_timeout, self.config.binary.timeout + 5)
        deadline = monotonic() + worker_timeout
        while pending:
            events = self.selector.select(timeout=max(0, deadline - monotonic()))
            if not events:
                raise RuntimeError(f"STS2 actors {list(pending.values())} timed out collecting version {version}")
            coalesce = self.config.coalesce_ms / 1000 if self.gpu is not None else 0
            batch_deadline = min(deadline, monotonic() + coalesce)
            target = min(len(pending), max(4, (len(pending) + 1) // 2))
            ready = {}
            while events:
                # Read before polling again so level-triggered selectors can wait
                # for new workers. Inference acknowledgements are sent after serving.
                for key, _ in events:
                    connection = key.data
                    if connection not in pending or connection in ready:
                        continue
                    try:
                        ready[connection] = connection.recv_bytes(_ACTOR_REPORT_BYTES)
                    except (OSError, EOFError) as exc:
                        raise RuntimeError(f"STS2 actor {pending[connection]} exited during collection") from exc
                remaining = batch_deadline - monotonic()
                if len(ready) >= target or remaining <= 0:
                    break
                events = self.selector.select(timeout=remaining)
            requests, acknowledgements = [], []
            for connection, token in ready.items():
                slot = pending[connection]
                try:
                    operation, size, metadata = ROLLOUT_TOKEN.unpack_from(token)
                except (ValueError, struct.error) as exc:
                    raise RuntimeError(f"STS2 actor {slot} exited during collection") from exc
                exact_token = len(token) == ROLLOUT_TOKEN.size
                if operation == INFER and self.gpu is not None and exact_token:
                    start, bootstrap = metadata >> 1, bool(metadata & 1)
                    limit = self.tail + self.lanes if bootstrap else sizes[slot]
                    if not 0 < size <= self.lanes or start + size > limit or bootstrap and start != self.tail:
                        raise RuntimeError("Invalid STS2 actor inference range")
                    requests.append((slot, self.rows[offset + slot], start, size, bootstrap))
                    acknowledgements.append((connection, token))
                elif operation == RECOVER and size < self.lanes and metadata == 0 and exact_token:
                    # The lane hit a host deadline and is starting another attempt.
                    continue
                elif (operation == slot and size == sizes[slot] and metadata >> 32 == version
                      and not (exact_token and self.config.actor_reports)):
                    pools[slot] = metadata & 0xFFFF_FFFF
                    if not exact_token:
                        report = json.loads(token[ROLLOUT_TOKEN.size:])
                        if "coop_totals" in report:
                            coop_reports[slot] = report.pop("coop_totals")
                        if self.config.actor_reports:
                            reports[slot] = report | {"actor_slot": slot}
                    del pending[connection]
                else:
                    raise RuntimeError("STS2 actor returned a mismatched rollout token")
            if requests:
                self.gpu.serve(requests)
                for connection, token in acknowledgements:
                    connection.send_bytes(token)
            if ready:
                deadline = monotonic() + worker_timeout
        batches = []
        for slot, size in enumerate(sizes):
            if size or not count and slot == 0:
                rows = self.ring.slot(offset + slot, size)
                if slot in reports:
                    rows["_actor_report"] = reports[slot]
                if slot in coop_reports:
                    rows["_coop_totals"] = coop_reports[slot]
                batches.append((rows, size, self.lanes, pools.get(slot, 0)))
        return batches


def _act_reach_counts(acts, floors, *, zero_indexed):
    if zero_indexed:
        return (np.count_nonzero((acts >= 1) | (floors >= 18)),
                np.count_nonzero((acts >= 2) | (floors >= 35)))
    return np.count_nonzero(acts >= 2), np.count_nonzero(acts >= 3)


def _eval_vocab(config, runtime):
    paths = []
    if config.catalog_path:
        directory = Path(config.catalog_path).parent
        paths.extend((directory / "vocab.txt", directory.parent / "vocab.txt"))
    if getattr(runtime, "dll", None):
        host = Path(runtime.dll).parent
        roots = (host, *host.parents[:4])
        if getattr(runtime, "game_dir", None):
            roots = (Path(runtime.game_dir), *roots)
        for root in roots:
            paths.extend((root / "vocab.txt", root / "catalog" / "vocab.txt",
                          root / "engine" / "catalog" / "vocab.txt"))
    for path in paths:
        if path.is_file():
            # Keep blank rows: vocabulary IDs are zero-based line numbers.
            return path.read_text(encoding="utf-8").split("\n")
    return GameCatalog(config.catalog_path).vocab if config.catalog_path else ()


@dataclass(slots=True)
class _EvalFight:
    act: int
    floor: int
    room: str
    name: str
    hp: int
    max_hp: int
    stage: int


@dataclass(slots=True)
class _EvalLane:
    last: object = None
    fight: _EvalFight | None = None
    deck_acts: set = field(default_factory=set)
    cards: dict = field(default_factory=dict)
    relics: dict = field(default_factory=dict)
    relic_screens: dict = field(default_factory=dict)


class _EvalAnalytics:
    """Aggregate decisions by episode, keeping repeat visits to a reward screen distinct from new offers."""

    def __init__(self, vocab):
        self.vocab = vocab
        self.lanes = {}
        self.saw_act_zero = False
        self.cards, self.relics, self.events = {}, {}, {}
        self.rest, self.shop = Counter(), Counter()
        self.encounters, self.bosses, self.deaths, self.deck = {}, {}, Counter(), {}

    def _name(self, ident):
        if 0 < ident < len(self.vocab):
            name = self.vocab[ident].strip()
            if name.lower() not in ("<unk>", "<pad>", "-"):
                return name
        return ""

    def _candidate(self, frame, index, prefix=None):
        _, ref, _, ident, *_ = frame.cand_ints[index]
        keys = [self._name(int(ident))]
        if 0 <= ref < len(frame.tok_ints):
            keys.append(self._name(int(frame.tok_ints[ref, 1])))
        label = ""
        if isinstance(frame.labels, (list, tuple)) and index < len(frame.labels):
            entry = frame.labels[index]
            if isinstance(entry, str) and entry.strip() not in ("", "-", "<unk>"):
                label = entry.strip()
                keys.append(label)
        if prefix:
            for key in keys:
                if key.upper().startswith(prefix):
                    return key[len(prefix):]
            # Labels can already be the bare name.
            return label
        return next((key for key in keys if key), "")

    @staticmethod
    def _offer(target, act, name, picked=False):
        row = target.setdefault((act, name), [0, 0])
        row[0] += 1
        row[1] += int(picked)

    def choose(self, lane, frame, index):
        if not 0 <= index < min(frame.num_actions, len(frame.cand_ints)):
            return
        state = self.lanes[lane]
        decision, act, floor = frame.decision_kind, frame.act, frame.floor
        kinds = frame.cand_ints[:frame.num_actions, 0]
        action = int(kinds[index])
        if decision == 3:  # CARD_REWARD
            options = {int(i): self._candidate(frame, i, "CARD.") for i in np.flatnonzero(kinds == 7)}
            names = tuple(dict.fromkeys(name for name in options.values() if name))
            if names:
                state.cards[act, floor, names] = (options.get(index), action != 7)
        elif (decision in (5, 9) or 16 in kinds):  # REWARDS / TREASURE / host relic-pick screen
            options = {}
            for i in np.flatnonzero((kinds == 10) | (kinds == 16)):
                _, ref, _, ident, *_ = frame.cand_ints[i]
                is_relic = (kinds[i] == 16 or self._name(int(ident)).upper().startswith("RELIC.")
                            or 0 <= ref < len(frame.tok_ints) and frame.tok_ints[ref, 0] == 5
                            or self._candidate(frame, i).upper().startswith("RELIC."))
                if is_relic and (key := self._candidate(frame, i, "RELIC.")):
                    options[int(i)] = key
            if options:
                picked, skipped = options.get(index), action in (11, 17)
                screen = (act, floor, decision)
                got, left = state.relic_screens.get(screen, (False, False))
                state.relic_screens[screen] = (got or picked is not None, left or skipped)
                for name in set(options.values()):
                    key = (*screen, name)
                    state.relics[key] = state.relics.get(key, False) or name == picked
        elif decision == 6:  # EVENT
            options = {int(i): self._candidate(frame, i, "EVENTOPT:") for i in np.flatnonzero(kinds == 12)}
            for name in set(options.values()) - {""}:
                self._offer(self.events, act, name, options.get(index) == name)
        elif decision == 7:  # REST_SITE
            choice = self._candidate(frame, index).lower().removeprefix("rest:").strip()
            if choice:
                self.rest[{"rest": "heal", "smith": "upgrade", "leave": "leave"}.get(choice, choice)] += 1
            elif action == 11:
                self.rest["leave"] += 1
        elif decision == 8:  # SHOP
            choice = self._candidate(frame, index).lower()
            ref = int(frame.cand_ints[index, 1])
            kind = int(frame.tok_ints[ref, 0]) if 0 <= ref < len(frame.tok_ints) else 0
            if action == 11:
                self.shop["leave"] += 1
            elif action == 14:
                if any(word in choice for word in ("purge", "remove", "removal")):
                    self.shop["purge"] += 1
                else:
                    for label, token in (("card", 4), ("relic", 5), ("potion", 6)):
                        if choice.startswith((label + ".", label + ":", "buy " + label)) or kind == token:
                            self.shop[label] += 1
                            break

    def _new_fight(self, frame, metadata):
        data = metadata if isinstance(metadata, dict) else {}
        room = data.get("room")
        if room not in ROOM_IDS:
            global_rows = np.flatnonzero(frame.tok_ints[:, 0] == 1)
            room_code = int(frame.tok_feats[global_rows[0], 14]) if len(global_rows) else 0
            room = next((name for name, code in ROOM_IDS.items() if code == room_code), "Unknown")
        stage = int(frame.header[23])
        name = data.get("encounter") or ""
        if not name:
            column = {"Boss": 17 if stage and frame.act == 2 else 16, "Monster": 21, "Elite": 22}.get(room)
            key = self._name(int(frame.header[column])) if column else ""
            name = key if key.startswith("ENCOUNTER.") else ""
        return _EvalFight(int(data.get("act", frame.act)), int(data.get("floor", frame.floor)), room,
                          str(name or "Unknown").removeprefix("ENCOUNTER."), int(data.get("hp", frame.hp)),
                          max(1, int(data.get("max_hp", frame.max_hp))), stage)

    def _close_fight(self, fight, won, hp):
        key = (fight.act, fight.room, fight.name)
        row = self.encounters.setdefault(key, [0, 0, 0.0])
        row[0] += int(won)
        row[1] += 1
        row[2] += (hp - fight.hp) / fight.max_hp
        if fight.room == "Boss":
            boss = self.bosses.setdefault((fight.act, fight.name), [0, 0])
            boss[0] += int(won)
            boss[1] += 1

    def observe(self, lane, frame):
        state = self.lanes.setdefault(lane, _EvalLane())
        old = state.last
        state.last = frame
        self.saw_act_zero |= frame.act == 0
        combat = (frame.extra or {}).get("combat")
        if isinstance(combat, dict):
            self.saw_act_zero |= combat.get("act") == 0
        active = frame.in_combat and not frame.done
        won = old is not None and (frame.combats_won > old.combats_won or frame.victory)
        if state.fight is not None and old is not None and (
                won or not active or frame.floor != old.floor or frame.act != old.act
                or int(frame.header[23]) != state.fight.stage):
            if not frame.stuck and (frame.done or frame.num_actions):
                won = won or not frame.done
                # The engine can emit a victory frame with zero HP after the
                # ending cutscene; that is not damage from the final encounter.
                hp = old.hp if frame.victory and frame.hp == 0 else frame.hp
                self._close_fight(state.fight, won, hp)
                if frame.done and not won:
                    self.deaths[state.fight.act, state.fight.room, state.fight.name] += 1
            state.fight = None
        elif state.fight is None and isinstance(combat, dict) and (frame.done or (won and not active)):
            fight = self._new_fight(frame, combat)
            if not frame.stuck:
                self._close_fight(fight, frame.victory or won, frame.hp)
                if frame.done and not frame.victory and not won:
                    self.deaths[fight.act, fight.room, fight.name] += 1
        elif frame.done and not frame.victory and not frame.stuck:
            self.deaths[frame.act, "NonCombat", "Unknown"] += 1
        if active:
            if state.fight is None:
                state.fight = self._new_fight(frame, combat)
            elif isinstance(combat, dict) and state.fight.name == "Unknown":
                state.fight = self._new_fight(frame, combat)
        if frame.act not in state.deck_acts and not frame.done:
            deck = combat.get("deck") if isinstance(combat, dict) else None
            if not isinstance(deck, (int, float)):
                deck = int(np.count_nonzero((frame.tok_ints[:, 0] == 4) & (frame.tok_ints[:, 2] == 7)))
            if deck > 0:
                state.deck_acts.add(frame.act)
                row = self.deck.setdefault(frame.act, [0, 0, 0, 0])
                for i, value in enumerate((1, deck, frame.hp, frame.gold)):
                    row[i] += value

    def finish(self, lane):
        state = self.lanes.pop(lane)
        for (act, _, names), (picked, skipped) in state.cards.items():
            self._offer(self.cards, act, "_SCREEN", skipped)
            for name in names:
                self._offer(self.cards, act, name, name == picked)
        for (act, _, _, name), picked in state.relics.items():
            self._offer(self.relics, act, name, picked)
        for (act, _, _), (picked, skipped) in state.relic_screens.items():
            self._offer(self.relics, act, "_SCREEN", skipped and not picked)

    def results(self):
        def stage(act):
            return min(2, max(0, act if self.saw_act_zero else act - 1))

        def offers(source):
            result = {}
            for (act, name), (offered, picked) in source.items():
                row = result.setdefault(name, [0] * 6)
                index = stage(act)
                row[index] += offered
                row[index + 3] += picked
            return result

        def encounter_key(key):
            act, room, name = key
            return f"act{stage(act) + 1}:{room}:{name}"

        deck = {f"act{i}": [0, 0.0, 0.0, 0.0] for i in range(1, 4)}
        for act, (count, size, hp, gold) in self.deck.items():
            deck[f"act{stage(act) + 1}"] = [count, size / count, hp / count, gold / count]
        return {"cards": offers(self.cards), "relics": offers(self.relics), "events": offers(self.events),
                "rest": dict(self.rest), "shop": dict(self.shop),
                "encounters": {encounter_key(key): row for key, row in sorted(
                    self.encounters.items(), key=lambda item: (-item[1][0] / item[1][1], -item[1][1], item[0]))},
                "bosses": {f"{stage(act)}:{name}": row for (act, name), row in self.bosses.items()},
                "deaths": {encounter_key(key): n for key, n in self.deaths.most_common()}, "deck_at": deck}


@torch.inference_mode()
def evaluate(model, ema, runtime, config, device, bf16, version, steps):
    seeds = config.seeds
    lanes = min(config.eval_envs, len(seeds))
    arrays = {name: np.empty((lanes, *shape), dtype=dtype) for name, (dtype, shape) in
              observation_fields(config.model.max_tokens, config.model.max_actions).items()}
    views = tuple(torch.from_numpy(arrays[field]) for field in OBS_FIELDS)
    binary = replace(config.binary, mode="run", snapshots=True, allow_checkpoints=False, fast_reset_reuse=1)
    analytics = _EvalAnalytics(_eval_vocab(config, runtime))
    results = []
    coop_totals = None

    def reset(seed):
        op, params = reset_request(seed)
        cuts = {"loop_cut": True, "stall_turns": config.stall_turns} if config.loop_cut else {}
        return op, params | cuts | {"labels": not bool(analytics.vocab)}

    vector_env = STS2PipelinedVecEnv(runtime, binary, lanes) if lanes else nullcontext()
    with ema.average_parameters(model), vector_env as env:
        queue = iter(enumerate(seeds))
        active = dict(zip(range(lanes), queue))
        frames = env.exchange({lane: reset(seed) for lane, (_, seed) in active.items()}) if lanes else {}
        lengths = [0] * lanes
        while active:
            requests = {}
            for lane in range(lanes):
                if lane in active:
                    analytics.observe(lane, frames[lane])
                    pack_observation(frames[lane], arrays, lane, config.model)
                    if config.model.reference_features:
                        arrays["header"][lane, _MODE_WORD] = MODE_RUN
                else:
                    for target in arrays.values():
                        target[lane] = 0
            with torch.autocast("cuda", dtype=torch.bfloat16) if bf16 else nullcontext():
                inputs = tuple(view.to(device) for view in views)
                options = {"mode": inputs[0][:, _MODE_WORD]} if config.model.reference_features else {}
                actions = model(*inputs, **options).logits.argmax(-1).tolist()
            for lane in active:
                frame = frames[lane]
                _, end = status_of(frame, lengths[lane], config.max_episode_steps)
                if not end:
                    analytics.choose(lane, frame, actions[lane])
                    requests[lane] = "step", {"action": actions[lane]}
                    lengths[lane] += 1
            for lane in active.keys() - requests.keys():
                frame = frames[lane]
                index, seed = active[lane]
                result = {"seed": seed, "act": frame.act, "floor": frame.floor,
                          "win": frame.victory, "stuck": frame.stuck or not frame.done}
                if (coop := frame.extra.get("coop")) is not None:
                    result["coop"] = coop
                    coop_totals = add_coop_episode(coop_totals, coop, frame.victory and not frame.stuck)
                results.append((index, result))
                analytics.finish(lane)
                next_seed = next(queue, None)
                if next_seed is None:
                    del active[lane]
                else:
                    active[lane] = next_seed
                    lengths[lane] = 0
                    requests[lane] = reset(next_seed[1])
            frames = env.exchange(requests)
    episodes = [row for _, row in sorted(results)]
    runs = len(episodes)
    acts = np.array([row["act"] for row in episodes])
    floors = np.array([row["floor"] for row in episodes])
    zero_indexed = bool(((acts == 0) | ((acts == 1) & (floors >= 18)) | ((acts == 2) & (floors >= 35))).any())
    act2, act3 = _act_reach_counts(acts, floors, zero_indexed=zero_indexed)
    denom = max(runs, 1)
    return {"version": version, "total_steps": steps, "time": time(), "runs": runs,
            "win_rate": sum(row["win"] for row in episodes) / denom,
            "stuck": sum(row["stuck"] for row in episodes),
            "floor_mean": float(floors.mean()) if runs else 0.0, "floor_median": float(np.median(floors)) if runs else 0.0,
            "floor_p90": float(np.percentile(floors, 90)) if runs else 0.0, "floor_max": int(floors.max()) if runs else 0,
            "reach_act1_boss": np.count_nonzero(floors >= 16) / denom,
            "reach_act2_boss": np.count_nonzero(floors >= 33) / denom,
            "reach_act2": act2 / denom, "reach_act3": act3 / denom, "seed_results": episodes,
            **analytics.results(), **coop_metrics(coop_totals)}


def collect_statistics(rollouts, device, remote_count, version=0):
    totals = np.zeros(16, dtype=np.float64)
    practice_groups = np.zeros((len(_PRACTICE_GROUPS), 2), dtype=np.int64)
    boss_practice = np.zeros((3, 2), dtype=np.int64)
    actual_bosses = np.zeros((3, 2), dtype=np.int64)
    deaths = np.zeros(len(ROOM_IDS) + 1, dtype=np.int64)
    actions = np.zeros(len(_ACTION_DECISIONS), dtype=np.int64)
    unclassified_count = 0
    local_actors = {}
    episode_acts, episode_floors = [], []
    coop_totals = None
    for rows, size, _, pool in rollouts:
        if (part := rows.get("_coop_totals")) is not None:
            if coop_totals is None:
                coop_totals = np.asarray(part, dtype=np.float64).copy()
            else:
                coop_totals += part
        end = rows["run_end"]
        row_versions = rows["version"]
        episode_acts.append(rows["act"][end])
        episode_floors.append(rows["floor"][end])
        practice = rows["practice_end"]
        practice_win = rows["practice_win"]
        report = rows.get("_actor_report")
        progress = report.get("progress") if report is not None else rows.get("_curriculum_progress")
        # Remote rollouts have transition flags but no local actor counts. A restart
        # can be matched to its finish only if both are in the received chunk.
        if report is None:
            restart = rows["restart"]
            restart_ends = restart_wins = 0
            if restart.any():
                for lane in np.unique(rows["lane_id"][restart]):
                    pending = False
                    for index in np.flatnonzero(rows["lane_id"] == lane):
                        pending |= bool(restart[index])
                        if rows["episode_end"][index] and pending:
                            restart_ends += int(practice[index])
                            restart_wins += int(practice_win[index])
                            pending = False
            unclassified = np.count_nonzero(practice & np.isin(rows["combat_room"], (1, 2)))
        else:
            restart_ends, restart_wins = report.get("restart_ends", 0), report.get("restart_wins", 0)
            unclassified = 0
            practice_groups += [(report.get(key + "_wins", 0), report.get(key, 0)) for key in _PRACTICE_GROUPS]
            if "actor_slot" in report:
                local_actors[report["actor_slot"]] = (pool, progress)
                pool, progress = 0, None
        totals += (rows["win"][end].sum(), pool, rows["restart"].sum(), practice.sum(), practice_win.sum(),
                   size, row_versions.sum(), np.count_nonzero(row_versions < version), rows["run_return"][end].sum(),
                   rows["hp_delta"][practice].sum(), np.count_nonzero(rows["stuck"] & rows["episode_end"]),
                   size - rows["combat"].sum(), progress if progress is not None else 0, progress is not None,
                   restart_ends, restart_wins)
        # Curriculum combat_act is zero-based, independent of older run-floor displays.
        boss = rows["combat_room"] == ROOM_IDS["Boss"]
        run_boss = boss & rows["combat_end"] & (rows["mode"] == MODE_RUN)
        for act in range(3):
            stage = rows["combat_act"] == act
            b, r = boss & practice & stage, run_boss & stage
            boss_practice[act] += (np.count_nonzero(b & practice_win), np.count_nonzero(b))
            actual_bosses[act] += (np.count_nonzero(r & rows["combat_win"]), np.count_nonzero(r))
        deaths += np.bincount(rows["combat_room"][end & rows["done"] & ~rows["win"] & ~rows["stuck"]].clip(0, 3),
                              minlength=len(deaths))
        decision_counts = np.bincount(rows["decision_kind"], minlength=max(_ACTION_DECISIONS.values()) + 1)
        actions += decision_counts[list(_ACTION_DECISIONS.values())]
        # Do not report random decks as real run snapshots or vice versa.
        unclassified_count += unclassified
    for pool, progress in local_actors.values():
        totals[1] += pool
        if progress is not None:
            totals[12:14] += (progress, 1)
    acts = np.concatenate(episode_acts) if episode_acts else np.empty(0, dtype=np.int32)
    floors = np.concatenate(episode_floors) if episode_floors else np.empty(0, dtype=np.int32)
    zero_act2, zero_act3 = _act_reach_counts(acts, floors, zero_indexed=True)
    one_act2, one_act3 = _act_reach_counts(acts, floors, zero_indexed=False)
    # Reduce standard floor counts with the other totals to get an exact global percentile.
    histogram = np.bincount(np.clip(floors, 0, _STANDARD_MAX_FLOOR), minlength=_STANDARD_MAX_FLOOR + 1)
    out_of_range = ((floors < 0) | (floors > _STANDARD_MAX_FLOOR)).any()
    extra = [*practice_groups.ravel(), *boss_practice.ravel(), *actual_bosses.ravel(), *deaths, *actions,
             unclassified_count]
    # Ranks with no co-op episodes still contribute zero counts to the same collective.
    distributed = dist.is_initialized()
    totals = _global_sum(torch.tensor([*totals, remote_count, (acts == 0).any(), zero_act2, zero_act3,
                                       one_act2, one_act3, out_of_range, *extra, *histogram,
                                       *(_EMPTY_COOP_TOTALS if coop_totals is None else coop_totals)],
                                      device=device, dtype=torch.float64)).tolist()
    (wins, pool, restarts, practice, practice_wins, total, version_sum, stale, run_return, hp_delta, stuck,
     macro, progress_sum, progress_n, restart_ends, restart_wins, remote, saw_zero,
     zero_act2, zero_act3, one_act2, one_act3, out_of_range, *tail) = totals
    groups = np.asarray(tail[:len(extra)], dtype=np.int64)
    hist_end = len(extra) + len(histogram)
    histogram = tail[len(extra):hist_end]
    coop_totals = tail[hist_end:]
    off = practice_groups.size
    practice_groups = groups[:off].reshape(practice_groups.shape).tolist()
    boss_practice = groups[off:off + boss_practice.size].reshape(boss_practice.shape)
    off += boss_practice.size
    actual_bosses = groups[off:off + actual_bosses.size].reshape(actual_bosses.shape)
    off += actual_bosses.size
    deaths = groups[off:off + deaths.size].tolist()
    off += len(deaths)
    actions = groups[off:-1].tolist()
    if distributed:
        if out_of_range:
            gathered_floors = [None] * dist.get_world_size()
            dist.all_gather_object(gathered_floors, floors)
            floors = np.concatenate(gathered_floors)
        else:
            floors = np.repeat(np.arange(len(histogram)), np.asarray(histogram, dtype=np.int64))
    runs = len(floors)
    act2, act3 = (zero_act2, zero_act3) if saw_zero else (one_act2, one_act3)
    return {"run_episodes": runs, "run_floor_mean": float(floors.mean()) if runs else 0.0,
            "run_floor_max": int(floors.max()) if runs else 0,
            "floor_p90": float(np.percentile(floors, 90)) if runs else 0.0,
            "run_win_rate": wins / max(1, runs), "run_reach_act2": act2 / max(1, runs),
            "run_reach_act3": act3 / max(1, runs),
            "failure_pool_size": int(pool), "failure_restarts": int(restart_ends),
            "failure_restart_starts": int(restarts),
            "failure_restart_win_rate": restart_wins / max(1, restart_ends),
            "combat_episodes": int(practice), "win_rate": practice_wins / max(1, practice),
            "run_return": run_return / max(1, runs), "hp_delta": hp_delta / max(1, practice),
            "stuck": int(stuck), "macro_frac": macro / max(1, total),
            "boss_wins": boss_practice[:, 0].tolist(), "boss_n": boss_practice[:, 1].tolist(),
            "actual_bosses": actual_bosses.tolist(),
            "deaths": {room: deaths[code] for room, code in ROOM_IDS.items()},
            "actions": dict(zip(_ACTION_DECISIONS, actions, strict=True)),
            "unclassified_practice": int(groups[-1]),
            "remote_used": int(remote), "local_steps": int(total - remote),
            "lag": version - version_sum / total if total else 0.0, "stale_steps": int(stale),
            **dict(zip(_PRACTICE_GROUPS, practice_groups, strict=True)),
            **({"progress": progress_sum / progress_n} if progress_n else {}), **coop_metrics(coop_totals)}


def _starting_run(config, directory, runtime):
    directory.mkdir(parents=True, exist_ok=True)
    checkpoints = directory / "checkpoints"
    occupied = (directory / "latest.pt", directory / "eval.jsonl", directory / "metrics.jsonl", directory / "status.json")
    resume = _checkpoint_to_resume(config, directory)
    if resume is None and (any(path.exists() or path.is_symlink() for path in occupied)
                           or checkpoints.exists() and any(checkpoints.iterdir())):
        raise ValueError("Choose a fresh run directory to preserve the existing STS2 run")
    config_path = directory / "config.json"
    if resume is not None and (config_path.exists() or config_path.is_symlink()):
        return
    recorded = asdict(config)
    recorded.pop("remote_token_file")
    recorded["run_dir"] = str(config.run_dir)
    recorded["name"] = directory.name
    recorded["runtime"] = {name: Path(getattr(runtime, name)).name for name in ("dotnet", "dll")}
    with open(runtime.dll, "rb") as stream:
        recorded["runtime"]["host_sha256"] = file_digest(stream, "sha256").hexdigest()
    recorded["actor_binary"] = asdict(config.actor_binary)
    recorded["action_seed"] = config.actor_settings(0).action_seed
    recorded["eval_seeds"] = config.seeds
    recorded["checkpoint_retention"] = "all versions, including raw and EMA weights, optimizers and learner RNG"
    recorded["shared_memory_bytes"] = _rollout_storage(config)
    recorded["optimizer"] = "Muon and AdamW"
    recorded["evaluation"] = {"weights": "ema", "mode": "greedy", "seeds": config.seeds}
    recorded["reward"] = ("Shaped full-run and practice combat rewards" if config.shaped_rewards
                          else "Host reward when supplied, otherwise combat win delta plus +1 victory or -1 loss")
    recorded["per_device_minibatch"] = config.minibatch // len(config.device_list)
    recorded["purpose"] = "Train a compact STS2 policy and evaluate EMA weights on fixed seeds"
    recorded["execution_entrypoint"] = "python -m opensts.cli train-sts2"
    write_json(config_path, recorded, immutable=True)


def _resume_path(resume, directory):
    if resume == "latest":
        return directory / "latest.pt"
    path = Path(resume).expanduser()
    if path.parent == Path(".") and not path.is_file():
        path = directory / "checkpoints" / path
    return path


def _checkpoint_to_resume(config, directory):
    if config.resume is None:
        return None
    path = _resume_path(config.resume, directory)
    return None if config.init_from is not None and not path.exists() else path


def _legacy_rng_device(path, rank):
    directory = path.resolve().parent
    if directory.name == "checkpoints":
        directory = directory.parent
    config_path = directory / "config.json"
    try:
        recorded = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(recorded, dict) and recorded.get("resume") is None:
        devices = str(recorded.get("devices", "")).split(",")
        if rank < len(devices) and devices[rank].isascii() and devices[rank].isdecimal():
            return f"cuda:{int(devices[rank])}"
    return None


def _previous_elapsed(directory):
    metrics = directory / "metrics.jsonl"
    elapsed = 0.0
    if metrics.is_file():
        with metrics.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                value = row.get("elapsed_seconds") if isinstance(row, dict) else None
                if isinstance(value, (float, int)) and isfinite(value):
                    elapsed = max(elapsed, value)
    return elapsed


def _rank_main(rank, world, config, runtime, rendezvous=None):
    device = torch.device(config.device_list[rank])
    bf16 = config.bf16 and device.type == "cuda"
    torch.set_num_threads(1)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("high")
        if bf16 and not torch.cuda.is_bf16_supported():
            raise RuntimeError("The requested CUDA device does not support BF16")
    if world > 1:
        from datetime import timedelta

        dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=world,
                                timeout=timedelta(seconds=max(600, config.worker_timeout)))
    try:
        _train_rank(rank, world, config, runtime, device, bf16)
    finally:
        if world > 1:
            dist.destroy_process_group()


def _warmup_compiled_learner(learner, optimizer, config, device, world, bf16):
    micro = (config.minibatch // world) // config.grad_accum
    fields = observation_fields(config.model.max_tokens, config.model.max_actions)
    rng_devices = [device] if device.type == "cuda" else []
    sync = learner.no_sync() if isinstance(learner, DistributedDataParallel) else nullcontext()
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if bf16 else nullcontext()
    with torch.random.fork_rng(devices=rng_devices):
        try:
            inputs = [torch.from_numpy(np.zeros((micro, *fields[name][1]), dtype=fields[name][0])).to(device)
                      for name in OBS_FIELDS]
            with sync:
                with autocast:
                    output = learner(*inputs)
                values = output.value if output.value_logits is None else output.value_logits
                # Only action zero is legal in these empty observations.
                loss = output.logits[:, 0].sum() + values.sum()
                if output.fh_pred is not None and config.fh_loss_coef:
                    loss = loss + output.fh_pred[:, 0].sum()
                loss.backward()
        finally:
            optimizer.zero_grad(set_to_none=True)


def _optimizer_for(model, config):
    return PartitionedOptimizer(model, adam_lr=config.adam_lr, muon_lr=config.muon_lr,
                                momentum=config.muon_momentum, nesterov=config.muon_nesterov,
                                opt_warmup=config.opt_warmup if config.lr_schedule == "constant" else 0, rms=0.2)


def _train_rank(rank, world, config, runtime, device, bf16):
    torch.manual_seed(config.seed)
    model_type = _TrainingPolicy if config.model.reference_features else STS2EntityTransformer
    content_table, content_names = (load_content_table_file(config.content_table_path)
                                    if config.content_table_path is not None else (None, None))
    model_options = {"content_table": content_table} if content_table is not None else {}
    raw = model_type(config.model, **model_options).to(device)
    directory = Path(config.run_dir)
    resume = _checkpoint_to_resume(config, directory)
    warm_start = (load_pretrained_weights(raw, config.init_from, content_names=content_names)
                  if resume is None and config.init_from is not None else None)
    compiled = raw
    if config.compile:
        from torch._inductor import config as inductor_config, list_mode_options

        try:
            inductor_config.compile_threads = 1
        except AttributeError:
            pass
        compile_kwargs = {"mode": config.compile_mode}
        if config.overlap_collect and device.type == "cuda":
            # Inductor can capture or re-record during PPO, when the collector
            # is already issuing CUDA work on another thread.
            options = {**list_mode_options(config.compile_mode), "triton.cudagraphs": False}
            compile_kwargs = {"options": options}
        compiled = torch.compile(raw, dynamic=False, fullgraph=True, **compile_kwargs)
    # The reference deck-scoring head is not part of PPO. Other optional
    # heads may be configured for inference without an auxiliary loss.
    learner = (DistributedDataParallel(compiled, device_ids=[device.index], broadcast_buffers=False,
                                      find_unused_parameters=config.model.reference_features or config.model.future_head)
               if world > 1 else compiled)
    torch.manual_seed(config.seed + rank)
    optimizer = _optimizer_for(raw, config)
    ema = ExponentialMovingAverage(raw, config.ema_decay)
    staging = RolloutStagingCache(config.batch_steps // world, device) if device.type == "cuda" else None
    total = version = optimizer_steps = 0
    resumed_rng = None
    prior_elapsed = 0.0
    if resume is not None:
        checkpoint = torch.load(resume, map_location="cpu", weights_only=False)
        version = int(checkpoint["version"])
        total = int(checkpoint["total_steps"])
        optimizer_steps = int(checkpoint["optimizer_steps"])
        if total < config.total_steps:
            next_path = directory / "checkpoints" / f"ckpt-v{version + 1:06d}.pt"
            if next_path.exists() or next_path.is_symlink():
                raise ValueError(f"Resume would reuse checkpoint {next_path}; choose a newer checkpoint or a fresh run directory")
        raw.load_state_dict(checkpoint["raw"])
        ema.load_state_dict(checkpoint["ema"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        resumed_rng = next((state for state in checkpoint.get("rng", ()) if state and state["rank"] == rank), None)
        if resumed_rng and device.type == "cuda" and resumed_rng.get("cuda_rng") is not None:
            saved_device = resumed_rng.get("device") or _legacy_rng_device(resume, rank)
            if saved_device != str(device):
                resumed_rng = resumed_rng | {"cuda_rng": None}
        prior_elapsed = float(checkpoint.get("elapsed_seconds", 0.0))
        if rank == 0:
            prior_elapsed = max(prior_elapsed, _previous_elapsed(directory))
        del checkpoint
    last_eval = started = previous_report = monotonic()
    status = {"state": "running", "version": version, "total_steps": total, "target_steps": config.total_steps,
              "optimizer_steps": optimizer_steps}
    if warm_start is not None:
        status["warm_start"] = warm_start
    if rank == 0:
        write_json(directory / "status.json", status)
    try:
        if config.compile and device.type == "cuda":
            _warmup_compiled_learner(learner, optimizer, config, device, world, bf16)
        with ExitStack() as stack:
            actors = LocalActors(runtime, config, rank, raw, raw, device, bf16, config.batch_steps // world, stack)
            remote = None
            if config.remote_port:
                from .sts2_remote import RemoteCollectorServer

                remote = stack.enter_context(RemoteCollectorServer(config, rank=rank, remote_infer=actors.remote_infer,
                                                                    content_table=content_table))
            checkpoint_future = None
            if rank == 0:
                checkpoint_executor = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="sts2-checkpoint"))

                def finish_checkpoint():
                    if checkpoint_future is not None:
                        checkpoint_future.result()

                stack.callback(finish_checkpoint)

            def local_count(amount):
                return amount // world + (rank < amount % world)

            def prefetch(offset, policy_version):
                if offset < config.total_steps:
                    amount = min(config.batch_steps, config.total_steps - offset)
                    bank = (offset // config.batch_steps) % 2
                    return actors.prefetch(local_count(amount), policy_version, bank, remote)
                return None

            current = following = None
            early_wait = 0.0
            if resumed_rng is not None:
                torch.set_rng_state(resumed_rng["torch_rng"])
                if device.type == "cuda" and resumed_rng.get("cuda_rng") is not None:
                    torch.cuda.set_rng_state(resumed_rng["cuda_rng"], device)
            if config.overlap_collect:
                current = prefetch(total, version)
                following = prefetch(total + config.batch_steps, version)
            while total < config.total_steps:
                mark = monotonic()
                amount = min(config.batch_steps, config.total_steps - total)
                if config.overlap_collect:
                    rollouts, remote_size = current.result()
                else:
                    rollouts, remote_size = actors.collect_rollouts(local_count(amount), version, 0, remote)
                collected = monotonic()
                collect_wait = early_wait + collected - mark
                statistics = collect_statistics(rollouts, device, remote_size, version)
                prepared = monotonic()
                losses, updates = ppo_update(raw, learner, optimizer, ema, [rows for rows, *_ in rollouts],
                                             config, device, world, bf16, staging=staging, total=amount,
                                             version=version + 1)
                finished = monotonic()
                total += amount
                version += 1
                optimizer_steps += updates
                if config.overlap_collect:
                    current, following = following, None
                    early_wait = 0.0
                    next_offset = total + config.batch_steps
                    if next_offset < config.total_steps:
                        # The actor must finish using the current snapshot before refreshing it.
                        wait_started = monotonic()
                        current.result()
                        early_wait = monotonic() - wait_started
                        actors.refresh_policy()
                        following = prefetch(next_offset, version)
                checkpoint_started = monotonic()
                state = {"rank": rank, "device": str(device), "torch_rng": torch.get_rng_state(),
                         "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
                states = [state] if world == 1 else [None] * world
                if world > 1:
                    dist.all_gather_object(states, state)
                if rank == 0:
                    snapshot = _checkpoint_snapshot({
                        "version": version, "total_steps": total, "optimizer_steps": optimizer_steps,
                        "model_config": asdict(config.model), "raw": raw.state_dict(), "ema": ema.state_dict(),
                        "optimizer": optimizer.state_dict(), "rng": states,
                        **({"content_names": content_names} if content_names is not None else {}),
                    })
                    finish_checkpoint()
                    report = monotonic()
                    row = {"version": version, "total_steps": total, "sps": amount / (report - previous_report),
                           "t_collect": collect_wait, "t_prep": prepared - collected, "t_ppo": finished - prepared,
                           "t_checkpoint": report - checkpoint_started, "elapsed_seconds": prior_elapsed + report - started,
                           "time": time(), "optimizer_steps": optimizer_steps, **statistics, **losses}
                    if version == 1 and warm_start is not None:
                        row["warm_start"] = warm_start
                    previous_report = report
                    snapshot["elapsed_seconds"] = row["elapsed_seconds"]
                    checkpoint_future = checkpoint_executor.submit(
                        _archive_training_checkpoint, directory, version, snapshot, row, status)
                    if config.seeds and (total == config.total_steps or config.eval_every_s > 0
                                         and monotonic() - last_eval >= config.eval_every_s):
                        append_json(directory / "eval.jsonl", evaluate(raw, ema, runtime, config, device, bf16, version, total))
                        last_eval = monotonic()
                if world > 1:
                    dist.barrier()
        if rank == 0:
            write_json(directory / "status.json", status | {"state": "completed"})
    except BaseException:
        if rank == 0:
            write_json(directory / "status.json", status | {"state": "failed"})
        raise


def _rollout_storage(config):
    ranks = len(config.device_list)
    chunk_steps = ceil(config.batch_steps / (ranks * config.actors)) + config.envs_per_actor
    slots = config.actors * (2 if config.overlap_collect else 1)
    return ranks * RolloutShmRing.storage_bytes(slots, chunk_steps, config.model.max_tokens, config.model.max_actions)


class FastSTS2Trainer:
    def __init__(self, config: FastSTS2Config, runtime: STS2Runtime):
        self.config, self.runtime = config, runtime

    def run(self):
        devices = self.config.device_list
        if devices[0] != "cpu" and (not torch.cuda.is_available() or
                                   max(torch.device(d).index for d in devices) >= torch.cuda.device_count()):
            raise ValueError("The requested CUDA devices are unavailable")
        if Path("/dev/shm").is_dir():
            required = _rollout_storage(self.config)
            available = shutil.disk_usage("/dev/shm").free
            if required > available:
                raise ValueError(f"STS2 rollout requires {required:,} bytes of /dev/shm, but only {available:,} are free")
        if self.config.remote_port:
            from .sts2_remote import read_token

            read_token(self.config.remote_token_file)
        directory = Path(self.config.run_dir)
        _starting_run(self.config, directory, self.runtime)
        if len(devices) == 1:
            _rank_main(0, 1, self.config, self.runtime)
        else:
            from tempfile import TemporaryDirectory

            with TemporaryDirectory(prefix="opensts-ddp-") as rendezvous:
                url = (Path(rendezvous) / "store").as_uri()
                torch.multiprocessing.spawn(_rank_main, args=(len(devices), self.config, self.runtime, url),
                                            nprocs=len(devices), join=True)
        return directory / "latest.pt"
