"""Command-line wiring for the compact STS2 pipeline."""

import argparse
from dataclasses import asdict, fields, replace
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np

from ..env.backends.sts2_csharp import STS2BinaryConfig, STS2BinaryHost, STS2Runtime
from ..models.sts2_entity_transformer import STS2ModelConfig
from .fast_ddp_trainer import COMPILE_MODES, LR_SCHEDULES, REMOTE_INFERENCE_MODES, FastSTS2Config, FastSTS2Trainer
from .sts2_curriculum import validate_boss_act_probs
from .sts2_rollout import status_of

_RUNTIME_KEYS = ("runtime_manifest", "dotnet", "dll", "game_dir")
_MODEL_DIMENSIONS = ("max_tokens", "max_actions")
_VALUE_DISTRIBUTION = ("value_bins", "value_min", "value_max", "value_sigma")
_MODEL_SWITCHES = ("dual_value_heads", "macro_attend", "future_head", "fh_detach", "future_content",
                   "obs_v16", "obs_v17", "obs_v18", "obs_v19", "obs_coop")


def _runtime_options(parser):
    for option in _RUNTIME_KEYS:
        parser.add_argument(f"--{option.replace('_', '-')}")


def _boss_act_probs(value):
    try:
        return validate_boss_act_probs(tuple(float(part) for part in value.split(",")))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "expected three comma-separated, finite nonnegative weights with a positive sum") from exc


def add_sts2_commands(commands):
    train = commands.add_parser("train-sts2", help="train an STS2 policy using compact binary observations")
    train.add_argument("--config", type=Path)
    train.add_argument("--resume", help="resume from a checkpoint path or 'latest' in the run directory")
    train.add_argument("--init-from", help="initialize from pretrained weights without restoring optimizer state")
    train.add_argument("--content-table", dest="content_table_path", help="PyTorch file with vocabulary features")
    train.add_argument("--players", type=int, help="number of players per host (default: 1)")
    _runtime_options(train)
    for name in ("run_dir", "devices", "eval_seeds", "remote_bind", "remote_token_file"):
        train.add_argument(f"--{name.replace('_', '-')}")
    train.add_argument("--catalog-path", "--catalog-dir", dest="catalog_path",
                       help="game catalog JSON file or containing directory")
    for name in ("actors", "envs_per_actor", "batch_steps", "minibatch", "epochs", "total_steps", "eval_runs",
                 "eval_envs", "seed", "action_seed", "failure_pool_size", "max_episode_steps", "remote_port",
                 "remote_actors", "grad_accum", "fast_reset_reuse", "opt_warmup", "max_steps_combat",
                 "stall_turns", "act_start_pool"):
        train.add_argument(f"--{name.replace('_', '-')}", type=int)
    for name in ("gamma", "gae_lambda", "macro_lam", "clip_ratio", "value_coef", "entropy_coef", "target_kl", "max_grad_norm",
                 "adam_lr", "muon_lr", "ema_decay", "eval_every_s", "failure_restart_frac", "boss_loss_power",
                 "worker_timeout", "coalesce_ms", "run_fraction", "ent_coef_macro", "muon_momentum", "fh_loss_coef",
                 "boss_fraction", "act1_fraction", "act2_fraction", "act3_fraction", "mix_fraction",
                 "act1_elite_share", "act2_elite_share", "act3_elite_share", "mix_elite_share", "boss_real_share",
                 "lr_min_ratio", "second_boss_share"):
        train.add_argument(f"--{name.replace('_', '-')}", type=float)
    train.add_argument("--lr-schedule", choices=LR_SCHEDULES)
    train.add_argument("--boss-act-probs", type=_boss_act_probs, metavar="ACT1,ACT2,ACT3",
                       help="relative boss sampling weights for the three acts")
    train.add_argument("--max-tokens", type=int, help="maximum entity tokens per decision (default: 192)")
    train.add_argument("--max-actions", type=int, help="maximum candidate actions per decision (default: 48)")
    train.add_argument("--value-bins", type=int, help="number of HL-Gauss value bins (0 keeps scalar values)")
    train.add_argument("--value-min", type=float, help="lower edge of the HL-Gauss value range")
    train.add_argument("--value-max", type=float, help="upper edge of the HL-Gauss value range")
    train.add_argument("--value-sigma", type=float, help="standard deviation of the HL-Gauss value targets")
    train.add_argument("--clip-high", type=float, help="upper PPO clipping margin (defaults to --clip-ratio)")
    train.add_argument("--compile-mode", choices=COMPILE_MODES)
    train.add_argument("--remote-inference", choices=REMOTE_INFERENCE_MODES,
                       help="where remote collectors run policy inference (default: auto)")
    for name in ("compile", "bf16", "compact_obs", "async_collect", "overlap_collect", "reproduction",
                 "shaped_rewards", "muon_nesterov", "loop_cut", "minibatch_kl_guard", "adaptive_curriculum",
                 "two_clock_gae", "combat_fight_boot", "combat_fight_boot_map", "combat_fight_center", "split_adv_norm",
                 *_MODEL_SWITCHES):
        train.add_argument(f"--{name.replace('_', '-')}", action=argparse.BooleanOptionalAction, default=None)
    collect = commands.add_parser("collect-sts2", help="collect compact STS2 rollouts for a remote learner")
    _runtime_options(collect)
    collect.add_argument("--host", default="127.0.0.1")
    collect.add_argument("--port", type=int, required=True)
    collect.add_argument("--token-file", type=Path, required=True)
    collect.add_argument("--actors", type=int, default=1)
    collect.add_argument("--world-size", type=int, default=1, help="number of learner ranks on consecutive ports")
    collect.add_argument("--envs-per-actor", type=int)
    collect.add_argument("--connect-timeout", type=float, default=15)
    profile = commands.add_parser("profile-sts2", help="compare stock STS2 and turbo switches on matched actions")
    _runtime_options(profile)
    profile.add_argument("--steps", type=int, default=2000)
    profile.add_argument("--seed", type=int, default=7)
    profile.add_argument("--action-seed", type=int, default=1193)
    profile.add_argument("--observe-phases", action=argparse.BooleanOptionalAction, default=True)


def _train_args(args):
    options = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    if not isinstance(options, dict):
        raise ValueError("STS2 training configuration must be a JSON object")
    runtime = {key: getattr(args, key) or options.pop(key, None) for key in _RUNTIME_KEYS}
    for key in _RUNTIME_KEYS:
        options.pop(key, None)
    if args.config:
        for key in ("runtime_manifest", "dll", "game_dir", "dotnet"):
            if runtime[key] and getattr(args, key) is None and (key != "dotnet" or "/" in runtime[key]):
                runtime[key] = args.config.resolve().parent / Path(runtime[key]).expanduser()
        for key in ("catalog_path", "init_from", "content_table_path"):
            if options.get(key) is not None and getattr(args, key) is None:
                options[key] = str(args.config.resolve().parent / Path(options[key]).expanduser())
    try:
        binary = STS2BinaryConfig(**options.pop("binary", {}))
        model_options = options.pop("model", {})
        if not isinstance(model_options, dict):
            raise ValueError("STS2 model configuration must be a JSON object")
        model_options.update({key: getattr(args, key) for key in (*_MODEL_DIMENSIONS, *_MODEL_SWITCHES, *_VALUE_DISTRIBUTION)
                              if getattr(args, key) is not None})
        if args.compact_obs is not None:
            binary = replace(binary, compact_observation=args.compact_obs)
        if args.fast_reset_reuse is not None:
            binary = replace(binary, fast_reset_reuse=args.fast_reset_reuse)
        if args.players is not None:
            binary = replace(binary, players=args.players)
        for item in fields(FastSTS2Config):
            value = getattr(args, item.name, None)
            if value is not None:
                options[item.name] = value
        if options.get("reproduction", False):
            defaults = STS2ModelConfig()
            model = STS2ModelConfig.reproduction(**(
                {key: getattr(defaults, key) for key in _MODEL_DIMENSIONS} | model_options))
        else:
            model = STS2ModelConfig(**model_options)
        config = FastSTS2Config(**options, binary=binary, model=model)
    except TypeError as exc:
        raise ValueError(f"Invalid STS2 training configuration: {exc}") from exc
    return config, STS2Runtime.resolve(runtime["runtime_manifest"], runtime["dotnet"], runtime["dll"], runtime["game_dir"])


def _profile_trial(runtime, config, steps, seed, action_seed, observe_phases):
    rng = np.random.default_rng(action_seed)
    trace = hashlib.sha256()
    started = monotonic()
    with STS2BinaryHost(runtime, config) as host:
        frame = host.reset(str(seed))
        host.timing(clear=True, observe_phases=observe_phases)
        trace.update(frame.header.tobytes())
        ready = monotonic()
        episodes = 0
        episode_steps = 0
        for index in range(steps):
            if not frame.num_actions:
                raise ValueError("The STS2 profile host returned a decision without legal actions")
            action = int(rng.integers(frame.num_actions))
            frame = host.step(action)
            episode_steps += 1
            trace.update(action.to_bytes(4, "little"))
            trace.update(frame.header.tobytes())
            _, end = status_of(frame, episode_steps, 10000)
            if end:
                episodes += 1
                episode_steps = 0
                if index + 1 < steps:
                    frame = host.reset(str(seed + episodes))
                    trace.update(frame.header.tobytes())
        elapsed = monotonic() - ready
        timing = host.timing(observe_phases=observe_phases)
    return {"startup_s": ready - started, "elapsed_s": elapsed, "steps_per_s": steps / elapsed,
            "episodes": episodes, "observe_phases": observe_phases, "trace": trace.hexdigest(), "timing": timing}


def profile_sts2(runtime, steps, seed, action_seed, observe_phases):
    if steps < 1:
        raise ValueError("STS2 profiling requires at least one step")
    turbo = STS2BinaryConfig()
    stock = turbo.stock()
    result = {"stock": [], "turbo": []}
    for name, binary in (("stock", stock), ("turbo", turbo), ("turbo", turbo), ("stock", stock)):
        result[name].append(_profile_trial(runtime, binary, steps, seed, action_seed, False))
    matched = len({trial["trace"] for trials in result.values() for trial in trials}) == 1
    output = {"steps_per_trial": steps, "seed": seed, "action_seed": action_seed, "matched_trace": matched,
              "trials": result, "flags": {"stock": asdict(stock), "turbo": asdict(turbo)}}
    if matched:
        output["speedup"] = sum(row["elapsed_s"] for row in result["stock"]) / sum(row["elapsed_s"] for row in result["turbo"])
    if observe_phases:
        output["observe_phases"] = {name: _profile_trial(runtime, binary, steps, seed, action_seed, True)
                                    for name, binary in (("stock", stock), ("turbo", turbo))}
    return output


def dispatch_sts2(args):
    if args.command == "train-sts2":
        config, runtime = _train_args(args)
        print(FastSTS2Trainer(config, runtime).run())
        return
    runtime = STS2Runtime.resolve(*(getattr(args, key) for key in _RUNTIME_KEYS))
    if args.command == "profile-sts2":
        print(json.dumps(profile_sts2(runtime, args.steps, args.seed, args.action_seed, args.observe_phases), allow_nan=False))
    else:
        from .sts2_remote import run_collector

        run_collector(args.host, args.port, args.token_file, runtime, args.actors, args.envs_per_actor,
                      args.connect_timeout, world_size=args.world_size)
