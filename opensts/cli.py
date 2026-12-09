"""Command-line entry points for sandbox training, evaluation, and profiling."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
from random import Random
import sys
from time import perf_counter
from typing import Literal, Sequence
from uuid import uuid4

import numpy as np
import torch

from . import __version__
from .algos.masked_ppo import MaskedPPOTrainer, PPOConfig
from .algos.trajectory import RolloutBuffer, RolloutStep
from .algos.vtrace_impala import VTraceConfig, VTraceLearner
from .bench.runner import BenchmarkRunner, HeuristicPolicy, Mode, ModelPolicy, Policy, RandomPolicy, Weights
from .bench.suites import SUITES
from .env.backends.sandbox import SandboxBackend, Tier
from .env.base import OpenSTSVecEnv
from .env.protocol import decode_observation, encode_observation
from .env.types import SeedConfig
from .models.entity_net import EntityActorCritic, EntityNetConfig
from .viz.telemetry import TelemetryWriter, inspect_run
from .trainers.sts2_cli import add_sts2_commands, dispatch_sts2

_ACTORS = 8
_UNROLL = 32


def sandbox_model() -> EntityActorCritic:
    env = SandboxBackend
    return EntityActorCritic(EntityNetConfig(env.entity_features, env.candidate_features,
                                            env.context_features, env.private_features, hidden=32))


def _policy(name: str, weights: Weights, mode: Mode) -> Policy:
    if name == "random":
        return RandomPolicy()
    if name == "heuristic":
        return HeuristicPolicy()
    return ModelPolicy.load(name, weights=weights, mode=mode)


def _print_json(value: object) -> None:
    print(json.dumps(value, allow_nan=False, sort_keys=True))


def _save_checkpoint(directory: Path, run_id: str, rows: int, state: dict[str, object]) -> Path:
    filename = f"{run_id}-step-{rows:08d}.pt"
    checkpoint = directory / filename
    with checkpoint.open("xb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    pointer = directory / f".latest-{run_id}-{rows}"
    pointer.symlink_to(filename)
    pointer.replace(directory / "latest.pt")
    return checkpoint


def train_sandbox(tier: Tier, steps: int, out: Path, *, algo: Literal["ppo", "vtrace"] = "ppo",
                  optimizer: Literal["muon", "adamw"] | None = None, seed: int = 7) -> Path:
    if steps < 1:
        raise ValueError("Training requires at least one step")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    episode_rng = Random(seed ^ 0x19B6)
    envs = [SandboxBackend(tier) for _ in range(min(_ACTORS, steps))]
    n = len(envs)
    action_rngs = [torch.Generator().manual_seed(seed + 1009 + index) for index in range(n)]
    vec = OpenSTSVecEnv(envs)
    vec.reset([SeedConfig(episode_rng.getrandbits(63)) for _ in envs])
    model = sandbox_model()
    learner = (MaskedPPOTrainer(model, PPOConfig(optimizer=optimizer or "muon")) if algo == "ppo"
               else VTraceLearner(model, VTraceConfig(optimizer=optimizer or "adamw")))
    out.mkdir(parents=True, exist_ok=True)
    latest = out / "latest.pt"
    if latest.exists() and not latest.is_symlink():
        raise ValueError("Output contains a stand-alone latest.pt checkpoint. Choose another output directory to preserve it.")
    if (out / "events.jsonl").exists():
        raise ValueError("Output already contains a run log. Choose another output directory to preserve the run.")
    telemetry = TelemetryWriter(out)
    run_id = uuid4().hex[:12]
    runner = BenchmarkRunner()
    scenarios = SUITES[tier].scenarios(24, seed=461)
    manifest = {"format_version": 1, "run_id": run_id, "algo": algo, "tier": tier, "steps": steps, "seed": seed,
                "actors": n, "unroll": _UNROLL, "learner_config": asdict(learner.config),
                "entrypoint": "opensts.cli:train_sandbox", "source_version": __version__,
                "purpose": "train and measure a sandbox policy on held-out scenarios",
                "model_config": asdict(model.config), "device": "cpu", "torch_threads": 1,
                "evaluation": {"mode": "greedy", "weights": "ema", "scenarios": [asdict(s) for s in scenarios]},
                "checkpoint_retention": "all versioned checkpoints; latest.pt is a symlink"}
    with (out / "run.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
    print(json.dumps(manifest | {"evaluation": {"mode": "greedy", "weights": "ema", "episodes": len(scenarios)}}),
          flush=True)

    def evaluate(rows: int) -> None:
        with learner.ema.average_parameters(model):
            result = runner.evaluate(ModelPolicy(model, weights="ema"), scenarios)
        telemetry.write("eval", steps=rows, **result.summary())

    evaluate(0)
    collected = 0
    while collected < steps:
        begin = perf_counter()
        rollout = RolloutBuffer()
        decisions = []
        for _ in range(min(_UNROLL, (steps - collected + n - 1) // n)):
            with torch.no_grad():
                obs = vec.tensors().clone()
                output = model(obs)
                dist = output.distribution()
                actions = torch.cat([torch.multinomial(dist.probs[i], 1, generator=action_rngs[i]) for i in range(n)])
                logp = dist.log_prob(actions)
                active = min(n, steps - collected)
                results = vec.step(actions[:active].tolist(), partial=active < n)
                next_obs = vec.tensors()
                next_values = model(next_obs).value
                terminated = torch.zeros(n, dtype=torch.bool)
                truncated = torch.zeros_like(terminated)
                rewards = torch.zeros(n)
                for i, result in enumerate(results):
                    terminated[i], truncated[i], rewards[i] = result.terminated, result.truncated, result.reward
                    decisions.append(dict(result.info))
                rollout.append(RolloutStep(obs, next_obs, actions, rewards, terminated, truncated, logp,
                                           torch.full((n,), learner.policy_version, dtype=torch.long), output.value,
                                           next_values, torch.arange(n) < active))
                for i, result in enumerate(results):
                    if result.terminated or result.truncated:
                        vec.reset_at(i, SeedConfig(episode_rng.getrandbits(63)))
                collected += active
        metrics = learner.update(rollout.batch(perf_counter() - begin))
        for decision in decisions:
            telemetry.write("decision", **decision)
        telemetry.write("metrics", steps=collected, **asdict(metrics))
        checkpoint = _save_checkpoint(out, run_id, collected, {
            "format_version": 1, "model_config": asdict(model.config), "learner_config": asdict(learner.config),
            "raw": model.state_dict(), "ema": learner.ema.state_dict(), "optimizer": learner.optimizer.state_dict(),
            "policy_version": learner.policy_version, "optimizer_steps": learner.optimizer_steps,
            "steps": collected, "algo": algo, "tier": tier, "torch_rng": torch.get_rng_state(),
            "action_rngs": [generator.get_state() for generator in action_rngs], "episode_rng": episode_rng.getstate(),
            "actors": [env.export_state() for env in envs],
        })
        print(f"steps={collected} optimizer_steps={metrics.optimizer_steps} accepted_sps={metrics.accepted_sps:.1f} "
              f"checkpoint={checkpoint.name}", flush=True)
    evaluate(collected)
    return latest


def profile_sandbox(steps: int) -> dict[str, object]:
    if steps < 1:
        raise ValueError("Profiling requires at least one step")
    env = SandboxBackend()
    policy = HeuristicPolicy()
    rng = np.random.default_rng(7)
    obs = env.reset(SeedConfig(0))
    capture_time = restore_time = encode_time = decode_time = 0.0
    resets = 0
    begin = perf_counter()
    for _ in range(steps):
        result = env.step(policy.choose(obs, rng))
        obs = result.obs
        if result.terminated or result.truncated:
            resets += 1
            obs = env.reset(SeedConfig(resets))
    elapsed = perf_counter() - begin
    for _ in range(min(steps, 1000)):
        start = perf_counter()
        snapshot = env.checkpoint()
        captured = perf_counter()
        obs = env.rewind(snapshot)
        restored = perf_counter()
        frame = encode_observation(obs)
        encoded = perf_counter()
        decode_observation(frame)
        decoded = perf_counter()
        capture_time += captured - start
        restore_time += restored - captured
        encode_time += encoded - restored
        decode_time += decoded - encoded
    return {"backend": "sandbox", "steps": steps, "episodes": resets, "elapsed_s": elapsed,
            "steps_per_s": steps / elapsed, "capture_s": capture_time, "restore_s": restore_time,
            "encode_s": encode_time, "decode_s": decode_time, "instrumented_iterations": min(steps, 1000)}


def _benchmark_args(parser: argparse.ArgumentParser, *, modes: bool = True) -> None:
    parser.add_argument("--tier", choices=tuple(SUITES), default="tier1")
    parser.add_argument("--seeds", type=int, default=256)
    parser.add_argument("--scenario-seed", type=int, default=2026)
    parser.add_argument("--action-seed", type=int, default=1193)
    parser.add_argument("--search-seed", type=int, default=709)
    if modes:
        parser.add_argument("--mode", choices=("greedy", "sampled"), default="greedy")
        parser.add_argument("--weights", choices=("ema", "raw"), default="ema")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="opensts", description="Training, search, and evaluation for deckbuilding roguelikes")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="train on the sandbox")
    train.add_argument("--algo", choices=("ppo", "vtrace"), default="ppo")
    train.add_argument("--tier", choices=tuple(SUITES), default="tier1")
    train.add_argument("--optimizer", choices=("muon", "adamw"))
    train.add_argument("--steps", type=int, default=2048)
    train.add_argument("--seed", type=int, default=7)
    train.add_argument("--out", type=Path, required=True)
    evaluate = commands.add_parser("eval", help="evaluate model weights on the sandbox")
    _benchmark_args(evaluate)
    evaluate.add_argument("--checkpoint", required=True)
    bench = commands.add_parser("bench", help="benchmark a sandbox policy")
    _benchmark_args(bench)
    bench.add_argument("--policy", choices=("random", "heuristic", "checkpoint"), default="random")
    bench.add_argument("--checkpoint")
    compare = commands.add_parser("compare", help="compare two policies on paired scenarios")
    _benchmark_args(compare)
    compare.add_argument("--a", required=True, help="random, heuristic, or a checkpoint path")
    compare.add_argument("--b", required=True, help="random, heuristic, or a checkpoint path")
    for side in ("a", "b"):
        compare.add_argument(f"--{side}-mode", choices=("greedy", "sampled"))
        compare.add_argument(f"--{side}-weights", choices=("ema", "raw"))
    compare.add_argument("--format", choices=("markdown", "json"), default="markdown")
    inspect = commands.add_parser("inspect", help="read metrics and decision telemetry")
    inspect.add_argument("--run-dir", type=Path, required=True)
    profile = commands.add_parser("profile", help="measure sandbox throughput or compare accelerated pipelines")
    profile.add_argument("--backend", choices=("sandbox",), default="sandbox")
    profile.add_argument("--steps", type=int, default=2000)
    profile.add_argument("--pipeline", choices=("env", "search", "all"),
                         help="profile the environment, search, or both accelerated pipelines")
    add_sts2_commands(commands)
    args = parser.parse_args(argv)
    try:
        if args.command in ("train-sts2", "collect-sts2", "profile-sts2"):
            dispatch_sts2(args)
        elif args.command == "train":
            print(train_sandbox(args.tier, args.steps, args.out, algo=args.algo, optimizer=args.optimizer, seed=args.seed))
        elif args.command == "inspect":
            print(inspect_run(args.run_dir))
        elif args.command == "profile":
            if args.pipeline is None:
                _print_json(profile_sandbox(args.steps))
            else:
                from .bench.profiling import profile_environment, profile_search

                report = {}
                if args.pipeline in ("env", "all"):
                    report["env"] = profile_environment(args.steps)
                if args.pipeline in ("search", "all"):
                    with torch.random.fork_rng(devices=[]):
                        torch.manual_seed(18)
                        report["search"] = profile_search(args.steps, sandbox_model())
                _print_json(report)
        else:
            torch.set_num_threads(1)
            scenarios = SUITES[args.tier].scenarios(args.seeds, seed=args.scenario_seed, action_seed=args.action_seed,
                                                   search_seed=args.search_seed)
            runner = BenchmarkRunner()
            if args.command == "compare":
                comparison = runner.compare(_policy(args.a, args.a_weights or args.weights, args.a_mode or args.mode),
                                            _policy(args.b, args.b_weights or args.weights, args.b_mode or args.mode), scenarios)
                print(comparison.to_json() if args.format == "json" else comparison.to_markdown(), end="\n")
            else:
                if args.command == "eval" or args.policy == "checkpoint":
                    if not args.checkpoint:
                        parser.error("--policy checkpoint requires --checkpoint")
                    policy = ModelPolicy.load(args.checkpoint, weights=args.weights, mode=args.mode)
                else:
                    policy = _policy(args.policy, args.weights, args.mode)
                result = runner.evaluate(policy, scenarios)
                _print_json(result.summary() | {"scenario_seed": args.scenario_seed, "action_seed": args.action_seed,
                                                 "search_seed": args.search_seed})
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        parser.exit(2, f"opensts: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
