"""Paired evaluation with explicit sampling conditions and checkpoint identity."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Callable, Literal, Protocol, Sequence

import numpy as np
import torch

from ..env.base import EnvBackend, tensor_observation
from ..env.types import Observation, SeedConfig
from ..models.entity_net import EntityActorCritic, EntityNetConfig
from .stats import PairedStats, paired_statistics
from .suites import Scenario

Mode = Literal["greedy", "sampled"]
Weights = Literal["raw", "ema"]


class Policy(Protocol):
    name: str
    mode: Mode
    weights: Weights | None

    def choose(self, obs: Observation, rng: np.random.Generator) -> int: ...


class RandomPolicy:
    name = "random"
    mode: Mode = "sampled"
    weights = None

    def choose(self, obs: Observation, rng: np.random.Generator) -> int:
        return int(rng.choice(np.flatnonzero(obs.legal_mask)))


class HeuristicPolicy:
    name = "heuristic"
    mode: Mode = "greedy"
    weights = None

    def scores(self, obs: Observation) -> tuple[np.ndarray, float]:
        cand = obs.candidates
        if obs.macro_mask:
            score = 1.4 * cand[:, 9] + 0.5 * cand[:, 10] + 0.3 * cand[:, 13] + 2 * cand[:, 21]
            score = score + 0.25 * cand[:, 7] + 0.2 * cand[:, 5]
        else:
            score = (4 * cand[:, 9] + 0.65 * cand[:, 11] + 0.5 * cand[:, 12] + 0.6 * cand[:, 13]
                     + 1.4 * cand[:, 18] + 4 * cand[:, 16] - 2 * cand[:, 19] - 1.4 * cand[:, 3]
                     - 0.4 * cand[:, 8] - 0.05 * cand[:, 2])
            score = score + 0.35 * cand[:, 14] + 0.025 * cand[:, 1]
        value = float(obs.context[2] + 0.8 * (1 - obs.context[5]))
        return np.asarray(score, dtype=np.float32), value

    def choose(self, obs: Observation, rng: np.random.Generator) -> int:
        return int(np.where(obs.legal_mask, self.scores(obs)[0], -np.inf).argmax())


class ModelPolicy:
    def __init__(self, model: EntityActorCritic, *, mode: Mode = "greedy", weights: Weights = "raw",
                 name: str = "model") -> None:
        if mode not in ("greedy", "sampled") or weights not in ("raw", "ema"):
            raise ValueError("Invalid policy mode or weight identity")
        self.model, self.mode, self.weights, self.name = model.eval(), mode, weights, name
        self.device = next(model.parameters()).device

    @torch.inference_mode()
    def scores(self, obs: Observation) -> tuple[np.ndarray, float]:
        output = self.model(tensor_observation(obs).to(self.device))
        return output.logits[0].cpu().numpy(), float(output.value[0])

    def choose(self, obs: Observation, rng: np.random.Generator) -> int:
        scores, _ = self.scores(obs)
        if self.mode == "greedy":
            return int(scores.argmax())
        legal = np.flatnonzero(obs.legal_mask)
        scores = scores[legal].astype(np.float64)
        probs = np.exp(scores - scores.max())
        return int(rng.choice(legal, p=probs / probs.sum()))

    @classmethod
    def load(cls, checkpoint: str | Path, *, weights: Weights = "ema", mode: Mode = "greedy") -> "ModelPolicy":
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state.get("format_version") != 1:
            raise ValueError("Unsupported OpenSTS checkpoint format")
        model = EntityActorCritic(EntityNetConfig(**state["model_config"]))
        model.load_state_dict(state["ema"]["shadow"] if weights == "ema" else state["raw"])
        return cls(model, mode=mode, weights=weights, name=str(Path(checkpoint)))


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    stratum: str
    seeds: SeedConfig
    win: bool
    floor: int
    steps: int
    reward: float
    truncated: bool


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    tier: str
    policy: str
    mode: Mode
    weights: Weights | None
    episodes: tuple[EpisodeResult, ...]

    @property
    def win_rate(self) -> float:
        return float(np.mean([ep.win for ep in self.episodes]))

    @property
    def mean_floor(self) -> float:
        return float(np.mean([ep.floor for ep in self.episodes]))

    def summary(self) -> dict[str, object]:
        strata = {}
        for name in dict.fromkeys(ep.stratum for ep in self.episodes):
            group = [ep for ep in self.episodes if ep.stratum == name]
            strata[name] = {"episodes": len(group), "win_rate": float(np.mean([ep.win for ep in group])),
                            "mean_floor": float(np.mean([ep.floor for ep in group]))}
        return {"tier": self.tier, "policy": self.policy, "mode": self.mode, "weights": self.weights,
                "episodes": len(self.episodes), "win_rate": self.win_rate, "mean_floor": self.mean_floor,
                "strata": strata}


@dataclass(frozen=True, slots=True)
class Comparison:
    a: BenchmarkResult
    b: BenchmarkResult
    paired: PairedStats

    def to_json(self) -> str:
        return json.dumps({"a": self.a.summary(), "b": self.b.summary(), "paired": asdict(self.paired),
                           "a_episodes": [asdict(ep) for ep in self.a.episodes],
                           "b_episodes": [asdict(ep) for ep in self.b.episodes]}, indent=2, allow_nan=False)

    def to_markdown(self) -> str:
        p = self.paired
        a, b = self.a, self.b
        return (f"# {a.tier} paired benchmark ({p.pairs} scenarios)\n\n"
                "| Side | Policy | Action mode | Weights | Win rate | Mean floors cleared |\n"
                "| --- | --- | --- | --- | ---: | ---: |\n"
                f"| A | {a.policy.replace('|', '∣')} | {a.mode} | {a.weights or '—'} | {a.win_rate:.1%} | {a.mean_floor:.3f} |\n"
                f"| B | {b.policy.replace('|', '∣')} | {b.mode} | {b.weights or '—'} | {b.win_rate:.1%} | {b.mean_floor:.3f} |\n\n"
                f"A − B win rate **{100*p.win_rate_diff:+.2f} pp** "
                f"(95% paired CI [{100*p.win_ci[0]:+.2f}, {100*p.win_ci[1]:+.2f}] pp).  \n"
                f"A − B floors **{p.floor_diff:+.3f}** "
                f"(95% paired CI [{p.floor_ci[0]:+.3f}, {p.floor_ci[1]:+.3f}]).  \n"
                f"A-only wins {p.mcnemar.a_only} · B-only wins {p.mcnemar.b_only} · "
                f"Both win {p.both_win} · Both lose {p.both_lose}.  \n"
                f"Floors ahead/tied/behind {p.floor_ahead}/{p.floor_tied}/{p.floor_behind}.  \n"
                f"Two-sided exact McNemar p = {p.mcnemar.p_value:.6g}.\n")


class BenchmarkRunner:
    def evaluate(self, policy: Policy, scenarios: Sequence[Scenario], *,
                 backend_factory: Callable[[Scenario], EnvBackend] | None = None) -> BenchmarkResult:
        if not scenarios or any(s.tier != scenarios[0].tier for s in scenarios):
            raise ValueError("Benchmark scenarios must belong to one nonempty tier")
        episodes = []
        for scenario in scenarios:
            rng = np.random.default_rng(scenario.seeds.action_seed)
            with (backend_factory(scenario) if backend_factory is not None else scenario.backend()) as env:
                # Only the scenario seed drives simulator state. Search and actions have their own RNGs.
                obs = env.reset(SeedConfig(scenario.seeds.scenario_seed))
                total = 0.0
                reset_policy = getattr(policy, "reset_episode", None)
                if reset_policy is not None:
                    reset_policy(env, scenario.seeds.search_seed)
                try:
                    while obs.legal_mask.any():
                        action = policy.choose(obs, rng)
                        result = env.step(action)
                        obs = result.obs
                        total += result.reward
                        if result.terminated or result.truncated:
                            episodes.append(EpisodeResult(scenario.stratum_name, scenario.seeds, bool(result.info["win"]),
                                                          int(result.info["floor"]), obs.step_id, total, result.truncated))
                            break
                    else:
                        raise RuntimeError("Backend returned no legal action before a terminal result")
                finally:
                    finish_policy = getattr(policy, "finish_episode", None)
                    if finish_policy is not None:
                        finish_policy()
        return BenchmarkResult(scenarios[0].tier, policy.name, policy.mode, policy.weights, tuple(episodes))

    def compare(self, a: Policy, b: Policy, scenarios: Sequence[Scenario], *,
                backend_factory: Callable[[Scenario], EnvBackend] | None = None) -> Comparison:
        report_a = self.evaluate(a, scenarios, backend_factory=backend_factory)
        report_b = self.evaluate(b, scenarios, backend_factory=backend_factory)
        a_rows, b_rows = report_a.episodes, report_b.episodes
        stats = paired_statistics([ep.win for ep in a_rows], [ep.win for ep in b_rows],
                                  [ep.floor for ep in a_rows], [ep.floor for ep in b_rows],
                                  strata=[scenario.stratum for scenario in scenarios])
        return Comparison(report_a, report_b, stats)
