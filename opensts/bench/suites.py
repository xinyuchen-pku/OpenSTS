"""Deterministic tier and stratum definitions for the bundled sandbox."""

from dataclasses import dataclass
import random

from ..env.backends.sandbox import SandboxBackend, Tier
from ..env.types import SeedConfig


@dataclass(frozen=True, slots=True)
class Scenario:
    tier: Tier
    stratum: int
    stratum_name: str
    seeds: SeedConfig

    def backend(self) -> SandboxBackend:
        return SandboxBackend(self.tier, stratum=self.stratum)


@dataclass(frozen=True, slots=True)
class BenchmarkSuite:
    tier: Tier
    name: str
    strata: tuple[str, str, str]

    def scenarios(self, n_seeds: int = 256, *, seed: int = 2026, action_seed: int = 1193,
                  search_seed: int = 709) -> tuple[Scenario, ...]:
        if n_seeds < 1:
            raise ValueError("Benchmark requires at least one seed")
        scenario_rng, action_rng, search_rng = random.Random(seed), random.Random(action_seed), random.Random(search_seed)
        scenario_seeds = scenario_rng.sample(range(2**63 - 1), n_seeds)
        return tuple(Scenario(self.tier, i % 3, self.strata[i % 3],
                              SeedConfig(scenario_seed, action_rng.getrandbits(63), search_rng.getrandbits(63)))
                     for i, scenario_seed in enumerate(scenario_seeds))


SUITES: dict[Tier, BenchmarkSuite] = {
    "tier1": BenchmarkSuite("tier1", "Combat Arena", ("standard", "strong", "boss")),
    "tier2": BenchmarkSuite("tier2", "Act 1 Sprint", ("standard", "strong", "hard")),
    "tier3": BenchmarkSuite("tier3", "Full Run", ("standard", "strong", "hard")),
}
