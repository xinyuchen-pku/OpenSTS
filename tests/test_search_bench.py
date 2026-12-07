from dataclasses import replace
import json

import numpy as np
import pytest

from opensts.algos.search import AnytimeFrontierSearch, SearchBudget, ValueGuidedRolloutSearch
from opensts.bench.runner import BenchmarkRunner, HeuristicPolicy, RandomPolicy
from opensts.bench.stats import mcnemar, minimum_detectable_effect, paired_bootstrap, paired_statistics, required_pairs
from opensts.bench.suites import SUITES
from opensts.env.backends.sandbox import SandboxBackend
from opensts.env.protocol import encode_observation
from opensts.env.types import SeedConfig


@pytest.mark.parametrize("planner", [ValueGuidedRolloutSearch(), AnytimeFrontierSearch()])
def test_search_respects_budget_and_restores_state(planner):
    env = SandboxBackend()
    obs = env.reset(SeedConfig(8))
    initial = encode_observation(obs)
    policy = HeuristicPolicy()
    budget = SearchBudget(max_steps=72, horizon=4, particles=2, capture_every=4)
    result = planner.search(env, policy.scores, budget, search_seed=15)
    assert obs.legal_mask[result.action] and not result.fallback
    assert 0 < result.steps <= budget.max_steps and result.captures >= 1
    assert result == planner.search(env, policy.scores, budget, search_seed=15)
    assert encode_observation(env.observe()) == initial
    empty = planner.search(env, policy.scores, SearchBudget(max_steps=0))
    assert empty.fallback and empty.steps == 0 and obs.legal_mask[empty.action]
    if isinstance(planner, AnytimeFrontierSearch):
        assert result.replay_steps > 0
        dense = planner.search(env, policy.scores, replace(budget, capture_every=1), search_seed=15)
        assert dense.replay_steps == 0 and dense.captures > result.captures


def test_frontier_resource_pruning():
    env = SandboxBackend()
    env.reset(SeedConfig(19))
    # Deliberately group all same-depth states to exercise Pareto pruning.
    planner = AnytimeFrontierSearch(lambda _: (0, (0.0,)))
    result = planner.search(env, HeuristicPolicy().scores,
                            SearchBudget(max_steps=180, horizon=4, particles=1, beam_width=4))
    assert result.pruned > 0


@pytest.mark.parametrize("tier", SUITES)
def test_three_tier_bench_and_seed_separation(tier):
    suite = SUITES[tier]
    assert len(suite.scenarios()) == 256
    scenarios = suite.scenarios(6, seed=2, action_seed=3, search_seed=4)
    changed = suite.scenarios(6, seed=2, action_seed=10, search_seed=20)
    assert [s.stratum for s in scenarios] == [0, 1, 2, 0, 1, 2]
    assert [s.seeds.scenario_seed for s in scenarios] == [s.seeds.scenario_seed for s in changed]
    assert all(a.seeds.action_seed != b.seeds.action_seed for a, b in zip(scenarios, changed, strict=True))
    assert all(a.seeds.search_seed != b.seeds.search_seed for a, b in zip(scenarios, changed, strict=True))
    runner = BenchmarkRunner()
    heuristic = HeuristicPolicy()
    a = runner.evaluate(heuristic, scenarios)
    b = runner.evaluate(heuristic, changed)
    assert [(x.win, x.floor, x.steps) for x in a.episodes] == [(x.win, x.floor, x.steps) for x in b.episodes]
    assert a.win_rate <= 1 and len(a.summary()["strata"]) == 3
    comparison = runner.compare(heuristic, RandomPolicy(), scenarios)
    record = json.loads(comparison.to_json())
    assert record["paired"]["pairs"] == 6 and record["a"]["mode"] == "greedy"
    assert record["a_episodes"][0]["seeds"] == record["b_episodes"][0]["seeds"]
    assert "McNemar" in comparison.to_markdown()


def test_mcnemar_bootstrap_and_power():
    assert mcnemar(0, 0).p_value == 1.0
    assert mcnemar(3, 7).p_value == pytest.approx(0.34375)
    assert mcnemar(7, 3, "continuity").p_value == pytest.approx(0.34278, abs=1e-5)
    assert mcnemar(1000, 1000).p_value == 1
    assert paired_bootstrap([1, -1], strata=[0, 1]) == (0.0, 0.0)
    assert paired_bootstrap([3, 3, 3]) == (3.0, 3.0)
    stats = paired_statistics([True, True, False, False], [False, True, False, True], [2, 2, 0, 1], [1, 2, 0, 2])
    assert stats.win_rate_diff == 0 and stats.floor_diff == 0
    assert (stats.floor_ahead, stats.floor_behind, stats.floor_tied) == (1, 1, 2)
    assert (stats.mcnemar.a_only, stats.mcnemar.b_only, stats.both_win, stats.both_lose) == (1, 1, 1, 1)
    size = required_pairs(0.04, 0.20)
    assert size == 982 and minimum_detectable_effect(size, 0.20) <= 0.04
