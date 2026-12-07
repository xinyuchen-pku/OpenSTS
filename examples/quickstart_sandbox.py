"""Train a CPU policy, compare paired runs, and search one sandbox decision."""

from pathlib import Path
from tempfile import mkdtemp

from opensts.algos.search import AnytimeFrontierSearch, SearchBudget, ValueGuidedRolloutSearch
from opensts.bench.runner import BenchmarkRunner, HeuristicPolicy, ModelPolicy, RandomPolicy
from opensts.bench.suites import SUITES
from opensts.cli import train_sandbox


def main() -> None:
    runs = Path("runs")
    runs.mkdir(exist_ok=True)
    directory = Path(mkdtemp(prefix="sandbox-example-", dir=runs))
    checkpoint = train_sandbox("tier1", 2048, directory, optimizer="muon")
    policy = ModelPolicy.load(checkpoint, weights="ema", mode="greedy")
    scenarios = SUITES["tier1"].scenarios(32)
    runner = BenchmarkRunner()
    for opponent in (RandomPolicy(), HeuristicPolicy()):
        print(runner.compare(policy, opponent, scenarios).to_markdown())
    scenario = scenarios[0]
    env = scenario.backend()
    env.reset(scenario.seeds)
    for planner in (ValueGuidedRolloutSearch(), AnytimeFrontierSearch()):
        result = planner.search(env, policy.scores, SearchBudget(max_steps=96),
                                search_seed=scenario.seeds.search_seed)
        print(f"{type(planner).__name__} action={result.action} transitions={result.steps} "
              f"captures={result.captures} replay={result.replay_steps} fallback={result.fallback}")
    print(f"Checkpoints retained in {directory}")


if __name__ == "__main__":
    main()
