# OpenSTS

OpenSTS is an MIT-licensed Python platform for reinforcement learning and search in deckbuilding roguelikes. It ships an original playable sandbox, masked policy training, test-time search, and reproducible benchmarks. Slay the Spire 2 (STS2) is the first external integration target. The STS2 adapter connects to a separately supplied local C# host. The same protocol can support STS1 and native Rust or C++ simulators.

## Install

Use Python 3.11 or newer.

```sh
python -m pip install -e '.[dev]'
pytest -q
```

The sandbox runs on CPU and needs no commercial game installation. See [NOTICE.md](NOTICE.md) for game ownership, attribution, and the scope of bundled content.

## Quickstart

```sh
opensts profile --backend sandbox --steps 2000
opensts train --algo ppo --tier tier1 --optimizer muon --steps 2048 --out runs/ppo
opensts train --algo vtrace --tier tier1 --optimizer adamw --steps 2048 --out runs/vtrace
opensts eval --checkpoint runs/ppo/latest.pt --tier tier1 --seeds 32 --mode greedy --weights ema
opensts bench --tier tier2 --seeds 32 --policy heuristic
opensts compare --a runs/ppo/latest.pt --b random --tier tier1 --seeds 32
opensts inspect --run-dir runs/ppo
python examples/quickstart_sandbox.py
```

`train` expects a fresh run directory. Each update saves a versioned checkpoint with raw model weights, exponential moving average (EMA) weights, optimizer state, and actor and random-number-generator state. `latest.pt` links to the newest checkpoint. Existing versioned checkpoints are retained. The example and training tests create separate subdirectories under `runs/` and retain them after exit. Version 0.1.0 exposes checkpoint evaluation and stores training state, with no CLI resume command.

## Architecture

| Layer | Responsibility |
| --- | --- |
| `opensts.env` | Simulator interface, binary observations, action masks, vector buffers and adapters |
| `opensts.models` | Candidate-scoring policy, combat and macro heads, optional critic-only features and EMA |
| `opensts.algos` | PPO, V-trace, teacher replay, and bounded search |
| `opensts.bench` | Stratified scenario seeds, paired evaluation and confidence intervals |
| `opensts.viz` | Append-only JSONL metrics, evaluations and decisions |

For an STS2 host integration, set `STS2_GAME_DIR` to your installation and `OPENSTS_STS2_HOST` to the path of a compatible host. Instantiate `STS2CSharpBackend` in Python. The hosted protocol and candidate feature conventions are in [the architecture guide](docs/architecture.md). The included CLI trains and evaluates the sandbox. The Python backend and benchmark interfaces are the entry points for external hosts.

## Benchmarking

Tier 1 measures one combat. Tier 2 measures deck growth and rest choices across five encounters. Tier 3 measures a 15-encounter, three-act run. The default benchmark uses 256 scenarios balanced across difficulty strata. The 32-scenario quickstart checks that the pipeline runs. For comparisons, specify the weight version and action mode, pair scenario seeds, and report paired uncertainty for both win rate and floors cleared. See [benchmarks and baselines](docs/benchmarks-and-baselines.md) and [performance profiling](docs/performance-profiling.md).

## Contributing

Run `pytest -q` and the quickstart before proposing a change. Include the game or simulator version, feature schema, seeds, and action tape for a backend parity report. For throughput changes, record device layout, phase timings and accepted rows per second under equivalent workloads. Use original content and synthetic fixtures. Keep commercial game files, extracted catalogs and vocabulary, and local environment files outside contributions.

## Environment and search performance

```bash
opensts profile --pipeline all --steps 20000
```

`PipelinedVecEnv` overlaps requests to multiple simulator subprocesses. `NativeVecEnv` runs the original sandbox rules in a C++17 core that writes observations directly to contiguous NumPy buffers. It compiles on first use with `clang++` or `g++`.

`WarmSearchPool` reuses backend processes and replays only the new actions when the next search extends a cached action tape. `AnytimeFrontierSearch` reuses successors of equivalent states, and `batched_policy_adapter` evaluates multiple observations in one model call. The [performance guide](docs/performance-profiling.md) explains the measurements and configuration.
