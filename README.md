<p align="center"><img src="assets/opensts-logo.png" alt="OpenSTS" width="420" /></p>

<p align="center"><strong>English</strong> | <a href="README_zh.md">简体中文</a></p>

# OpenSTS

OpenSTS is an MIT-licensed Python platform for simulation, search, and reproducible evaluation in deckbuilding roguelikes. It includes a CPU sandbox, policy and value models, adapters for trainers and agents, and stratified benchmarks.

## Component Status

| Component | Status | Scope |
| --- | --- | --- |
| Environment & Curriculum Pipeline | **Ready** | Python sandbox, native C++17 vector core, subprocess host adapters, and backend-independent `UniformCurriculum` and `FailureDrivenRestartCurriculum` episode starts |
| Search Pipeline & Models | **Ready** | `WarmSearchPool`, frontier and rollout search with transposition deduplication and batched evaluation, `EntityActorCritic`, and `EntityTransformerActorCritic` with an optional HL-Gauss critic |
| Framework & Agent Adapters | **Ready** | `PufferVecAdapter`, `GymMaskableEnv` (`action_masks()` for SB3-contrib `MaskablePPO`), and `DecisionAgent` with `StructuredTextSerializer` for solvers and LLM/MCP agents |
| Stratified 4-Track Benchmarks & Paired Stats | **Ready** | Tier 1–3 suites, four evaluation tracks (`zero_search_greedy`, `test_time_search`, `pure_solver`, `llm_agent`), exact McNemar tests and paired bootstrap confidence intervals, and JSONL telemetry |
| RL Training Pipelines & Public Baselines | **In Development** | Full multi-node training harnesses, reproducible PPO / V-trace / BC / Teacher Replay benchmark curves, and a public leaderboard. Experimental learner modules are available in `opensts.algos`. |

## Architecture

![OpenSTS Architecture](assets/architecture.svg)

| Module | Responsibility |
| --- | --- |
| `opensts.env` | Observations, legal-action masks, vector buffers, host protocol, and replay equivalence checks |
| `opensts.env.curriculum` | Seed sampling and restarts from recorded failures |
| `opensts.algos.search`, `opensts.algos.search_pool` | Budgeted search, batched policy evaluation, and reusable backend state |
| `opensts.models` | Entity and entity Transformer models for action scores and value estimates |
| `opensts.algos.registry`, `opensts.algos.bc` | Algorithm discovery, evaluation track names, and supervised learning from expert actions (behavior cloning) |
| `opensts.trainers` | Vector and Gymnasium wrappers, agent interface, and text serialization |
| `opensts.bench`, `opensts.viz` | Benchmark suites, paired statistics, and telemetry stored as one JSON event per line |

See the [algorithm and training framework taxonomy](docs/algorithm-taxonomy.md) for the five architecture axes and the [architecture guide](docs/architecture.md) for the host protocol. See [performance profiling](docs/performance-profiling.md) for timing methods and [benchmarks and baselines](docs/benchmarks-and-baselines.md) for evaluation and reporting.

## Installation

Use Python 3.11 or newer. From the repository root, run:

```sh
pip install -e ".[dev]"
```

The Python sandbox runs on CPU. To use the optional native sandbox on macOS or Linux, install a C++17 compiler (`clang++` or `g++`). OpenSTS compiles the core on first use. The full profiling command and the Python example below use this core.

For the optional local STS2 adapter (`STS2CSharpBackend`), set `STS2_GAME_DIR` to your local game installation and `OPENSTS_STS2_HOST` to a separately supplied compatible C# host. The sandbox quickstart runs independently of that adapter.

## Quickstart

```sh
opensts profile --pipeline all --steps 20000
opensts bench --tier tier2 --seeds 32 --policy heuristic
opensts compare --a heuristic --b random --tier tier2 --seeds 32
```

These commands profile both accelerated pipelines, evaluate the heuristic on 32 Act 1 scenarios, and compare it with random legal actions on the same 32 scenarios. The standard suite uses 256 fixed scenario seeds balanced by difficulty. Use 512 or more when the expected difference calls for more scenarios. Win comparisons use the exact McNemar test, and 95% confidence intervals resample scenario pairs within each difficulty stratum.

The Python example steps two native environments, steps two sandbox subprocesses through `PipelinedVecEnv`, then extends a search by one action so `WarmSearchPool` can reuse the previous state.

```python
from contextlib import ExitStack
import sys

from opensts.algos.search import SearchBudget
from opensts.algos.search_pool import WarmSearchPool
from opensts.bench.runner import HeuristicPolicy
from opensts.env.backends.native_sandbox import NativeVecEnv
from opensts.env.backends.rust_core import RustCoreBackend
from opensts.env.backends.sandbox import SandboxBackend
from opensts.env.base import PipelinedVecEnv
from opensts.env.types import SeedConfig

seeds = [SeedConfig(7), SeedConfig(8)]
with NativeVecEnv(2) as env:
    obs = env.reset(seeds)
    env.step(obs.legal_mask.int().argmax(dim=1).tolist())

# OpenSTS's synthetic sandbox host measures local subprocess transport.
command = [sys.executable, "-m", "opensts.bench._profile_host", "0"]
with ExitStack() as stack:
    hosts = [stack.enter_context(RustCoreBackend(command)) for _ in seeds]
    env = PipelinedVecEnv(hosts)
    obs = env.reset(seeds)
    env.step(obs.legal_mask.int().argmax(dim=1).tolist())

policy = HeuristicPolicy().scores
budget = SearchBudget(max_steps=64, horizon=3, particles=1)
with WarmSearchPool(SandboxBackend, workers=2) as pool:
    first = pool.search_parallel(seeds[0], (), policy, budget)
    second = pool.search_parallel(seeds[0], (first.action,), policy, budget)
    print(f"Next action: {second.action}, workers reusing state: {second.timing.incremental_hits}")
```

## Measured Pipeline Benchmarks

These are previously recorded measurements from the bundled sandbox on Apple Silicon. The subprocess profile used four local synthetic hosts with a 1 ms delay per step. The search profile used matched sandbox scenarios, action histories, seeds, and search limits.

| Workload | Measured result | Comparison |
| --- | --- | --- |
| Native vector stepping, 32 environments | **5,082,269 steps/s**, **88.26×** | C++17 sandbox vs Python sandbox under the same batched step and reset workload |
| Pipelined stepping, four local hosts | **4.04×** throughput | Concurrent vs serial requests to the same synthetic hosts |
| Native snapshot `memcpy` | **0.155 µs** per copy | Raw C API copy of a 216-byte state record |
| Frontier search | **2.21×** speedup, **645 → 132** model forward calls | State deduplication and batched evaluation vs single-observation evaluation without deduplication |
| Four-worker warm parallel search | **2.72×** speedup, **168 → 4** setup replay steps | Warm workers with batched evaluation and deduplication vs cold workers with the baseline evaluation path |

## Roadmap (In Development)

- Document full training pipelines for Masked PPO with Muon and EMA weights, V-trace / IMPALA, behavior cloning, and Decoupled Teacher Replay. Validate multi-node training and publish reproducible RL baselines and a leaderboard.
- Run multi-node benchmarks against real STS2 hosts and check that matched actions and seeds produce equivalent observations and outcomes.
- Integrate a Rust rules core with the environment pipeline and validate replay equivalence.

## License & Notice

OpenSTS is licensed under the [MIT License](LICENSE). See the [third-party notice](NOTICE.md) for attribution and the terms of the optional local game integration.
