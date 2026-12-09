<p align="center"><img src="assets/opensts-logo.png" alt="OpenSTS" width="400" /></p>

<p align="center"><strong>English</strong> | <a href="README_zh.md">简体中文</a></p>

# OpenSTS

OpenSTS is an MIT-licensed platform for reinforcement learning, search, and reproducible evaluation in deckbuilding roguelikes. Train against a local headless Slay the Spire 2 host or profile the bundled CPU sandbox.

**[Open the Live Public Cloudflare Monitor](https://rl.opensts-live.workers.dev)** · [Quickstart](#quickstart) · [Live A/B results](#live-ab-results) · [Architecture](#architecture)

![Three-panel OpenSTS benchmark comparing engine simulation, GPU training, and kernel and memory efficiency](assets/speedup_benchmark.svg)

| Measured workload | OpenSTS throughput | Comparison |
| --- | --- | --- |
| **STS2 engine simulation** | **1,284–1,426 steps/s per CPU core** | **3.3×** vs stock (392 steps/s), up to **13.9×** vs legacy (102 steps/s). **0 / 3,001** frame mismatches in the bit-exact parity check. |
| **End-to-end GPU training** | **4,774 steps/s/GPU** at `128×32` · **5,888 steps/s/GPU** at `96×32` | **6.4×–7.8×** vs legacy (751 steps/s/GPU). |
| **C++17 CPU sandbox** | **5.08M steps/s** | **88.3×** vs the Python sandbox, **0.155 µs** per snapshot `memcpy`, and **2.72×** warm parallel search vs cold workers with the baseline evaluation path. |

The CPU sandbox figures come from Apple Silicon. See [performance profiling](docs/performance-profiling.md) for workload and timing definitions.

## Live A/B Results

Each arm reached **~179M training steps over ~5 hours** on **4 GPUs**. Both arms use **48 fixed evaluation seeds** and select the highest-scoring legal action using exponentially averaged model weights (EMA).

![Live 48-seed greedy EMA evaluation curves for the AlphaDefect baseline and Increment 1 Failure-Driven Restart](assets/live_ab_curves.svg)

The chart plots 52 evaluations per arm, through the checkpoint at **176.5M training steps**.

| Evaluation metric | Arm A · Faithful AlphaDefect baseline | Arm B · Increment 1 + Failure-Restart |
| --- | ---: | ---: |
| Peak mean floor reached | 37.19 | **39.71** (+2.52 floors) |
| Act 2 reach | 87.5% | **93.8%** |
| Peak Act 3 reach | 50.0% | **60.4%** (+10.4 percentage points) |

**Arm A** uses the reference model, reward shaping, and a curriculum that mixes full runs with combat practice. **Arm B** keeps that setup and revisits fights the policy previously lost.

## Quickstart

### Install

From the repository root with **Python 3.11+**:

```sh
python -m pip install -e .
```

### Profile the CPU sandbox and STS2 engine

The bundled sandbox runs on CPU. The native profile builds the C++17 core on first use and needs `clang++` or `g++`.

```sh
opensts profile --pipeline all --steps 2000
opensts bench --tier tier2 --seeds 32 --policy heuristic
```

`profile` measures simulator and search throughput. `bench` evaluates a heuristic policy on 32 seeded Act 1 scenarios.

The STS2 commands use **a compatible local headless STS2 host**. In `runtime.json`, set `dotnet` and `dll` for your local runtime and host, and `game_dir` if your host needs it. Paths in the manifest resolve relative to the manifest file.

```sh
opensts profile-sts2 --runtime-manifest runtime.json --steps 2000
```

`profile-sts2` times stock and accelerated settings on matched scenario and action seeds and reports whether their decision traces agree.

### Launch Arm A · Faithful AlphaDefect Baseline Reproduction

The following launch examples use one CUDA GPU (`--devices 0`). Put your local `catalog.json` in `catalog/`. In Linux containers, allocate enough `/dev/shm` for the rollout buffers.

```sh
opensts train-sts2 --runtime-manifest runtime.json --catalog-dir catalog/ \
  --run-dir experiment/arm-a --devices 0 --compile --overlap-collect \
  --reproduction
```

The preset uses separate value estimates for combat and run decisions. By default, evaluation uses seeds `EVAL000` through `EVAL047`.

### Launch Arm B · Increment 1 (Failure-Driven Restart)

Use a separate run directory and add **exactly three experiment flags** to Arm A:

```sh
opensts train-sts2 --runtime-manifest runtime.json --catalog-dir catalog/ \
  --run-dir experiment/arm-b --devices 0 --compile --overlap-collect \
  --reproduction \
  --failure-restart-frac 0.25 --boss-loss-power 1.5 --failure-pool-size 512
```

| Flag | Effect |
| --- | --- |
| `--failure-restart-frac 0.25` | Gives each combat practice start a 25% chance of revisiting a saved loss when the pool has entries. |
| `--boss-loss-power 1.5` | Sets the sampling exponent to favor boss and elite losses. |
| `--failure-pool-size 512` | Sets the failure snapshot pool budget to 512 entries. |

### Resume after an interruption

Repeat the original launch command with the same options and run directory, then add `--resume latest`. Here is Arm B:

```sh
opensts train-sts2 --runtime-manifest runtime.json --catalog-dir catalog/ \
  --run-dir experiment/arm-b --devices 0 --compile --overlap-collect \
  --reproduction \
  --failure-restart-frac 0.25 --boss-loss-power 1.5 --failure-pool-size 512 \
  --resume latest
```

`latest.pt` points to the latest saved checkpoint. Resume restores model and EMA weights, optimizer state, training counters, and saved learner RNG state. Versioned checkpoints stay in `checkpoints/`.

Training picks up at the saved policy version and starts a fresh rollout.

### Open the W&B-style local dashboard & Insights

```sh
python -m opensts.viz.web.server --experiment-dir experiment \
  --arm 'Arm A=arm-a' --arm 'Arm B=arm-b'
```

Open [localhost:8765](http://127.0.0.1:8765). Append `--catalog-media catalog/media.json` to the command if you have a local JSON media catalog for Insights.

The dashboard reads each arm’s local `metrics.jsonl`, `eval.jsonl`, and `status.json`.

| Smoothed training and evaluation curves | Curriculum telemetry | Insights |
| --- | --- | --- |
| Compare both arms across checkpoints. | Inspect practice starts and failure restarts. | Explore card and relic pick rates, event choices, and encounter and death leaderboards. |

## Architecture

![OpenSTS full-stack architecture from simulation and rollouts to policy learning and evaluation](assets/architecture.svg)

### Zero-copy rollout handoff, double-buffered PPO

![Sequential versus double-buffered timeline showing rollout collection overlapping PPO updates](assets/pipeline_overlap.svg)

- **Engine → rollout.** Compact binary observations feed preallocated POSIX shared-memory buffers. Local actors and the learner share rollout rows without copying them at handoff.
- **Rollout → PPO.** Two buffers let actors collect the next batch while the learner updates on the current one. The measured configuration hid **100% of PPO update time** behind rollout collection.
- **Model → optimizer.** The entity Transformer uses scaled dot-product attention (SDPA), with Muon + AdamW for PPO updates. The measured `native32` SDPA and `torch.compile(fullgraph=True)` setup cut **PPO wall time by 9%–20%** and saved **5.5–8.2 GB of VRAM per GPU**.

## Documentation

| Guide | What it covers |
| --- | --- |
| [Algorithm taxonomy](docs/algorithm-taxonomy.md) | PPO, V-trace, search, imitation learning, and agent adapters |
| [Architecture](docs/architecture.md) | Simulator interfaces, observation formats, and learner data flow |
| [Performance profiling](docs/performance-profiling.md) | Matched workloads, timing methods, and local profiling |
| [Benchmarks and baselines](docs/benchmarks-and-baselines.md) | Seeded scenarios, evaluation tracks, and paired comparisons |

OpenSTS is released under the [MIT License](LICENSE). For game integration requirements and third-party attribution, see [NOTICE.md](NOTICE.md).
