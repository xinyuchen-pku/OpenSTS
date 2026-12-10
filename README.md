<p align="center"><img src="assets/opensts-logo.png" alt="OpenSTS" width="400" /></p>

<p align="center"><strong>English</strong> | <a href="README_zh.md">简体中文</a></p>

# OpenSTS

OpenSTS is an MIT-licensed platform for reinforcement learning, search, and reproducible evaluation in deckbuilding roguelikes. Train against a local headless Slay the Spire 2 host or profile the bundled CPU sandbox.

**[Open the OpenSTS Training Hub (Live Cloudflare Monitor)](https://rl.opensts-live.workers.dev)** · [Quickstart](#quickstart) · [500M-Step Results](#500m-step-ablation-results) · [Architecture](#architecture)

![Three-panel OpenSTS benchmark comparing engine simulation, GPU training, and kernel and memory efficiency](assets/speedup_benchmark.svg)

| Measured workload | OpenSTS throughput | Comparison |
| --- | --- | --- |
| **STS2 engine simulation** | **1,284–1,426 steps/s per CPU core** | **3.3×** vs stock (392 steps/s), up to **13.9×** vs legacy (102 steps/s). **0 / 3,001** frame mismatches in the bit-exact parity check. |
| **End-to-end GPU training** | **4,774 steps/s/GPU** at `128×32` · **5,888 steps/s/GPU** at `96×32` | **6.4×–7.8×** vs legacy (751 steps/s/GPU). |
| **C++17 CPU sandbox** | **5.08M steps/s** | **88.3×** vs the Python sandbox, **0.155 µs** per snapshot `memcpy`, and **2.72×** warm parallel search vs cold workers with the baseline evaluation path. |

The CPU sandbox figures come from Apple Silicon. See [performance profiling](docs/performance-profiling.md) for workload and timing definitions.

## 500M-Step Ablation Results

Every run trains for **500M steps** on **4 GPUs** (`13.1–13.9h`, identical `batch_steps=344,064`, `seed=42`) and is evaluated on the same **48 fixed seeds (`EVAL000`–`EVAL047`)** using greedy EMA weights.

![500M-step 4-arm greedy EMA evaluation curves across Win Rate and Mean Floor](assets/live_ab_curves.svg)

![500M-step final checkpoint comparison across AlphaDefect Baseline, Failure Replay, HL-Gauss Critic, and HL-Gauss + Clip-Higher](assets/final_ckpt_results.svg)

| Experiment | Final Ckpt (`v1454`, 500M) | Last-10 Mean | Peak Win Rate | 250M–500M AUC | Final Floor / Peak | Wall Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **AlphaDefect Baseline** | 16.7% (8/48) | 14.4% | 22.9% | 6.3% | 44.56 / 45.67 | 13.9h |
| **+ Failure Replay** *(Inc 1)* | 25.0% (12/48) | 20.4% | 29.2% | 10.0% | 44.38 / 46.56 | 13.9h |
| **+ HL-Gauss Critic** *(Inc 2)* | **33.3% (16/48)** *(2.0×)* | **22.1%** | **33.3%** | 13.0% | 45.33 / 46.50 | 13.1h |
| **+ HL-Gauss + Clip-Higher** *(Inc 2+)* | 8.3% *(27 late KL spikes)* | 11.5% | **33.3%** | **15.3%** | **45.69 / 47.15** | 13.1h |

Dual-Head **HL-Gauss (51 bins calibrated to `[-2.0, 8.5]`, `σ=0.155`)** doubles final 500M win rate over the faithful baseline (`16.7% → 33.3%`). Late-stage `KL > 0.06` spikes observed under constant LR directly motivate **Increment 3 (`KL-Stable` + `Adaptive Act-3 Curriculum`)**.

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

### Launch AlphaDefect Baseline · Increment 1 / 2 / 3

The examples below run on one CUDA GPU (`--devices 0`; pass `0,1,2,3` for 4-GPU DDP). Put your local `catalog.json` in `catalog/` and allocate enough `/dev/shm` in Linux containers.

```sh
# Baseline · Faithful AlphaDefect Reproduction
opensts train-sts2 --runtime-manifest runtime.json --catalog-dir catalog/ \
  --run-dir experiment/baseline --devices 0 --compile --overlap-collect --reproduction

# Increment 1 · + Failure Replay
opensts train-sts2 --runtime-manifest runtime.json --catalog-dir catalog/ \
  --run-dir experiment/failure-replay --devices 0 --compile --overlap-collect --reproduction \
  --failure-restart-frac 0.25 --boss-loss-power 1.5 --failure-pool-size 512

# Increment 2 · + Dual-Head HL-Gauss Critic (51 bins, calibrated for gamma=1.0 shaped returns)
opensts train-sts2 --runtime-manifest runtime.json --catalog-dir catalog/ \
  --run-dir experiment/hl-gauss --devices 0 --compile --overlap-collect --reproduction \
  --failure-restart-frac 0.25 --boss-loss-power 1.5 --failure-pool-size 512 \
  --value-bins 51 --value-min -2.0 --value-max 8.5 --value-sigma 0.155

# Increment 3 · + KL-Stable (Cosine LR + Minibatch KL Guard) & Adaptive Act-3 Curriculum
opensts train-sts2 --runtime-manifest runtime.json --catalog-dir catalog/ \
  --run-dir experiment/inc3-act3 --devices 0 --compile --overlap-collect --reproduction \
  --failure-restart-frac 0.25 --boss-loss-power 1.5 --failure-pool-size 512 \
  --value-bins 51 --value-min -2.0 --value-max 8.5 --value-sigma 0.155 \
  --lr-schedule cosine --lr-min-ratio 0.1 --minibatch-kl-guard --value-coef 0.25 \
  --adaptive-curriculum --second-boss-share 0.35
```

Add `--resume latest` to any command to resume cleanly from the latest immutable checkpoint (`checkpoints/`).

### Open the OpenSTS Training Hub (Local Dashboard & Provenance)

```sh
python -m opensts.viz.web.server --experiment-dir experiment \
  --title "OpenSTS Training Hub" \
  --arm 'AlphaDefect Baseline=baseline' \
  --arm 'Failure Replay=failure-replay' \
  --arm 'HL-Gauss Critic=hl-gauss'
```

Open [localhost:8765](http://127.0.0.1:8765) (and `/provenance` for the reproducibility archive). Pass `--catalog-media catalog/media.json` for Insights artwork and `--provenance provenance.json` for full Git SHA, hyperparameter diff, and job ledger tracking.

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
