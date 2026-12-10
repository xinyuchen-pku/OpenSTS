<p align="center"><img src="assets/opensts-logo.png" alt="OpenSTS" width="400" /></p>

<p align="center"><a href="README.md">English</a> | <strong>简体中文</strong></p>

# OpenSTS

OpenSTS 是采用 MIT 许可证的牌组构筑 Roguelike 强化学习、搜索与可复现评测平台。可接入本地《杀戮尖塔 2》无界面主机训练，也可用内置 CPU 沙盒测试性能。

**[打开 OpenSTS Training Hub（Cloudflare 公开实时面板）](https://rl.opensts-live.workers.dev)** · [快速上手](#快速上手) · [5 亿步消融结果](#5-亿步消融结果) · [架构](#架构)

![OpenSTS 三项性能对照：引擎模拟、GPU 训练，以及计算内核与显存效率](assets/speedup_benchmark.svg)

| 实测项目 | OpenSTS 吞吐量 | 对照结果 |
| --- | --- | --- |
| **STS2 引擎模拟** | **单 CPU 核心 1,284–1,426 步/秒** | 原版（392 步/秒）的 **3.3 倍**，旧版（102 步/秒）的最高 **13.9 倍**。逐位比对 **3,001 帧，0 帧不一致**。 |
| **端到端 GPU 训练** | `128×32` 时 **4,774 步/秒/GPU**，`96×32` 时 **5,888 步/秒/GPU** | 旧版（751 步/秒/GPU）的 **6.4–7.8 倍**。 |
| **C++17 CPU 沙盒** | **508 万步/秒** | Python 沙盒的 **88.3 倍**。快照 `memcpy` 每次 **0.155 微秒**。复用已就绪的并行搜索进程，比重新启动进程并使用原评估流程快 **2.72 倍**。 |

CPU 沙盒数据测于 Apple Silicon。测试负载与计时方法见[性能分析](docs/performance-profiling.md)。

## 5 亿步消融结果

每组均在 **4 张 GPU** 上跑满 **5 亿训练步**（`13.1–13.9 小时`，完全相同的 `batch_steps=344,064` 与 `seed=42`），并在同一批 **48 个固定种子（`EVAL000`–`EVAL047`）** 上用 EMA 权重贪心评测。

![5 亿步四组 48 种子贪心 EMA 评测曲线：通关胜率与平均到达层数](assets/live_ab_curves.svg)

![5 亿步末检查点四组对比：AlphaDefect 基线、Failure Replay、HL-Gauss Critic 与 HL-Gauss + Clip-Higher](assets/final_ckpt_results.svg)

| 实验组 | 末检查点胜率（`v1454`, 500M） | 末 10 次均值 | 峰值胜率 | 250M–500M 均值 | 终点 / 峰值层数 | 总耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **AlphaDefect Baseline** | 16.7% (8/48) | 14.4% | 22.9% | 6.3% | 44.56 / 45.67 | 13.9h |
| **+ Failure Replay** *(增量 1)* | 25.0% (12/48) | 20.4% | 29.2% | 10.0% | 44.38 / 46.56 | 13.9h |
| **+ HL-Gauss Critic** *(增量 2)* | **33.3% (16/48)** *(2.0×)* | **22.1%** | **33.3%** | 13.0% | 45.33 / 46.50 | 13.1h |
| **+ HL-Gauss + Clip-Higher** *(增量 2+)* | 8.3% *(后期 27 次 KL 尖峰)* | 11.5% | **33.3%** | **15.3%** | **45.69 / 47.15** | 13.1h |

校准回报区间的双头 **HL-Gauss（51 bins，`[-2.0, 8.5]`，`σ=0.155`）** 将 5 亿步末检查点胜率直接翻倍（`16.7% → 33.3%`）。恒定学习率下后期出现的 `KL > 0.06` 尖峰直接催生了 **增量 3（`KL-Stable` + `Adaptive Act-3 Curriculum`）**。

## 快速上手

### 安装

使用 **Python 3.11 或更新版本**，在仓库根目录执行。

```sh
python -m pip install -e .
```

### 测试 CPU 沙盒与 STS2 引擎性能

内置沙盒可在 CPU 上运行。首次测试原生沙盒时，需要用 `clang++` 或 `g++` 编译 C++17 核心。

```sh
opensts profile --pipeline all --steps 2000
opensts bench --tier tier2 --seeds 32 --policy heuristic
```

`profile` 测量模拟和搜索的吞吐量。`bench` 在 32 个带固定种子的第一幕场景中评测启发式策略。

STS2 命令需要**兼容的本地 STS2 无界面主机**。在 `runtime.json` 中用 `dotnet` 和 `dll` 指向本地运行时与主机。主机需要游戏目录时再设置 `game_dir`。相对路径以清单文件所在目录为基准。

```sh
opensts profile-sts2 --runtime-manifest runtime.json --steps 2000
```

`profile-sts2` 用同一组场景和动作种子测量原版与加速版耗时，并报告决策轨迹是否一致。

### 启动 AlphaDefect 基线与增量 1 / 2 / 3

以下示例以单卡（`--devices 0`；4 卡 DDP 改为 `0,1,2,3`）演示，将本地 `catalog.json` 放入 `catalog/`，并在 Linux 容器中预留充足 `/dev/shm`。

```sh
# Baseline · AlphaDefect 忠实复现
opensts train-sts2 --runtime-manifest runtime.json --catalog-dir catalog/ \
  --run-dir experiment/baseline --devices 0 --compile --overlap-collect --reproduction

# 增量 1 · + Failure Replay（失败样本重练）
opensts train-sts2 --runtime-manifest runtime.json --catalog-dir catalog/ \
  --run-dir experiment/failure-replay --devices 0 --compile --overlap-collect --reproduction \
  --failure-restart-frac 0.25 --boss-loss-power 1.5 --failure-pool-size 512

# 增量 2 · + Dual-Head HL-Gauss Critic（51 bins，对齐 gamma=1.0 塑形回报区间）
opensts train-sts2 --runtime-manifest runtime.json --catalog-dir catalog/ \
  --run-dir experiment/hl-gauss --devices 0 --compile --overlap-collect --reproduction \
  --failure-restart-frac 0.25 --boss-loss-power 1.5 --failure-pool-size 512 \
  --value-bins 51 --value-min -2.0 --value-max 8.5 --value-sigma 0.155

# 增量 3 · + KL-Stable（余弦退火 + 逐批 KL 守卫）与第三幕自适应双 Boss 课程
opensts train-sts2 --runtime-manifest runtime.json --catalog-dir catalog/ \
  --run-dir experiment/inc3-act3 --devices 0 --compile --overlap-collect --reproduction \
  --failure-restart-frac 0.25 --boss-loss-power 1.5 --failure-pool-size 512 \
  --value-bins 51 --value-min -2.0 --value-max 8.5 --value-sigma 0.155 \
  --lr-schedule cosine --lr-min-ratio 0.1 --minibatch-kl-guard --value-coef 0.25 \
  --adaptive-curriculum --second-boss-share 0.35
```

任意命令追加 `--resume latest` 即可从最新不可变检查点无缝续跑。

### 启动 OpenSTS Training Hub（本地监控与可复现档案）

```sh
python -m opensts.viz.web.server --experiment-dir experiment \
  --title "OpenSTS Training Hub" \
  --arm 'AlphaDefect Baseline=baseline' \
  --arm 'Failure Replay=failure-replay' \
  --arm 'HL-Gauss Critic=hl-gauss'
```

打开 [localhost:8765](http://127.0.0.1:8765)（可复现档案页位于 `/provenance`）。追加 `--catalog-media catalog/media.json` 可展示 Insights 图鉴，追加 `--provenance provenance.json` 可展示完整 40 位 Commit SHA、超参差异表与作业资源台账。

## 架构

![OpenSTS 全栈架构：从模拟和轨迹采样，到策略训练与评测](assets/architecture.svg)

### 零拷贝交接，双缓冲并行训练

![串行与双缓冲时间线对照，展示轨迹采样和 PPO 更新如何同时进行](assets/pipeline_overlap.svg)

- **引擎 → 采样。** 紧凑的二进制观测写入预先分配的 POSIX 共享内存。本地采样进程和训练进程读取同一份轨迹数据，交接时无需复制。
- **采样 → PPO。** 两个缓冲区交替使用，采样进程收集下一批数据时，训练进程用当前批次更新模型。实测配置中，**100% 的 PPO 更新时间**被采样覆盖。
- **模型 → 优化器。** 实体 Transformer 使用缩放点积注意力（SDPA），PPO 使用 Muon 和 AdamW 更新权重。实测 `native32` SDPA 配合 `torch.compile(fullgraph=True)`，**PPO 耗时减少 9%–20%**，**每张 GPU 节省 5.5–8.2 GB 显存**。

## 文档

| 指南 | 内容 |
| --- | --- |
| [算法分类](docs/algorithm-taxonomy.md) | PPO、V-trace、搜索、模仿学习和智能体适配器 |
| [架构](docs/architecture.md) | 模拟器接口、观测格式和训练数据流 |
| [性能分析](docs/performance-profiling.md) | 对照测试条件、计时方法和本地性能测试 |
| [基准与基线](docs/benchmarks-and-baselines.md) | 固定种子场景、评测轨道和配对比较 |

OpenSTS 采用 [MIT 许可证](LICENSE)。游戏集成要求与第三方署名见 [NOTICE.md](NOTICE.md)。
