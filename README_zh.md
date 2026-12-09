<p align="center"><img src="assets/opensts-logo.png" alt="OpenSTS" width="400" /></p>

<p align="center"><a href="README.md">English</a> | <strong>简体中文</strong></p>

# OpenSTS

OpenSTS 是采用 MIT 许可证的牌组构筑 Roguelike 强化学习、搜索与可复现评测平台。可接入本地《杀戮尖塔 2》无界面主机训练，也可用内置 CPU 沙盒测试性能。

**[打开 Cloudflare 公开实时监控](https://rl.opensts-live.workers.dev)** · [快速上手](#快速上手) · [实时 A/B 对照结果](#实时-ab-对照结果) · [架构](#架构)

![OpenSTS 三项性能对照：引擎模拟、GPU 训练，以及计算内核与显存效率](assets/speedup_benchmark.svg)

| 实测项目 | OpenSTS 吞吐量 | 对照结果 |
| --- | --- | --- |
| **STS2 引擎模拟** | **单 CPU 核心 1,284–1,426 步/秒** | 原版（392 步/秒）的 **3.3 倍**，旧版（102 步/秒）的最高 **13.9 倍**。逐位比对 **3,001 帧，0 帧不一致**。 |
| **端到端 GPU 训练** | `128×32` 时 **4,774 步/秒/GPU**，`96×32` 时 **5,888 步/秒/GPU** | 旧版（751 步/秒/GPU）的 **6.4–7.8 倍**。 |
| **C++17 CPU 沙盒** | **508 万步/秒** | Python 沙盒的 **88.3 倍**。快照 `memcpy` 每次 **0.155 微秒**。复用已就绪的并行搜索进程，比重新启动进程并使用原评估流程快 **2.72 倍**。 |

CPU 沙盒数据测于 Apple Silicon。测试负载与计时方法见[性能分析](docs/performance-profiling.md)。

## 实时 A/B 对照结果

每组各用 **4 张 GPU**，在**约 5 小时内完成 1.79 亿训练步**。两组在同一批 **48 个固定种子**上评测，使用指数移动平均（EMA）权重，每步选择得分最高的合法动作。

![AlphaDefect 基线与增量 1 失败重启在 48 个固定种子上的实时贪心 EMA 评测曲线](assets/live_ab_curves.svg)

图中每组绘制了 52 次评测，最后一次评测对应 **1.765 亿训练步**的检查点。

| 评测指标 | A 组 · AlphaDefect 忠实复现基线 | B 组 · 增量 1 + 失败重启 |
| --- | ---: | ---: |
| 平均到达楼层峰值 | 37.19 | **39.71**（+2.52 层） |
| 第二幕到达率 | 87.5% | **93.8%** |
| 第三幕到达率峰值 | 50.0% | **60.4%**（+10.4 个百分点） |

**A 组**沿用参考方案的模型、奖励设计与课程学习安排，混合完整闯关与单场战斗练习。**B 组**沿用这些设置，加入对曾经打输的战斗的重练。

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

### 启动 A 组 · AlphaDefect 忠实复现基线

以下启动示例用一张 CUDA GPU（`--devices 0`）。将本地的 `catalog.json` 放入 `catalog/`。在 Linux 容器中，`/dev/shm` 需有足够空间容纳采样缓冲区。

```sh
opensts train-sts2 --runtime-manifest runtime.json --catalog-dir catalog/ \
  --run-dir experiment/arm-a --devices 0 --compile --overlap-collect \
  --reproduction
```

该预设分别估计战斗决策和闯关决策的价值。评测默认使用 `EVAL000` 至 `EVAL047` 这 48 个种子。

### 启动 B 组 · 增量 1（失败驱动重启）

使用独立的运行目录，在 A 组的基础上**仅增加三个实验参数**。

```sh
opensts train-sts2 --runtime-manifest runtime.json --catalog-dir catalog/ \
  --run-dir experiment/arm-b --devices 0 --compile --overlap-collect \
  --reproduction \
  --failure-restart-frac 0.25 --boss-loss-power 1.5 --failure-pool-size 512
```

| 参数 | 作用 |
| --- | --- |
| `--failure-restart-frac 0.25` | 失败池有记录时，每次开始战斗练习有 25% 的概率抽取一场打输的战斗重练。 |
| `--boss-loss-power 1.5` | 将采样权重的指数设为 1.5，提高首领和精英战失败记录被抽中的概率。 |
| `--failure-pool-size 512` | 将失败快照池容量设为 512 条记录。 |

### 训练中断后续跑

保留原命令的参数和运行目录，加上 `--resume latest`。以下以 B 组为例。

```sh
opensts train-sts2 --runtime-manifest runtime.json --catalog-dir catalog/ \
  --run-dir experiment/arm-b --devices 0 --compile --overlap-collect \
  --reproduction \
  --failure-restart-frac 0.25 --boss-loss-power 1.5 --failure-pool-size 512 \
  --resume latest
```

`latest.pt` 指向最近保存的检查点。续跑会恢复模型及 EMA 权重、优化器状态、训练步数记录和已保存的训练端随机数状态。各版本的检查点保存在 `checkpoints/`。

续跑从已保存的策略版本开始，重新采样轨迹。

### 打开 W&B 风格的本地监控与 Insights

```sh
python -m opensts.viz.web.server --experiment-dir experiment \
  --arm 'Arm A=arm-a' --arm 'Arm B=arm-b'
```

打开 [localhost:8765](http://127.0.0.1:8765)。如有用于 Insights 的本地 JSON 媒体目录，可在命令后添加 `--catalog-media catalog/media.json`。

监控页面读取两组各自的本地 `metrics.jsonl`、`eval.jsonl` 和 `status.json`。

| 平滑训练与评测曲线 | 课程学习记录 | Insights |
| --- | --- | --- |
| 对照两组在各检查点的表现。 | 查看战斗练习和失败重启记录。 | 查看卡牌和遗物选取率、事件选择，以及遭遇和死亡排行。 |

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
