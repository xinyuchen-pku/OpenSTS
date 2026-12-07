<p align="center"><img src="assets/opensts-logo.png" alt="OpenSTS" width="420" /></p>

<p align="center"><a href="README.md">English</a> | <strong>简体中文</strong></p>

# OpenSTS

OpenSTS 是一个采用 MIT 许可证的 Python 平台，用于牌组构筑类 Roguelike 游戏的模拟、搜索和可复现评测。平台提供 CPU 沙盒、策略和价值模型、训练框架与智能体适配器，以及分层基准测试。

## 组件状态

| 组件 | 状态 | 当前范围 |
| --- | --- | --- |
| 环境与课程学习流程 | **可用** | Python 沙盒、C++17 原生批量核心、子进程主机适配器，以及与模拟后端解耦的 `UniformCurriculum`（均匀采样）和 `FailureDrivenRestartCurriculum`（从失败记录中重启） |
| 搜索流程与模型 | **可用** | `WarmSearchPool`、支持等价状态去重和批量模型计算的前沿搜索与向前模拟，以及 `EntityActorCritic` 和 `EntityTransformerActorCritic`。后者可选 HL-Gauss 价值头。 |
| 框架与智能体适配器 | **可用** | `PufferVecAdapter`、为 SB3-contrib `MaskablePPO` 提供 `action_masks()` 的 `GymMaskableEnv`，以及供求解器和 LLM/MCP 智能体使用的 `DecisionAgent` 与 `StructuredTextSerializer` |
| 四轨分层基准与配对统计 | **可用** | Tier 1–3 套件，四条评测轨道（`zero_search_greedy`、`test_time_search`、`pure_solver`、`llm_agent`），McNemar 精确检验、配对重采样置信区间，以及 JSONL 运行记录 |
| 强化学习训练流程与公开基线 | **正在开发中** | 完整的多节点训练流程、可复现的 PPO / V-trace / 行为克隆（BC）/ 教师回放基准曲线，以及公开排行榜。`opensts.algos` 已提供实验性训练模块。 |

## 架构

![OpenSTS Architecture](assets/architecture.svg)

| 模块 | 职责 |
| --- | --- |
| `opensts.env` | 观测数据、合法动作掩码、批量缓冲区、主机通信协议及回放一致性检查 |
| `opensts.env.curriculum` | 抽取场景种子，从已记录的失败点重启 |
| `opensts.algos.search`、`opensts.algos.search_pool` | 限定预算的搜索、批量策略计算及后端状态复用 |
| `opensts.models` | 计算动作分数和价值估计的实体模型及实体 Transformer |
| `opensts.algos.registry`、`opensts.algos.bc` | 查询算法组件与评测轨道名称，以及通过专家动作进行有监督的行为克隆 |
| `opensts.trainers` | 批量环境与 Gymnasium 封装、智能体接口和结构化文本转换 |
| `opensts.bench`、`opensts.viz` | 基准测试套件、配对统计，以及每行一个 JSON 事件的运行记录 |

五个架构维度见[算法与训练框架分类](docs/algorithm-taxonomy.md)，主机通信协议见[架构指南](docs/architecture.md)。计时方法见[性能分析](docs/performance-profiling.md)，评测与结果汇报见[基准与基线](docs/benchmarks-and-baselines.md)。

## 安装

使用 Python 3.11 或更新版本。在仓库根目录执行以下命令。

```sh
pip install -e ".[dev]"
```

Python 沙盒在 CPU 上运行。如需在 macOS 或 Linux 上使用可选的原生沙盒，请安装支持 C++17 的编译器（`clang++` 或 `g++`）。OpenSTS 在首次使用时编译原生核心。下方的完整性能分析命令和 Python 示例都使用这个核心。

使用可选的本地 STS2 适配器（`STS2CSharpBackend`）时，通过 `STS2_GAME_DIR` 指定本地游戏安装目录，通过 `OPENSTS_STS2_HOST` 指定单独提供的兼容 C# 主机。沙盒快速入门可以独立运行。

## 快速入门

```sh
opensts profile --pipeline all --steps 20000
opensts bench --tier tier2 --seeds 32 --policy heuristic
opensts compare --a heuristic --b random --tier tier2 --seeds 32
```

这三条命令分别测量环境和搜索的加速流程，在 32 个第一幕场景中评测启发式策略，以及在同一组场景上对比启发式策略和随机合法动作。标准套件使用 256 个固定场景种子，按难度均衡分配。预期差异较小、需要更多场景时，可以使用 512 个或更多种子。胜负比较使用 McNemar 精确检验。计算 95% 置信区间时，在每个难度层内对成对的场景结果做重复抽样。

下面的 Python 示例先让两个原生环境各执行一步，再用 `PipelinedVecEnv` 驱动两个沙盒子进程各执行一步。随后将一次搜索的动作序列延长一步，演示 `WarmSearchPool` 如何复用上次的状态。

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

# 使用 OpenSTS 自带的模拟沙盒主机测量本地子进程通信。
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

## 流程性能实测

以下是此前在 Apple Silicon 上对仓库自带沙盒的测量结果。子进程测试使用四个本地模拟主机，每步加入 1 毫秒延迟。各组搜索对照使用相同的沙盒场景、动作历史、种子和搜索上限。

| 测试内容 | 测量结果 | 比较条件 |
| --- | --- | --- |
| 32 个原生环境批量推进 | **5,082,269 步/秒**，**88.26 倍** | 在相同的批量推进和重置条件下，对比 C++17 沙盒与 Python 沙盒 |
| 四个本地主机并发推进 | 吞吐量为串行的 **4.04 倍** | 对同一组模拟主机并发或串行发送请求 |
| 原生快照 `memcpy` | 每次复制 **0.155 微秒** | 通过 C 接口复制一条 216 字节的状态记录 |
| 前沿搜索 | **2.21 倍**加速，模型前向调用从 **645 次降到 132 次** | 对比状态去重和批量计算，与逐条计算且不去重的方案 |
| 四个已就绪的搜索工作线程并行运行 | **2.72 倍**加速，准备阶段回放从 **168 步降到 4 步** | 复用工作线程、批量计算并去重，与重新初始化工作线程及原有计算方式相比 |

## 路线图（正在开发中）

- 为带动作掩码的 PPO（Muon 优化器和 EMA 权重）、V-trace / IMPALA、行为克隆及解耦教师回放提供完整的训练流程文档。验证多节点训练并发布可复现的强化学习基线和排行榜。
- 使用真实 STS2 主机执行多节点基准，检查在相同动作和种子下，观测与运行结果是否一致。
- 将 Rust 规则核心接入环境流程，并验证回放一致性。

## 许可证与声明

OpenSTS 采用 [MIT 许可证](LICENSE)。项目署名、第三方归属和可选本地游戏集成的说明见[第三方声明](NOTICE.md)。
