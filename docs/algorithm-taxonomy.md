# Algorithm and training framework taxonomy

## Slay the Spire 2 public AI projects

These categories describe published approaches. A project can use more than one approach, even within a single release.

| Approach | Public examples | What the examples do |
| --- | --- | --- |
| End-to-end headless reinforcement learning | [Headless policy paper](https://arxiv.org/abs/2611.31076), [sts2ai](https://arxiv.org/abs/2611.12088), [spirenet](https://github.com/YuuLuo/spirenet) | Learn policies from interactions with headless game hosts. The headless policy paper publishes greedy and search-assisted evaluations. sts2ai trains with failure-driven restarts and plays without lookahead. spirenet uses asynchronous PPO with an entity Transformer and documents search-generated targets for part of its training. |
| Fast native reimplementation with search | [spire-mentor](https://github.com/tfriedel/spire-mentor) | Combines a Rust simulator, Monte Carlo tree search for combat, and a PPO policy for run decisions. |
| Behavior cloning followed by MaskablePPO | [sts2-rl-agent](https://github.com/vvsuby/sts2-rl-agent) | Learns to copy recorded bot actions using legal-action masks, then initializes PPO from the cloned weights. This example refers to the public fork that documents both stages. |
| Search and solvers | [CombatSolver](https://github.com/Torch1230/CombatSolver), [STS2FableBot](https://github.com/cicero225/STS2FableBot) | CombatSolver plans combat routes within a time budget. STS2FableBot combines a combat planner with coded rules for other run decisions. Its project documentation distinguishes LLM-assisted development from gameplay, which is mostly driven by code. |
| LLM and MCP agents | [AgenticSTS](https://arxiv.org/abs/2607.02255), [STS2MCP](https://github.com/Gennadiyev/STS2MCP) | AgenticSTS evaluates language-model agents under memory and interaction constraints. STS2MCP exposes game state and actions through the Model Context Protocol (MCP), which lets an external agent interact with the game. |

## Five independent choices in OpenSTS

### 1. Simulator backends and curriculum

An `EnvBackend` owns simulation rules, legal actions, and optional checkpoints. A `Curriculum` decides where an episode begins and receives its outcome. `UniformCurriculum` draws scenario seeds from a caller-supplied NumPy generator. `FailureDrivenRestartCurriculum` retains a bounded first-in, first-out pool of failures and can restart from the decision before the losing action. Portable action tapes replay from a recorded seed on an equivalent backend. Opaque snapshots are used only with their original backend. Restart win rate is wins divided by completed restart episodes. Time-limit truncations are excluded.

A caller uses `prepare_episode(backend, rng)`, then feeds the resulting observation into its usual rollout or search loop. After a win or loss, it calls `record_outcome(...)`. For a loss, pass actions since that episode's start up to the decision before the losing action, or a snapshot taken at that decision. `GymMaskableEnv` supplies the tape automatically. Evaluation on fixed scenarios should use the benchmark's standard resets.

### 2. Representation and models

Both `EntityActorCritic` and `EntityTransformerActorCritic` use the same tensor fields and return the same actor-critic output type. The Transformer applies attention over present entities and lets each candidate attend to the encoded public state. Combat and run-level decisions have separate policy and value heads. The policy masks illegal candidates and uses public features. The critic can also use privileged inputs when configured.

The optional categorical critic returns a scalar expectation for existing learners and search, plus bin logits for [HL-Gauss value training](https://arxiv.org/abs/2403.03950). `distributional_loss` converts scalar targets into Gaussian-smoothed histogram targets. The existing PPO and V-trace implementations continue to optimize the scalar expectation. Calibration improvements require a separate measurement.

### 3. Four algorithm families

| Family | OpenSTS components and use |
| --- | --- |
| On-policy RL | `MaskedPPOTrainer` updates from trajectories collected by the current policy. |
| Off-policy and asynchronous RL | `VTraceLearner` corrects for differences between the learner and the policies that collected its trajectories. |
| Search hybrids | `ValueGuidedRolloutSearch`, `AnytimeFrontierSearch`, and `WarmSearchPool` combine simulator lookahead with policy or value guidance. |
| Imitation, offline learning, solvers, and LLMs | `BehaviorCloningLearner` learns from expert actions and can warm-start PPO using the same model. `TeacherReplayBuffer` supplies recorded preferences. External solvers and language models can supply decisions through the agent adapter. |

`opensts.algos.registry` lists the available native components and their families. Training family describes how a policy is built. Evaluation track describes what it does during evaluation.

### 4. Thin training-framework adapters

| Interface | OpenSTS adapter |
| --- | --- |
| Native reference | Use the native PPO, V-trace, or behavior-cloning learner directly with OpenSTS observations. |
| SB3-contrib MaskablePPO | With Gymnasium installed, `GymMaskableEnv` exposes `Discrete` candidate indices, flattened public observation fields and `action_masks()`. Use the `MultiInputPolicy` with the dictionary observation. Set row capacities for backends with variable sizes. |
| PufferLib and Sample Factory style loops | `PufferVecAdapter` wraps native or pipelined vector environments. It packs public features into a reusable contiguous array and presents the action mask directly from the vector environment. Copy returned rows before the next write if the loop retains them. Completed rows reset immediately, and their info contains copies of `final_observation` and `final_action_mask` for terminal or truncation handling. |
| Agent and MCP | Implement `DecisionAgent.decide(obs, rng)` and use `agent_to_policy_fn` with `BenchmarkRunner`. A text agent can call `StructuredTextSerializer` inside `decide`. The serializer emits JSON with the original candidate indices, omits private features, and keeps every legal index when trimming to a budget. Pass the receiving model's token counter for an exact text budget. The external client handles model calls, tool transport, and token accounting. |

The Gymnasium adapter also supports the reset, step, and mask methods without Gymnasium installed. The vector and agent adapters use OpenSTS interfaces and leave the external training loop or MCP transport to the caller. RL algorithm integrations and training pipelines are in development.

### 5. Fair evaluation by track

Choose a track based on the evaluation run. Report the simulator and rules version, character and difficulty settings, scenario set and seeds, action and search seeds, model checkpoint and weight selection, decision and time limits, and wins, floors, truncations and uncertainty. Use paired scenarios for direct comparisons. Report the compute budget actually consumed as well as the configured cap.

| Track | Decision rule | Report alongside results |
| --- | --- | --- |
| `zero_search_greedy` | One policy forward pass followed by a masked argmax for each decision. | Model size, inference device and precision, latency, and the zero search budget. |
| `test_time_search` | Policy or value estimates guide lookahead at decision time. | Search horizon, simulator transitions or expanded nodes, model calls, hidden-state sampling, wall time, and compute resources. |
| `pure_solver` | A planner chooses using game rules and coded heuristics. | Supported encounters and decisions, simulator transitions or expanded nodes, time cap, hardware, and behavior when the budget runs out. |
| `llm_agent` | A language model selects actions and may call tools or a planner. | Model and version, prompt and memory limits, input and output tokens, number of model and tool calls, latency, and any additional search budget. |

The track names are available in `EvaluationTrack`. Record these budgets alongside the runner's paired benchmark results. The registry does not meter external compute or tokens.
