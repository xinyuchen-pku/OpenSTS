# Architecture

## Layers and ownership

An `EnvBackend` owns simulator state and randomness. It returns an `Observation` containing public entities, context, and action candidates in the simulator's order. The legal mask selects candidate rows that can be passed to `step`. Invalid actions raise an error. `StepResult` distinguishes a true terminal state from truncation at an external decision limit. External benchmark hosts report `win` and `floor` (number of encounters or floors cleared) when the episode ends.

`OpenSTSVecEnv` stores observations in contiguous NumPy arrays. CPU tensor views alias that memory. Clone views before another write when keeping a rollout. Variable row counts are padded to the supplied capacities and padded candidates are illegal. Tensor decision IDs use signed `int64` carrying the bit pattern of the unsigned wire ID. `TensorObservation` uses a zero-width private tensor when private input is disabled.

Version 1 reserves entity column 0 for type (0 for padding) and candidate column 0 for its zero-based entity reference (`-1` for none). All-zero entity rows are padding. Other columns are defined by the feature set and must match between the backend and checkpoint. Schema version 1 describes the transport layout. Identical widths alone do not establish compatible game features. The sandbox defines its own feature set in `SandboxBackend.observe`. Actor logits depend only on public features. The value model may read an optional private vector, and the optional auxiliary head sees detached critic features.

## Local host commands

C# and native adapters speak the same protocol to a child process over standard input and output. Each request is a UTF-8 newline-terminated JSON object with an `op` key, or the short step form `s <candidate index>`. Short step defaults to enabled in the client and can be disabled for a JSON-only host. Each reply starts with a newline-terminated JSON object at most 64 KiB long. Commands marked with a frame send one binary observation immediately after the metadata line. Use standard error for host logging and flush every reply.

| `op` | Request fields | Reply metadata | Observation frame |
| --- | --- | --- | --- |
| `capabilities` | `schema_version: 1` | `schema_version`, boolean `checkpoint`, `rewind`, `replay`, `reseed`, `compact_observation` | No |
| `reset` | `seeds` with `scenario_seed`, `action_seed`, `search_seed`, plus `compact_observation` | `{}` | Yes |
| `step` | `action` | `reward`, `terminated`, `truncated`, `info` | Yes |
| `checkpoint` | `decision_count` | `decision_count`, `handle` (string or integer) | No |
| `rewind` | `decision_count`, `handle` | `{}` | Yes |
| `reseed` | `hidden_seed` | `{}` | Yes |

The client sends `capabilities` first and requires schema 1. Unadvertised boolean capabilities default to false. Replay in the client uses rewind followed by an action tape, so advertising replay requires checkpoint and rewind. Capabilities describe available operations. Compact mode is requested at reset only when supported. Reset returns decision ID zero, step increments it by one, and reseed preserves it. Snapshots are opaque, process-local, episode-scoped handles. The adapter checks the decision count on capture and rewind. Each process handles one request at a time. A host can return a metadata object containing `error`, with no trailing frame. For a command expecting a frame, it can also use the binary error form below.

`STS2CSharpBackend` discovers `OpenSTSHost`, `OpenSTSHost.exe`, or `OpenSTSHost.dll` in the configured installation when no host is specified. An explicit `STS2Config` can supply the installation path, host, host arguments, and observation mode. DLL hosts use `dotnet` from the environment. `RustCoreBackend` takes the command for any compatible native executable. `ReplayEquivalenceHarness` checks byte-level observation digests and transition outcomes at every step and across restores and replay.

## Binary observation frame, version 1

Every integer and float is little-endian. There is no alignment padding. A `u32` length gives the number of following payload bytes, with a 16 MiB maximum. A prefix of `0xffffffff` instead signals an error, followed by a `u32` byte length and a UTF-8 error message.

| Payload field | Type | Meaning |
| --- | --- | --- |
| Version | `u16` | `1` |
| Flags | `u16` | Bit 0 is macro decision, bit 1 is private vector present. Other bits are reserved at zero. |
| Decision ID | `u64` | Zero-based decision count |
| Dimensions | six `u16` values | Entity rows, entity width, candidate rows, candidate width, context length, private length |
| Entities | row-major `f32` | `entity rows × entity width` |
| Candidates | row-major `f32` | `candidate rows × candidate width` |
| Context | `f32` | Public context vector |
| Private | `f32` | Critic-only vector, zero bytes if absent |
| Legal mask | `u8` | One byte per candidate, exclusively `0` or `1` |

The decoder checks frame size, schema, flags, dimension consistency and boolean bytes before returning an observation. A standalone decode also rejects trailing bytes. An observation can have zero legal actions at a terminal boundary. The policy requires at least one legal action to sample.

## Rollouts, learners, and teacher data

`TrajectoryBatch` aligns `[time, actor]` rows across observations, next observations, actions, rewards, terminal and truncation flags, values, behavior log-probability, and policy version. Next observations are recorded before reset. GAE and V-trace bootstrap at truncation and stop propagating the trace across an episode boundary or an invalid or rejected row. PPO defaults to the current policy version. V-trace accepts configurable lag and clips behavior-to-current importance ratios. Both report accepted rows, stale rows, optimizer steps, gradient norm and collection, preparation, and learning durations. Phase throughput excludes evaluation, logging and checkpoint writes.

The bundled CLI is a single-device reference collector. A caller can supply a DDP model to the learner with at least two initialized ranks and equal accepted batch sizes. Each rank passes its own data and reports local metrics. Use `find_unused_parameters=True` for models with detached auxiliary outputs when training losses exclude them, or leave the optional head disabled. Single-device mode uses a plain model and creates no distributed process group. The reference package provides the V-trace learner contract for asynchronous actors. Actor process orchestration is caller-owned.

A search worker can place `TeacherPreferenceRecord`s into a separate bounded replay buffer without holding up trajectory delivery. Preferred and rejected actions must refer to legal rows in the recorded candidate order. The sampling mix gives teacher rows a deliberate fraction of the combined batch and keeps strict and critic-assisted comparisons distinguishable. Missing source types cause the teacher update to be skipped. The learner can use pairwise softplus or two-action KL distillation and records the norm of each weighted loss's gradient before combining and clipping. Run the producer independently and transfer labels to the learner through a caller-owned queue or store.

Search reads public policy scores and a value estimate. Provide a public-input value for evaluations without privileged information. `ValueGuidedRolloutSearch` captures one root per hidden-draw particle and runs linear branches from it. `AnytimeFrontierSearch` stores a snapshot every `capture_every` decisions along a branch and rebuilds intermediate positions by replaying a short prefix. State-changing replays count against its budget. Resource pruning requires a backend key for states identical except for monotone resources, such as hit points and block in the sandbox. Both searches restore the real root before returning and can fall back to a legal policy action.
