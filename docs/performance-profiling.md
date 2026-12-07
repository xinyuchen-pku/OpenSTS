# Performance profiling

The measurements below are prior engineering observations supplied for this project. They describe workloads and decision counts, with identifying infrastructure and implementation details omitted. `opensts profile` measures the bundled sandbox on the machine where it runs.

## Learner layout

A four-device distributed run processed about 31,000 accepted decisions per second. A one-device variant processed about 6,600–6,900 decisions per second, a 4.5–4.7× slowdown. Learner update time rose from 6–9 seconds to 33–40 seconds per policy version. Each global minibatch had 28,672 rows. The single-device version split it into seven serial chunks of 4,096 rows, performing 168 forward/backward pairs per version versus 24 per device in the distributed layout.

Several conditions changed together. The one-device variant retained distributed communication overhead, moved staging out of shared memory, colocated actor inference on the learner device at a Unix nice value of +12 (reduced CPU scheduling priority), and cut actor slots from 768 to 384. The end-to-end comparison measures their combined effect. Test each factor independently before estimating its contribution.

- Record the number of devices, actor slots, rows per device and accumulation chunks, along with the count of optimizer steps per version. Keep the effective batch and sample budget comparable.
- Use a plain model on one device. For distributed measurement, record per-rank work and communication time.
- Measure actor inference queue time, observation staging, copies, collection, preprocessing, and learning. Distinguish accepted learner rows per second from simulator transitions per second.
- Measure cold startup and stable throughput separately. Repeat the baseline and record memory use, utilization, and the distribution of timings.

## Engine work and wire transport

Shortening step-request syntax alone yielded about 1.007× throughput. Compact observation feature construction yielded about 1.46–1.48× and roughly halved native observation work. End-turn previews and choice encoding were substantially cheaper. Pile encoding remained the largest observation cost.

Use the same actions and feature semantics across variants. Time the simulator transition, pile processing, previews, candidate encoding, serialization, transport, and decoding separately. Run the compact observation form under byte-digest and outcome parity checks when it preserves the same feature contract. When it changes the feature set, report that as a separate experiment with a model trained for that representation.

## Capture and replay

Capturing every fourth decision and replaying the short prefix gave about 1.504× search throughput relative to dense capture, preserving exact equivalence. Capture time fell from 706.5 ms to 175.1 ms in the profiled workload. A capture interval trades snapshot cost against extra transitions. `capture_every=1` applies dense capture to expanded frontier nodes. `capture_every=4` retains every fourth decision along each branch, plus its root. Compare both with the same action tape, starting snapshot, hidden-seed schedule and search budget. Compare fixed-tree parity separately from budget-limited quality, because replay counts against the decision budget and may change which nodes fit.

- Compare observations and outcomes after both restore and replay, including terminal flags and progress. Include macro decisions and randomness across branches.
- Report transition, observation, capture, restore, and replay times. `step()` may construct observations internally, so a cached `observe()` measures access time. Add host-side phase timing to split construction from transition work.

## Asynchronous actors and teacher data

Online pairwise supervision reached about 0.12%–0.26% of PPO rows. One sample recorded about 71,000 skipped submissions while the teacher was busy and about 680 sent labels. Critic-assisted positives made up 86.5% of positives. The online path also delayed trajectory delivery. The separate replay buffer in OpenSTS lets contributors budget the teacher mix and track strict and critic-assisted labels separately.

- Record attempted, queued, skipped, accepted and trained-on labels, plus end-to-end trajectory delay. Measure each teacher source and its gradient contribution separately.
- Record the behavior policy's action log-probabilities and version. Measure the lag distribution, accepted and stale row counts, and importance-ratio clipping under V-trace. Sweep lag tolerance against both throughput and policy quality.
- Forty-eight seeds give a standard error of about 6.25 percentage points at a 75% win rate and a normal 95% interval of roughly ±12 percentage points for one policy. A gain of 2–4 percentage points can disappear in that uncertainty. Use paired evaluation and estimate power from the rate of disagreements between policies.

## Comparing two backends

Use the same simulator rules, tier, scenario seeds, action tape, hidden draws, feature contract, legal action order and episode limits. Match batching and concurrency and report hardware, thread count and device placement. Verify exact parity before timing an implementation change intended to preserve semantics. Compare simulator-only, host-plus-transport and full learner throughput as separate measurements. Use repeated runs after warmup and report medians and variation. Keep end-to-end costs for process startup, initialization, model inference, and I/O visible. For reward and win-rate comparisons, use the [benchmark guide](benchmarks-and-baselines.md).

## Measure the accelerated pipelines locally

```bash
opensts profile --pipeline env --steps 20000
opensts profile --pipeline search --steps 20000
opensts profile --pipeline all --steps 20000
```

The environment profile runs the same decision and reset schedule through Python and C++. It reports steps per second for one environment and for 32 environments, snapshot capture and rewind latency, and the raw C snapshot copy latency. The subprocess comparison uses four synthetic hosts, each with a 1 ms delay per decision. Startup and compilation are outside the throughput measurement. The profile checks observations, legal actions, and outcomes before timing.

- `PipelinedVecEnv` in `opensts.env.base` sends each batch to all subprocess hosts before collecting their replies. It uses the usual synchronous vector path with in-process backends. `STS2Config` passes `OPENSTS_CREATURE_CACHE`, `OPENSTS_MAP_CACHE`, `OPENSTS_COMPACT_OBSERVATION`, and `OPENSTS_SHORT_STEP` as `1` or `0` to a compatible host. The last two flags also control whether the client requests compact observations and sends short step commands.
- `NativeSandboxBackend` and `NativeVecEnv` in `opensts.env.backends.native_sandbox` compile a dependency-free C++17 library on first use. `build_native_library()` accepts an explicit build directory and honors `CXX` and `XDG_CACHE_HOME`. The native sandbox uses the same two SplitMix64 random streams as `SandboxBackend(rng="splitmix64")`. Python's default seed behavior is unchanged. Native vector CPU tensors and batch results share preallocated storage. Copy any rows you need to keep across writes. The C header documents how to supply contiguous buffers directly.

The search profile uses the same model, action tape, scenario seed, and search seed in each comparison. It reports wall-clock latency, simulator transitions, expanded nodes, and neural forward calls for single-observation and batched policy evaluation. It also compares a cold four-worker pool with a warm pool advancing the same four backends by one action. The setup measurements reflect the bundled sandbox. External host startup and replay costs depend on the host.

- `batched_policy_adapter(model)` evaluates frontier siblings or parallel rollout tails together. `SearchBudget(deduplicate=True)` allows `AnytimeFrontierSearch` to reuse successors of equivalent states while retaining a separate score for every root action. Sandbox keys include hidden random streams and preserve discard order whenever a shuffle could occur before the horizon.
- `WarmSearchPool` in `opensts.algos.search_pool` holds reversible backends open across searches. `search_parallel(seeds, action_tape, policy, budget, partition_depth=1)` checks that workers agree on the root, reuses matching tape prefixes, and distributes root partitions as workers become available. `partition_depth=2` also splits work by second-action rank. The result includes setup and search times, replay counts, and transitions. Complete searches merge per-particle scores before averaging. With a tight transition budget, partitioned and serial searches can visit different nodes.
