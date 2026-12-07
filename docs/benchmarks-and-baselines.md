# Benchmarks and baselines

| Tier | Workload | What to report |
| --- | --- | --- |
| Tier 1 Combat Arena | One standard, strong, or boss fight | Win rate, actions per fight, decisions per second |
| Tier 2 Act 1 Sprint | Five encounters with card rewards, rests and upgrades, ending in a boss | Win rate, floors cleared, deck and rest choices |
| Tier 3 Full Run | Three acts with 15 encounters, relics, and act bosses | Win rate, floor distribution, truncation, decisions per second |

Each suite allocates seeds in round-robin order across three difficulty strata. Reports show the number of episodes and outcome for each stratum. The standard suite has 256 seeds. Use 512 or more for small effects where the estimated disagreement rate requires it. Use a smaller run to check the evaluation pipeline. At a 75% win rate, 48 independent runs have an approximate binomial standard error of 6.25 percentage points and a normal 95% half-width of 12.25 points. The corresponding single-policy standard errors are about 2.71 and 1.91 points at 256 and 512 seeds. These are single-policy estimates. For a paired difference, uncertainty depends on how often the two policies disagree.

## Paired comparisons

Evaluate both policies on each scenario, then compare that scenario's pair. Hold scenario seeds fixed across sides. Sampled policies use matched per-scenario action seeds and report them separately. Greedy policies use the first maximum legal score and consume no action randomness. Search has its own seed stream. Fix game and feature versions, evaluation limits, comparability of private information, and search budgets. Keep benchmark scenarios out of training.

McNemar's two-sided exact test asks whether the two types of discordant results occur equally often. It uses A-only and B-only wins. The continuity-corrected form is available from `opensts.bench.stats.mcnemar`. Report win-rate and floor differences with paired 95% bootstrap intervals. Resample complete scenario pairs within difficulty strata, preserving the stratum sizes. Report both-win and both-lose counts and the count of floors ahead, tied and behind. The bootstrap is descriptive when both policies always agree. A zero-width interval in that case reflects the observed sample.

For planning, `required_pairs` uses a normal approximation with the expected share of discordant scenarios. With 20% discordance, a 4 percentage point effect takes about 982 pairs at 5% two-sided significance and 80% power. An exact power calculation can be preferable with few discordant pairs.

## Reporting model conditions

Report raw and exponential moving average weights as separate conditions, each with checkpoint identity. Report greedy and sampled actions separately, keeping the same seeds and any sampling settings. The per-side options in `opensts compare` support these comparisons. Random always samples uniformly over legal actions. The built-in heuristic always takes its highest-scoring legal action.

| Baseline | Evaluation condition | Matching requirements |
| --- | --- | --- |
| Masked PPO + Muon + EMA | Train on legal actions, evaluate raw and EMA weights | Same sample and compute budgets, batch, reward, and seeds |
| V-trace / IMPALA | Clip importance ratios on behavior-policy trajectories | Report accepted rows, lag distribution, clipping bounds and wall time |
| Decoupled Teacher Replay | Compare PPO with and without a fixed teacher mix | Separate strict and critic-assisted mix, count labels, log gradients, report teacher compute |
| Test-Time Search | Compare direct action selection with search at the same checkpoint | Report root or frontier search, horizon, state transitions and replay, value inputs, particles, and time |

Random and heuristic policies establish the smoke-test range. Sandbox results measure the bundled original game and use its reward shaping. Publish STS2 results only with a separately identified host, game build, feature set and suite.
