# Pipelined selective verification on kernels that fooled the cheap probe

**December 12, 2026. The training bill fell 21.2%. The quality-preservation test failed.** Selective RL finished two answers behind full RL on the external kernels, four behind on the fused kernels and three behind on the targeted tasks. It improved over the starting checkpoint on all three panels. Those gaps are small, and the estimates allow a tie. The [pre-run rule](FAILURE_RL.md) required matching or exceeding full on all three and a nonnegative lower bound for evidence of no loss.

## Transfer under full GPU verification

| Model | 18 external formulas | 32 fused prompts | 16 fresh targeted prompts |
|---|---:|---:|---:|
| Shared starting checkpoint | 30/72 (41.67%) | 67/128 (52.34%) | 6/64 (9.38%) |
| Full | 96/216 (44.44%) | 208/384 (54.17%) | 30/192 (15.63%) |
| Cheap only | 94/216 (43.52%) | 205/384 (53.39%) | 25/192 (13.02%) |
| Selective | 94/216 (43.52%) | 204/384 (53.13%) | 27/192 (14.06%) |

The strongest gain was on the new tasks. Relative to the shared baseline of 6/64, full gained 6.25 percentage points, selective gained 4.69 and cheap-only gained 3.65. Selective recovered 9 of the 12 additional correct draws that full gained in aggregate. It gained two answers over cheap-only on these tasks, tied on external and lost one on fused. That does not establish a consistent advantage over cheap-only. All external gains for full were on Softplus and L1.

| Difference in percentage points, with exploratory 95% interval | External | Fused | Targeted |
|---|---:|---:|---:|
| Full minus starting checkpoint | +2.78 [0.00, +6.94] | +1.82 [0.00, +4.17] | +6.25 [+4.69, +7.81] |
| Selective minus full | −0.93 [−2.31, 0.00] | −1.04 [−2.60, 0.00] | −1.56 [−3.13, 0.00] |

For each seed, the three numbers in each score column are correct draws on the external, fused and targeted panels out of 72, 128 and 64 respectively.

| Seed | Full | Cheap only | Selective | Training USD, full / cheap / selective |
|---|---:|---:|---:|---:|
| 841 | 32 / 69 / 11 | 32 / 69 / 8 | 32 / 68 / 9 | 1.77290 / 1.21693 / 1.46033 |
| 842 | 32 / 70 / 10 | 30 / 67 / 8 | 31 / 68 / 8 | 1.73303 / 1.19179 / 1.39643 |
| 843 | 32 / 69 / 9 | 32 / 69 / 9 | 31 / 68 / 10 | 1.91328 / 1.21391 / 1.41601 |

The [paired analysis](results/failure-v1/report-841-842-843.json) averages over the three observed training seeds, then resamples whole formulas or families 20,000 times. On the targeted panel the table uses the four-family interval. With only four families and a single shared decoding schedule, these bounds have limited resolution. They do not quantify uncertainty from retraining or using a different decoding schedule. The warm draws were shared across seeds. The 2,640 total draws contained only 330 distinct prompt–program pairs. No answers were truncated. The MSE task had a CUDA fault in all three paired evaluations. Every distinct program for that prompt was rerun separately and failed. No prompt was dropped and no shared warm verdict changed.

## What saved time

Each arm used exactly the same two waves of four samples per update. The first wave's verifier started before wave two completed and the full arm had the same opportunity to overlap its GPU work with generation. Every weight version was checked before and after each wave. The CPU and GPU checks could also run together because the audit decision used candidate code alone. Training blocked on all outstanding labels before the model could update.

| Three-seed total | Full | Cheap only | Selective |
|---|---:|---:|---:|
| Training app cost, USD | 5.4192 | 3.6226 | 4.2728 |
| Trainer seconds | 1,378.07 | 812.14 | 1,028.71 |
| Seconds waiting for checks after generation | 792.30 | 221.95 | 450.16 |
| CPU check seconds overlapping live generation requests | 0 | 83.35 | 83.84 |
| Full GPU sessions | 142 | 0 | 63 |
| Generated training tokens | 180,423 | 180,665 | 180,378 |
| Steps with a nonzero gradient | 36/72 | 36/72 | 32/72 |

Selective training cost 21.2% less, took 25.4% less trainer time and spent 43.2% less time waiting for the final verifier results. It was cheaper on every seed. The [timing records](results/failure-v1/times-841-842-843.json) count overlapping live requests once even if all four siblings generated simultaneously. All 72 selective steps showed overlap. These are host intervals around requests to the GPU server. I did not measure individual CUDA kernels. There was no serial control, so the whole saving cannot be attributed to overlap alone. Training app costs include serving, grading, optimization, startup and shutdown. Training apps used $13.3146 in total. Shared generation and grading cost $5.6907 and replay $1.9637, bringing the full experiment to $20.9690 in metered usage.

## How often did audits help?

After training I replayed every nonidentical group against the three-test H200 verifier. The [three replay archives](results/failure-v1) cover 852 distinct training prompt–program pairs across all arms, including 629 distinct pairs that were CPU checked. Repeated sources for the same prompt reused fresh replay verdicts. All online GPU labels matched. No proxy comparisons are inferred for the full arm.

| Selective training groups | Eligible groups | Audits | False accepts / draws | Wrong group preference | Caught |
|---|---:|---:|---:|---:|---:|
| Softmax | 91 | 48 | 19/364 | 1 | 0 |
| Centered normalization | 50 | 15 | 32/200 | 7 | 3 |
| Total | 141 | 63 | 51/564 | 8 | 3 |

There were no false rejects. In the separate cheap-only runs, the proxy made 42 false accepts in 572 draws and changed the full verifier's normalized advantage in 12 of 143 eligible groups. The two arms sampled different programs. Comparing their raw error counts cannot establish the effect of auditing.

The [individual disagreements](results/failure-v1/signal.json) show why an audit can fix four labels yet do nothing for learning. On seed 841, the 4,095-column gated softmax group passed every CPU check but failed all four full checks. Both verdict vectors leave the siblings tied. On a centered, scaled normalization group, the proxy also passed every candidate. The full verifier passed only the third. That audit recovered a preference. All three such corrections occurred in seed 841. Seeds 842 and 843 missed their three and one informative opportunities, respectively.

The training rule gave unmasked softmax reductions a 50% audit probability and reciprocal-square-root reductions 25%, with 10% elsewhere. No eligible group here needed the last rate. Inverse-probability weighting magnifies a correction by four at 25%. On the selective arm's own realized groups, the mean squared difference from the full normalized advantage was 0.1701 after correction versus 0.0425 for the uncorrected proxy. Averaging over possible audit coins while holding the groups fixed gives 0.1170 for this schedule and 0.0609 for uniform checks at the same expected count. This is a measure of noise in the training signal. It is not a direct measure of model quality.

## A possible better allocation

After inspecting seed 841 I [specified a diagnostic](failure_routing_check.py) that checks centered reductions at 80% and unmasked softmax at 18%. The [replay calculation](results/failure-v1/routing-check.json) uses only seeds 842 and 843. It estimates the squared advantage error before observing the audit coin.

| Seed | Original rule | Uniform at matched expected checks | More checks on centering | Expected checks, original → revised |
|---|---:|---:|---:|---:|
| 842 | 0.1117 | 0.0690 | 0.0806 | 19.25 → 19.00 |
| 843 | 0.0479 | 0.0225 | 0.0040 | 19.50 → 18.38 |

The revised rule improved over the original on both traces. Uniform checks beat it on seed 842. Only four groups had a wrong preference across these two traces, so I would keep uniform auditing as a control in any new training run. These are conditional calculations on existing trajectories, with no new weights or measured spending attached.

## Experiment boundaries

I ran the [locked protocol](FAILURE_RL.md) on Modal with two H200s per job. The nine Halo GRPO jobs started from the same Qwen3-4B warm checkpoint. Each trained a rank-16 LoRA adapter for 24 single-turn updates, without checkpoint selection. The 48-task pool included two previously held-out gated softmax misses. Those prompts are now training material. The sampler visited 46 distinct prompts per seed and 47 in total. The online trainer never received post-training replay results. Its [implementation](failure_schedule.py) and panel were unchanged across all three trios.

The [evaluation](failure_eval_panel.py) used a fresh common set of warm draws, paired by generation seed and prompt across checkpoints. Each answer needed a real Triton launch and correct numerical results on all three input shapes. The external formulas are bounded adaptations of KernelBench-Verified, so these rates do not represent an official leaderboard result. The other workloads are fused expressions. The 16 new prompts cover four related families, with disjoint test widths from training. No kernel speed, long-horizon behavior or production claims follow from this test.

## Reproduce the checks from the archive

Run from the repository root with the project dependencies and Modal SDK installed. These commands only analyze archived results.

```sh
python -m competition.triton_frontier.failure_report
python -m competition.triton_frontier.failure_timing
python -m competition.triton_frontier.failure_signal
python -m competition.triton_frontier.failure_routing_check
```

The [training](modal_failure_train.py), [generation and evaluation](modal_failure_eval.py), and [replay](modal_failure_replay.py) launchers use the cloud checkpoint volume. The [archive](results/failure-v1) includes function IDs, adapter hashes, configuration, rollouts, timings, gradients and evaluation records. The adapters remain on the volume. The private cost ledger maps the individual app IDs to usage charges.
