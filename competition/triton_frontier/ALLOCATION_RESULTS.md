# What changed when I spent more audits on centered normalization?

**Decision on December 12, 2026.** Center-first used 24.3% less metered training compute than the earlier full-verifier control. The targeted test improved by seven draws over CPU-only, with gains in each seed. Center-first still missed two draws that full got right on each broader panel. The [predeclared requirement](ALLOCATION_RL.md) was to match or beat full on all three with nonnegative lower bounds. Neither allocation cleared it.

## Held-out correctness

Each new policy has three independent training runs from the same Qwen3-4B supervised checkpoint. Each run trained for 24 on-policy Halo GRPO steps with two groups of four completions per step. That gave 1,152 new training completions across six runs and 1,584 new held-out draws across 66 prompts. All evaluation draws were graded with the full H200 correctness test. Identical prompt and program pairs could reuse a verified grade under the same code and hardware contract. No cached check entered an optimizer update.

| Policy | External | Fused | Targeted failures |
|---|---:|---:|---:|
| Shared supervised start | 30/72 | 67/128 | 6/64 |
| Historical full | 96/216 | 208/384 | 30/192 |
| Historical CPU-only | 94/216 | 205/384 | 25/192 |
| Historical selective | 94/216 | 204/384 | 27/192 |
| Uniform | 96/216 | 205/384 | 30/192 |
| Center-first | 94/216 | 206/384 | 32/192 |

The starting model was sampled once. Trained rows contain four samples per prompt under each of three training seeds. The controls come from [failure-v1](FAILURE_RL.md). Before comparing, the evaluator checked each prompt sequence, training configuration, decoding settings, test and source digests. I used the old failure study to choose the allocation. These are repeated workloads and seeds. This test measures correctness only. The [separate competition checkpoint](TRANSFER_RESULTS.md) has a different training objective and a compiled PyTorch speed test.

| Center-first minus comparator | External, pp | Fused, pp | Targeted, pp |
|---|---:|---:|---:|
| Full | −0.93 [−2.78, 0.00] | −0.52 [−1.30, 0.00] | +1.04 [−1.56, +4.69] |
| Uniform | −0.93 [−2.78, 0.00] | +0.26 [−0.52, +1.04] | +1.04 [−1.04, +3.13] |
| CPU-only | 0.00 [−1.39, +1.39] | +0.26 [−0.52, +1.04] | +3.65 [+0.52, +8.33] |

Intervals are 95% paired bootstraps in percentage points with 20,000 resamples of 18 external formulas, eight fused families or four targeted families. They condition on the observed training seeds. Four targeted families are a very small sample. These exploratory comparisons have no adjustment for multiple testing.

On targeted draws, center-first scored 9, 11 and 12 out of 64 versus 11, 10 and 9 for full, 11, 9 and 10 for uniform, and 8, 8 and 9 for CPU-only. Against CPU-only, eight draws flipped to correct and one flipped to incorrect. Five of the seven net gains came from the centered-products family. The two softmax families combined reached only 4/96 against 5/96 for full.

## What the model actually learned from

The cheap verifier accepted 51 wrong answers in center-first and 44 in uniform. Wrong labels only matter to group-relative learning when they change the normalized advantages. That happened in 10 of 144 center-first groups and 12 of 144 uniform groups. All 288 groups were replayed. Of 817 prompt and program pairs counted within seeds, 458 reused exact earlier verdicts and 359 were checked afresh. There were 622 distinct pairs across seeds.

| Where the advantages changed | Center-first caught | Uniform caught |
|---|---:|---:|
| Centered normalization | 6/7 | 4/9 |
| Softmax | 0/3 | 1/3 |

Realized mean squared advantage error was 0.0228 for center-first and 0.0981 for uniform. Taking that gap literally would overstate the result. The policies generated different answers. On the exact same combined groups, the [post hoc calculation](allocation_variance.py) redraws only the audit decision analytically, matching expected audit counts. A group with cheap advantage Q, true advantage A and audit probability p contributes mean squared (Q − A) times (1 − p)/p. The pooled estimate was **0.08168 versus 0.08833**, a 7.5% reduction. Seed 842 went the other way. Cheap-only gave 0.05773 but leaves systematic mistakes uncorrected. Unbiased corrections can have higher variance than a biased proxy.

The mechanism is visible in the logs. The high-priority groups had 16 preference changes in 100 groups. The lower-priority groups had six in 188. At p = 0.18 an audited softmax correction gets multiplied by 5.56. A few large corrections can outweigh many useful checks. The next test should estimate residual size on separate calibration data, protect the softmax audit rate and hold the expected audit count fixed. Confirm on new formulas and seeds before changing the claim.

## Compute and recovery

| Three runs per method | Full GPU sessions | Distinct programs sent to GPU, summed over sessions | Generation through checks | Metered training |
|---|---:|---:|---:|---:|
| Full | 142 | 491 | 962.01 s | $5.4192 |
| Uniform | 67 | 228 | 657.24 s | $4.5492 |
| Center-first | 57 | 199 | 593.68 s | $4.1029 |
| CPU-only | 0 | 0 | 390.38 s | $3.6226 |

Full skips groups of identical answers. Center-first expected 56.92 checks against 57.60 for uniform. The realized counts differed by ten, which helps explain the measured cost difference. The first-wave CPU check overlapped second-wave generation in all 72 opportunities per arm, covering 82.47 seconds for center-first and 83.33 seconds for uniform. The generation-through-checks column sums per-step spans and excludes optimizer work, model startup and checkpoint I/O. The training bill includes the rest of the application lifetime.

| Seed | Center-first USD | Uniform USD | Full USD |
|---|---:|---:|---:|
| 841 | 1.33979325 | 1.51339313 | 1.77289704 |
| 842 | 1.36442026 | 1.41799602 | 1.73303038 |
| 843 | 1.39873050 | 1.61776087 | 1.91328356 |

All runs used two H200s per training job. A workspace limit interrupted the first batch. Center-first 841 and 842 had durable final weights and 24 logged optimizer steps. I recovered both from the volume and matched their hashes before evaluation. Their server wall totals and the 841 trainer duration are missing. Their metered amounts end at interruption, so the cost comparison includes different shutdown conditions. The original full runs saved only at the end. New runs saved at 12 and 24. The initial 843 attempts had incomplete sampler state. I preserved [all original traces](results/allocation-v1/interrupted/diagnostics.json) and restarted both 843 policies from the fixed warm weights. The final per-arm comparison excludes $4.0318 in aborted attempts. New metered usage totaled $16.8456 including those attempts, $2.6068 in held-out generation and grading, and $1.5548 in independent replay. That excludes the historical controls.

The evaluation reused 698 exact pairs counted within seeds, with 33 new grade requests covering 29 unique pairs. Device faults on prompt 16 in seeds 841 and 842 triggered isolated reruns for each affected candidate. The reruns again failed. Original and isolated outcomes are both archived.

## Inspect the evidence

Run these commands from the repository root with the project dependencies. They validate recorded metadata, regenerate reports and do not start training.

```bash
python -m competition.triton_frontier.allocation_report
python -m competition.triton_frontier.allocation_timing
python -m competition.triton_frontier.allocation_signal
python -m competition.triton_frontier.allocation_variance
```

[Held-out results](results/allocation-v1/report-841-842-843.json) · [Timing and checkpoint hashes](results/allocation-v1/times-841-842-843.json) · [Replayed groups](results/allocation-v1/signal.json) · [Matched conditional variance](results/allocation-v1/variance.json)
