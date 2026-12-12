# Online kernel RL with a cheaper verifier

**Decision on December 12, 2026.** Hold off on scaling this recipe. Selective auditing matched the full verifier's point estimate on independent external formulas and added two correct answers on the fused panel. Its three training jobs cost 3.7% more. The cheap verifier alone saved 13.5% and finished two answers behind on the primary panel. Neither met the [pre-run criteria](COVERAGE_RL.md). The primary interval for auditing still allows a loss.

## Final checkpoint transfer

The metric is the fraction of sampled answers passing all three numerical tests with a real Triton launch on H200. The 18 external prompts adapt [KernelBench-Verified Level 1 formulas](rl_external_panel.py) to bounded shapes and fresh inputs. The [32 fused prompts](coverage_eval_panel.py) cover eight more families at four widths. Both panels were withheld from RL. Some primitives are familiar. The scores apply to this test, with no claims about kernel speed or the official leaderboard.

| Training | External correct | Fused correct | Nonzero gradient steps | Training app cost |
|---|---:|---:|---:|---:|
| Shared warm checkpoint | 30/72 (41.67%) | 67/128 (52.34%) | — | — |
| Full | 93/216 (43.06%) | 203/384 (52.86%) | 30/72 | $3.6223 |
| Cheap only | 91/216 (42.13%) | 204/384 (53.13%) | 26/72 | $3.1324 |
| Selective | 93/216 (43.06%) | 205/384 (53.39%) | 25/72 | $3.7570 |

Each model produced four samples per prompt. I used the warm draws once across all comparisons. For the three trained arms, the denominators include three final checkpoints per arm. Across 2,000 draws there were 257 distinct prompt–source pairs. Repeated programs count toward model output frequency. They give little independent information about generalization.

| Paired comparison | External difference in percentage points (95% interval) | Fused difference in percentage points (95% interval) |
|---|---:|---:|
| Full minus warm | +1.39 [0.00, +2.78] | +0.52 [−0.78, +2.34] |
| Selective minus full | 0.00 [−1.39, +1.39] | +0.52 [0.00, +1.30] |
| Cheap only minus full | −0.93 [−2.31, 0.00] | +0.26 [0.00, +0.78] |

The [report](results/coverage-v1/report-831-832-833.json) uses 20,000 paired bootstrap samples of 18 formulas and eight fused families separately, after averaging within formula over the three seeds. These exploratory intervals condition on those training seeds and one matched generation schedule. They leave out variation from other training seeds and new decoding schedules. The full arm added just three external passes over the reused starting baseline, one each on Softplus, L1 and L2. The selective arm gained one L1 pass over full and lost one L2 pass. The fused full-arm gain came from the same SiLU skip example improving in all three seeds, offset by one softmax regression.

| Seed | Full external / fused | Cheap external / fused | Selective external / fused | Full / cheap / selective cost in USD |
|---|---:|---:|---:|---:|
| 831 | 30 / 68 | 31 / 67 | 31 / 69 | 1.28120 / 1.09583 / 1.31046 |
| 832 | 32 / 67 | 30 / 68 | 30 / 68 | 1.14594 / 1.03395 / 1.28161 |
| 833 | 31 / 68 | 30 / 69 | 32 / 68 | 1.19514 / 1.00258 / 1.16494 |

## What the audits changed

I ran nine on-policy Halo GRPO jobs on two H200s each, one for serving and one for training. Each began from the same Qwen3-4B warm checkpoint and produced a distinct rank-16 LoRA adapter. Each run used 24 single-turn steps with four generations per group, learning rate 5e-6 and a 1,024-token rollout cap. The same seed received the same prompts in the same order. The trainer sampled 34 of 40 eligible development prompts across the three seeds. All arms skipped verification when every program in a group was identical because there is no relative correctness signal.

The cheap verifier tests four rows at high risk of padding errors. The rule flags groups with a passing program that appears to center rows or use an unmasked reduction. The selective trainer flips a reproducible coin with probability 0.60 on flagged groups and 0.10 on other eligible groups. It uses the inverse-probability-weighted difference between full and cheap group advantages to correct inspected groups. Of 51 eligible groups, 26 were inspected against an expectation of 22.1.

**Every observed correction was zero.** I ran a [separate H200 replay](results/coverage-v1/replay.json) after training on every nonidentical group. I checked the cheap labels only where the trainer actually ran the proxy. The full arm contributes solely to checking GPU repeatability.

| Cheap labels versus GPU replay | Groups | Draws | Distinct prompt–source pairs | Wrong passes / wrong rejects |
|---|---:|---:|---:|---:|
| Selective, inspected | 26 | 104 | 67 | 0 / 0 |
| Selective, skipped, plus all cheap-only groups | 81 | 324 | 155 | 0 / 0 |
| Combined, deduplicated for the distinct-pair column | 107 | 428 | 178 | 0 / 0 |

The skipped groups include 25 from selective and 56 from cheap-only training. All their recorded advantages would have been the same with full GPU labels. That result is conditional on the sampled programs. Only 30 of 72 groups had the same multiset of programs for selective and full, and 28 of 72 for selective and cheap-only. The policies followed different trajectories despite matched prompts. A small endpoint difference cannot be attributed to a correction that never fired.

Only 81 of 216 scheduled steps had nonzero gradients, and 80 of those came from RMS or centered normalization. On these training draws the risk flag picked out all 25 selective groups with mixed GPU outcomes. A group containing both correct and incorrect programs can teach the model even when the cheap verifier gets every label right. Here the flag found useful gradients but no verifier errors.

## Why the cost result changed

| Training totals | Full GPU sessions | Distinct programs checked within sessions | GPU check seconds | CPU probe seconds | Combined verifier seconds | Trainer seconds |
|---|---:|---:|---:|---:|---:|---:|
| Full | 53 | 156 | 310.74 | 0 | 310.74 | 811.25 |
| Cheap only | 0 | 0 | 0 | 161.74 | 161.74 | 650.39 |
| Selective | 26 | 72 | 161.88 | 158.76 | 320.64 | 839.45 |

The CPU probe ran while both GPUs were allocated. It used 158.76 seconds against 148.86 seconds saved in full checks. The [earlier 51.5% saving](GAP_RESULTS.md) came from a separately executed verifier on fixed outputs with a 24-of-96 selection rule. Online RL changed both the billing setup and the audit rule. This comparison does not isolate their individual effects.

Modal's usage report grouped by training app includes startup and teardown. Times in the table sum instrumented durations across jobs. The nine training apps cost $10.5116. Shared generation and evaluation cost $4.9812, independent replay $0.6051, and setup and checks $0.0242. Total metered Modal usage was $16.1222. Credits and payment method are separate from usage.

## Verification and reproduction

All three paired evaluations encountered a device fault on the MSE prompt. The grader preserved the affected batch and reran every distinct program on that prompt in separate sandboxes. All MSE candidates still failed. No warm label changed across the three grades. Every shared prompt–source pair received the same binary grade across seeds. No evaluation draw was truncated.

From the repository root, regenerate the numerical report and validate the raw logs without launching compute.

```sh
python -m competition.triton_frontier.coverage_report --seeds 831,832,833
python -m competition.triton_frontier.coverage_crosscheck
python -m unittest competition.triton_frontier.test_coverage_report competition.triton_frontier.test_rl_external_panel
```

The [training launcher](modal_coverage_train.py) checks the warm checkpoint and saves adapter hashes. The [evaluation launcher](modal_coverage_eval.py) checks those hashes before generating. The [replay launcher](modal_coverage_replay.py) uses only archived sources for its independent GPU labels. The raw [archive](results/coverage-v1) includes the per-run manifests, gradients, programs, audit draws, verdicts and checkpoint paths. Weights remain on the Modal volume. Use a fresh output directory and volume for a new run to avoid mixing evidence.

## Next decision

Build a separate development set where the high-risk probe actually gives the wrong group advantage, starting with fresh variants of the gated softmax cases where padded logits caused 13 false accepts on two earlier prompts. Measure how frequently they occur on fresh rollouts. A useful audit needs to catch those errors while costing less than the GPU work avoided. Test CPU checks batched across groups and overlapped with serving, preserving the on-policy weight version and measuring both GPUs' billed time. Keep a separate natural-frequency holdout and a full-verifier control. I would require a repeatable full-training gain there before investing in a longer run.
