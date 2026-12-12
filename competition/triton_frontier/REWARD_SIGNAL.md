# What did full GPU verification add?

The three paired runs show that selective auditing saved verifier time and
retained most of the full model's gain on related programs. They leave open
whether audits taught the model to choose faster implementations. A comparison
with the cheap proxy alone gives a different answer depending on the panel.

## Recompute from the archived H200 runs

```bash
python -m competition.triton_frontier.analyze_reward_signal
python -m competition.triton_frontier.audit_break_even
python -m competition.triton_frontier.release.build_evidence
```

The [analysis](analyze_reward_signal.py) reads JSON records without executing
candidate kernels. It checks training case order, release selection, logged
full rewards and advantages, evaluation prompt and source hashes, sampling
settings and verifier identity. It matches training seed, case and sampling
seed within each panel. The public merged checkpoint has its own
[evaluation](SELECTIVE_AUDIT_RESULT.md). This comparison uses unmerged adapters.

## Score the actual objective

A failure earns zero. For a correct kernel with geometric speedup s against
compiled PyTorch, the [training reward](rl_trainer.py) is
`0.25 + 0.75 × clip(log2(s), 0, 1)`. The mean includes all failed draws.
The separate success count requires correctness and speedup above 1.05×.

| Panel | Warm SFT once | Full RL | Audited RL | Mean reward, warm / full / audit |
| --- | ---: | ---: | ---: | ---: |
| Related parameter variants | 22/48 | 110/144 | 111/144 | 0.3637 / 0.5511 / 0.5648 |
| Same programs, larger shapes | 28/48 | 127/144 | 127/144 | 0.5183 / 0.7347 / 0.7341 |
| New compositions | 2/24 | 6/72 | 5/72 | 0.0746 / 0.0741 / 0.0609 |

Each RL column covers training seeds 731, 732 and 733. Each checkpoint has
three draws per program. The larger sizes use the [same 16 formulas](stress_panel.py)
up to 512 × 4096. The two panels share structure, and repeating generation
or the warm reference does not create independent tasks.

Every correct full or audited output cleared 1.05× on both related panels.
At the existing secondary threshold of 1.5× the scores were 74 versus 80
on the original panel and 100 versus 98 on larger shapes, full versus audit.
These counts alone cannot separate improved timing from increased correctness.

Among the 144 related pairs, 105 passed on both sides, six passed only with
auditing, five only with full verification and 28 failed on both sides. Of the
105 joint passes, 91 had byte-identical source. The observed +0.01364 mean
reward difference for audit decomposes into +0.01017 from pairs with exactly
one pass, +0.00328 from timing the same code, and +0.00019 from pairs with
two different correct sources. Identical source can receive different timings
across jobs. This is weak evidence for an optimization advantage.

## Is paying for audits worthwhile?

The two seeds with complete proxy-only evaluations are 731 and 732.
Seed 733 has a training trace but lacks proxy evaluation rows. Restricting
every arm to the two matched seeds gives the following comparison.

| Method | Related | Larger shapes | New compositions | Summed verifier seconds |
| --- | ---: | ---: | ---: | ---: |
| Proxy only | 70/96 | 87/96 | 4/48 | 290.2 |
| Uniform audit | 75/96 | 86/96 | 3/48 | 1,369.5 |
| Full verification | 74/96 | 84/96 | 4/48 | 3,682.7 |

That is about 4.7× the proxy work to add audits at the same 60 steps.
The original-panel gain did not repeat on the other panels. The comparisons
use equal training steps, and exclude generation, setup, evaluation and billing.
A cost-matched comparison will need to measure those costs too.

## Where speed could matter

Replay the 155 nondegenerate full-verifier groups, retaining the GPU truth
for correctness but deleting the speed bonus. Apply the trainer's sample
standard deviation floor of 0.01 and epsilon of 0.0001 to both reward vectors.
The cosine between the concatenated full and binary advantages is 0.9832.
The squared residual divided by the squared norm of full advantages is 0.0333.
The 30 groups where all four kernels passed account for 98.55% of that
squared residual. This isolates the speed bonus using oracle labels. The
CPU proxy can make additional errors. Neither calculation measures gradients
or predicts a new training trajectory.

For those 30 groups the median gap between fastest and slowest measured
speedup was 0.0100×, with a maximum of 0.0347×. For 30 repeated case/source
pairs the median range across runs was 0.0166× after removing duplicates
within each group. The two samples have different repeat counts and execution
conditions. These ranges motivate repeated timing before treating small gaps
as reliable rankings. They do not establish a noise floor.

## Does the proxy justify its own cost?

Consider a competing estimator that skips the CPU and uses the entire verifier
budget to check random groups on the GPU. It assigns zero to skipped groups
and scales a checked group's advantage by the inverse inclusion probability.
Both estimators target the same normalized advantage in expectation, conditional
on the group and its GPU reward. This comparison deliberately keeps the group
fixed. A training run could diverge immediately after its first update.

The [replay](audit_break_even.py) verifies each source hash, reproduces each
audit coin from seed, step, group and case, and checks the logged updates.
Of 180 groups, 30 were identical-source groups. The uniform arm audited 38
of the remaining 150 groups at probability 0.25. Only these 38 reveal both
signals. Repeated source within a group receives one GPU check, giving 131
checks across 152 rollout slots. Both checks gave the same pass/fail label
in all 152 slots, including seven where both reported errors. The errors
count as failures under the training objective. Only six sampled groups
had four correct outputs.

Let F and Q be the full and proxy group advantages. Average squared errors
over all four coordinates of each observed group. Let C and G be summed CPU
proxy wall seconds and full verifier seconds on these same groups.

- The audit estimator with probability p costs C + pG in expectation.
  Its mean squared error is (1/p − 1) mean[(F − Q)²].
- A GPU-only sampler can check a fraction q = min(1, p + C/G) without
  exceeding that time. Its error is (1/q − 1) mean[F²].
- If q reaches one, use full verification. Otherwise the correction wins on
  this measure when mean[(F − Q)²] / mean[F²] is below (1/q − 1) / (1/p − 1).
  This assumes additive work and unchanged costs. It ignores training dynamics,
  parallel scheduling and billed dollars.

For the 38 observed groups, C = 106.56 s and G = 1,276.46 s. A new random
draw at p = 25% would cost 425.68 s in expectation, allowing q = 33.35% for
the GPU-only sampler. The observed residual ratio is 0.0261 against a break-even
value of 0.6662. The table computes each row's budget from its own groups.

| Training seed | Observed / eligible | Corrected error | GPU-only random error | Proxy alone |
| --- | ---: | ---: | ---: | ---: |
| 731 | 14 / 50 | 0.0000009 | 1.1183 | 0.0000003 |
| 732 | 18 / 51 | 0.0296 | 0.8921 | 0.0099 |
| 733 | 6 / 49 | 0.1616 | 1.1007 | 0.0539 |
| Pooled | 38 / 150 | 0.0396 | 1.0105 | 0.0132 |

The proxy alone has lower single-group error here. At p = 0.25 the unbiased
correction necessarily triples this conditional error versus directly using Q.
Using Q alone can systematically bias the objective. A learned-policy benefit
requires a separate experiment. The GPU-only sampler is a calculated baseline,
never trained in this comparison. The 425.68 s replay budget covers only these
38 groups. The headline 1,698.7 s is measured across all three audit runs.

**Sensitivity.** One group (seed 733, step 28) contributes 62.6% of pooled
residual error. To stress the observed agreement, enumerate every binary label
flip pattern per group and use dynamic programming to find the worst pooled
error at each total flip count. Duplicate source shares a label within a group.
Keep GPU truth, timings, probabilities and rollouts fixed. With up to eight
adversarial flips, the worst corrected error is 0.9323. Nine can raise it to
1.0267, above 1.0105. Seed 733 alone can lose the edge with two flips.
This is a finite-sample sensitivity calculation. It gives no safe disagreement
rate for future workloads or guarantee about unseen groups.

## What changed in the packaged checkpoint?

The base model failed the required wrapper interface on every draw. Warm SFT
and the packaged model shared 22 passes. The packaged model gained 15 and
both failed 11. SwiGLU contributed eight gains, masked softmax five, LayerNorm
two and RMSNorm zero. In SwiGLU the three remaining failures read a column
vector using a row offset. The prompt did not state that vector shape.

Compare parsed Python reference functions against all 306 SFT messages and
31 selected RL prompts. No evaluation prompt or exact function matches.
Replacing every numeric literal by zero yields matches for 16/16 related
programs and 0/8 new compositions. Applied to generated implementations versus
SFT teacher code, the same screen matches 16/37 successful merged outputs.
It is sensitive to variable names and equivalent rewrites. It cannot prove
memorization or establish independence.

The [paired semantic test](CONTRAST_TEST.md) asks whether the model can
change its computation when a familiar formula is edited.

## One follow-up experiment

Start from correct Triton implementations and let the model choose a launch
configuration for a given workload and shape. Use the same four feasible
choices for each policy, such as 1, 2, 4 or 8 warps for a compatible
row reduction. Keep correctness checks on every candidate. Change only the
training feedback. This isolates configuration choice from writing the kernel.

1. On calibration workloads, repeat timings in randomized order with duplicate
   implementations as controls. Stop if the winning configuration is constant,
   varies with timing noise, or a strong fixed heuristic already closes the gap.
2. Freeze disjoint workload families and shapes for evaluation. Use a cheap
   timing predictor fit only on calibration data, then compare proxy-only,
   random full checks without a proxy, group-corrected audits and full
   verification. All-correct groups give a binary proxy zero preference, so
   the random full-check control is essential.
3. Evaluate each policy's first choice blind on the GPU. Score invalid choices
   zero and valid ones by fastest valid time divided by chosen time. Report
   correctness, latency and paired results by family and training seed.
   Compare against a fixed configuration, a shape heuristic and exhaustive
   [Triton autotuning](https://triton-lang.org/main/python-api/generated/triton.autotune.html).
4. Count calibration, prediction, compilation, failed attempts, GPU verification
   and trainer time. A useful outcome beats both cheap controls and approaches
   full feedback at lower measured cost on held-out workloads. Predeclare the
   allowed quality gap and cost budget before training. A win here establishes
   configuration selection only. It would not establish broad kernel synthesis.
