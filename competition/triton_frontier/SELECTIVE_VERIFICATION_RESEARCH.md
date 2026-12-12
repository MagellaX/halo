# Selective verification: what the next experiment must establish

The question is whether a cheap reward estimate for every rollout group, plus
randomized full verification of some groups, can train toward the **full GPU
verifier's objective** with less total compute and no meaningful loss of
held-out model quality. Kernel generation is the testbed, not the general
claim. Our group-level correction is `q + I/p * (a - q)`, where `q` is the
proxy-derived GRPO advantage vector, `a` is the complete full-verifier group
advantage vector, `I` is the audit indicator, and `p > 0` is its recorded
inclusion probability. Conditional on the sampled group and a correct audit
coin, the corrected vector has expectation `a`. That identity says nothing by
itself about finite-run optimizer trajectories or external quality.

## What the literature actually covers

* [Multi-Fidelity Policy Gradients](https://arxiv.org/abs/2503.05696) uses
  cheap, imperfect data as a control variate for an unbiased on-policy
  gradient. It finds that the benefit shrinks when cross-fidelity gradient
  correlation collapses. This is a close methodological ancestor, so the
  generic control-variate idea is not a novelty claim.
* [Verifier Errors in RLVR](https://arxiv.org/abs/2609.35677) studies partial
  audits during language-model training. In its constructed language-model
  task, auditing one quarter of accepted responses retained most of the
  correctness gain of full auditing. This is stronger precedent for sparse
  audits, though its verifier-error setup and cost accounting differ from
  CPU/GPU kernel checks.
* [Decision-Observable RL](https://arxiv.org/abs/2611.40092) combines a
  biased proxy, purchased audits, and purchased true outcomes with a
  doubly-robust return. Its long-horizon hidden-event problem is different,
  but it shows that priced audit learning is an active research area.
* [Dr. Kernel](https://arxiv.org/abs/2602.05885) and
  [Makora's kernel RL study](https://arxiv.org/abs/2602.11000) show why
  broad, dynamic kernel training needs robust GPU feedback and a model that
  can already produce nonzero successful rollouts. Makora starts from a much
  stronger frontier model; those absolute benchmark numbers are not a fair
  target for our 4B model.
* [DRTriton](https://github.com/Optimization-AI/DRTriton) supplies an
  MIT-licensed constraint-based PyTorch program generator covering more than
  60 operators, a public 2,932-pair SFT dataset, and open Qwen2.5-Coder-7B
  checkpoints. Its curriculum grows from one to two to five operators over
  thousands of RL steps. This is a concrete route to a broader training
  distribution or a stronger declared warm start. Adapting its task contract
  to ours and excluding any overlap with external evaluation is required;
  its Qwen2.5-based checkpoint also needs a Halo GRPO compatibility check.
  Its published performance is not evidence for our audit method.
* [CUDA Agent](https://cuda-agent.github.io/static/pdf/CUDA_Agent_Arxiv_Version.pdf)
  independently combines broad synthetic problems, an execution/profiling
  environment, and staged RL. It reinforces the point that more RL steps on
  four templates cannot replace task coverage and executable feedback.
* [KernelBench-Verified](https://github.com/facebookresearch/kernel_bench_verified)
  uses multiple hidden input distributions and a strong TF32-enabled baseline.
  Our external adapter borrows that structure, but is not its official score.

## Our evidence and its boundary

The matched three-seed, 60-step runs on our original fused-kernel distribution
cut strict GPU verifier calls from 551 to 131 and summed CPU+GPU verifier time
from 5796.7 to 1698.7 seconds. Those are real **cost** results. The paired
full- and audited-policy quality on the related 48-case panel was close, but
the eight-task novel-composite panel had almost no successes for either arm.
The separately preregistered 41-task external check found 0 correct among the
18 tasks whose reference could be scored; 23 reference preflights failed with
CUDA OOM. The model currently gives no positive broad-transfer signal under
that protocol. More iterations on only the original templates would not
resolve this.

## Decisive design for the claim

1. Fix a broad training distribution and **disjoint task families** for
   evaluation before training. Resource-bound the evaluator and verify the
   reference on every selected task before model sampling; count exclusions.
2. Warm-start to nonzero verified success on several training families.
   Without that, group advantages are mostly zero and the audit method
   cannot show quality preservation on broad tasks.
3. On an on-policy calibration stream, measure full-vs-proxy advantage
   residuals, proxy/full verifier time, and residuals by family and training
   step. A proxy that is as slow as the full check or uncorrelated with it
   cannot save useful training compute.
4. Freeze one audit rule with positive inclusion probability for every group;
   compare full, uniform-audit, targeted-audit, and proxy-only policies from
   identical warm starts. Record actual complete group rewards on selected
   audits, the coin and its probability, GPU calls, CPU time, server time,
   training time, and all failed rollouts. Do not select the best seed.
5. Plot held-out **true** correct-and-faster rate against both steps and
   total cost, with paired confidence intervals over seeds and tasks. Include
   reward-hack probes and the quality of external task families. A winning
   point is a real quality gain at lower total cost, or matched quality at
   substantially lower cost, with uncertainty narrow enough to be useful.

The live targeted-audit arm is an intermediate check of item 4 on the narrow
distribution. It does not substitute for items 1-3 or the broad quality gate.
The negative external result makes a broad training curriculum and a viable
resource-bounded verifier the next technical bottlenecks.

### Live audit-allocation diagnostic

`python -m competition.triton_frontier.analyze_online_audit_variance --arm
targeted` reads all three completed 60-step targeted-policy traces. Among 162
nondegenerate groups, 37 were fully audited. Using each recorded inclusion
probability to estimate the **conditional audit variance of the normalized
advantage vector**, the observed targeted schedule gives 0.0176 average
squared error; a uniform 25% rule on these same realized groups gives an
estimated 0.0633 (expected 40.5 audits). The seedwise targeted/uniform ratios
are 0.143, 0.584, and 0.143. This is a promising on-policy noise diagnostic,
not a held-out quality win. Full rewards are missing on unaudited groups, so
the estimates depend on inverse-probability weighting and are noisy at this
audit count. The uniform counterfactual holds the *targeted policy's sampled
groups* fixed; a uniform-trained policy would follow another trajectory.

### Completed live quality check

The missing targeted-policy seed 733 fresh-panel run completed on an H200
([Modal job](https://modal.com/apps/alphacr792/main/ap-0Ap8IrBW8BjO6zHmPkE9sC)).
Its 16 cases at three generation seeds scored 11, 12, and 11 correct and
more than 1.05x faster than the compiled reference: 34/48. With all three
training seeds now evaluated on the same related panel:

| 60-step policy | Correct and faster / 144 | Strict GPU calls | CPU + GPU verifier seconds | Trainer wall seconds |
| --- | ---: | ---: | ---: | ---: |
| Full | 110 | 551 | 5796.7 | 6520.8 |
| Uniform 25% audit | 111 | 131 | 1698.7 | 2425.2 |
| Targeted audit | 105 | 106 | 1534.4 | 2262.2 |

The verifier-time sums de-duplicate byte-identical candidate source within
each rollout group, matching the actual GPU call counts. The targeted rule
used `p=0.7` for all-proxy-pass groups and `p=0.1` otherwise, with positive
inclusion in both strata. It saved another 25 GPU calls and 164.3 verifier
seconds versus uniform auditing, but yielded five fewer correct-and-faster
outputs than full verification and six fewer than uniform auditing. Each
targeted training seed was one or two outcomes below its matched full seed.
This is a modest observed quality gap on a related panel, not evidence that
targeted allocation preserves quality more reliably. The lower conditional
audit variance and lower cost therefore do **not** justify replacing uniform
auditing in the current result. The broad external-transfer result remains
negative, independent of this within-distribution comparison.
