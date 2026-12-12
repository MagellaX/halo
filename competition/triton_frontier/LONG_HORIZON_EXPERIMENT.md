# Selective verification over kernel revision trajectories

The research question is whether a cheap CPU interpreter can guide each revision,
while full GPU verification of only a sample of *completed four-rollout groups*
preserves the model gain of full-reward RL. A one-turn cost saving does not answer
this question. This experiment measures a six-turn trajectory; it is a controlled
horizon extension, not a claim about 100-plus-turn agent training.

## Frozen comparison

- The starting checkpoint, 31 selected train prompts, 60 Halo GRPO updates,
  four siblings per group, temperature 0.8, top-p 0.95, training seed 735, H200
  training hardware, and `torch.compile`-relative reward are shared by both
  arms. The train prompts come from the frozen compiled-reward selection.
- At turns 1 through 5, both arms return the same CPU interpreter result for
  the current Triton source and ask for a revision. The final turn receives a
  strict GPU reward in the full arm. In the audit arm, every final candidate
  receives a CPU proxy score; a 25% group audit adds an inverse-probability
  correction to the group advantage. All sampled assistant turns receive the
  terminal group advantage. That is a deliberate simple credit rule, and
  reward dilution across turns is an unresolved risk.
- The frozen six-turn warm-checkpoint baseline uses the same prompts, sampling
  settings and GPU verifier on evaluation seeds 731, 732 and 733. Its separate
  run label is seed 734. Both trained adapters use run label seed 735.
- The 16-case fresh panel shifts parameters within the four training operator
  families. The eight-case novel panel combines operators into two families
  excluded from frontier training. Each case has three generation draws. The
  novel panel includes log-sum-exp, which was present as a primitive in the
  earlier curriculum; it is a composite-family test, not a wholly new
  primitive test.

## Evidence to collect

1. For each arm and panel, count strict correct kernels and kernels that are
   both correct and more than 1.05 times faster than `torch.compile` on the
   same H200. Compare matched case/seed outcomes with the warm checkpoint.
2. Report full GPU calls, CPU feedback sessions, final proxy sessions,
   summed verifier seconds, training wall time, and Modal cost. A reduction
   in GPU calls alone is not a total-cost result.
3. Fully verify the saved turn-1 and turn-3 sources and compare them with the
   already verified turn-6 source *within the same trajectories*. Count
   recoveries and regressions; do not treat six generation draws from one
   case as six independent tasks.
4. Inspect proxy/full disagreements in audited groups, groups with no useful
   preference, gradient norms, and any interrupted or failed jobs. The
   canceled seed-734 training attempts are not results: one had no updates,
   and the other lacked intermediate CPU-time accounting in its trace.

An operational positive signal would be a real turn-1-to-turn-6 gain on fresh
tasks, audited turn-6 quality close to full verification on matched cases,
and lower *total* training wall/cost. New-family improvement would make the
capability claim substantially stronger. One train seed cannot establish
noninferiority or robust transfer, even if its counts tie. If the curves
plateau or regress, the next change should follow the measured failure mode
(proxy errors, weak tasks, or terminal credit dilution) rather than simply
buying more optimizer steps.

## Completed training measurement (seed 735)

On the frozen 48-draw fresh panel, the untouched Qwen3-4B base produced 0
strict correct-and-faster final kernels, while the pre-RL warm checkpoint
produced 20. This is evidence for the warm-start pipeline, not for the
six-turn RL stage. The original-base run timed out after 34 cases and was
resumed from exactly those saved rows; the complete 48-row result is archived.
That original-base run used the older one-turn, eager-baseline evaluation, so
its 0/48 must not be presented as a matched six-turn compiled-baseline
comparison. The 48 draws are 16 fresh programs sampled with three generation
seeds, not 48 independent task families.

Both six-turn arms completed 60 updates. The audit arm made 50 strict GPU
verifier calls versus 183 for the full arm (72.7% fewer) and took 3,007 versus
3,705 seconds of training wall time (18.8% less). Each arm also ran 1,200 CPU
checks during revision turns. Summed CPU plus GPU verifier time was 6,120
seconds for audit and 6,068 for full, so this trace does **not** show a reduction
in total verifier work. The GPU calls and wall time are the concrete cost gains;
the held-out model-quality comparison is separate.

The audit trace had 38/60 groups with a nonzero learning preference versus
48/60 for full verification. Across adjacent revision pairs, 687/960 in audit
and 715/960 in full repeated identical source. Rerunning those identical
sources consumed 3,019 and 2,527 CPU seconds respectively. One repeated-source
pair in the full arm changed its CPU verdict on a new generated input, so
skipping all repeated checks would alter the feedback. These counts are from
the archived traces, not a measured result for a caching policy.

On the 24-draw novel-family panel, final strict correct-and-faster counts were
1 for the six-turn warm baseline, 1 for full-verifier RL, and 2 for audited RL.
GPU rechecking of the saved revisions found turn-1/turn-3/turn-6 counts of
2/1/1 for base, 2/2/1 for full, and 2/2/2 for audit. None of the three arms
gained a new correct-and-faster kernel between turns 1 and 6. The audited
model's extra final success was already present at turn 1; this panel does
not establish long-horizon repair or broad new-family transfer.

On the 48-draw fresh panel, final strict correct-and-faster counts were 20
for the warm baseline, 30 for full-verifier RL, and 33 for audited RL.
The matched case-bootstrap interval for the audited-minus-full rate is
-4.2 to +16.7 percentage points, and this is one training seed. The result
supports a gain over the warm checkpoint and a lower-GPU-call audited run in
this setup, but cannot establish audited noninferiority or turn-by-turn
improvement. Strict GPU rechecking of saved fresh revisions gave turn-1,
turn-3 and turn-6 counts of 22/21/20 for the warm baseline, 33/32/30 for
full-verifier RL, and 34/32/33 for audited RL. Within the same trajectories,
turn 1 to turn 6 produced one recovery and three regressions for warm,
zero recoveries and three regressions for full, and two recoveries and three
regressions for audit. The audited model did recover two fresh cases after
turn 1, but lost three. Even its stronger final score comes from a stronger
first-turn policy, not a net benefit from six revision turns.
An oracle allowed to retain any strictly correct-and-faster kernel among the
saved turns 1, 3 and 6 would score 23/48 warm, 34/48 full, and 36/48 audit,
versus final-turn scores of 20/48, 30/48 and 33/48. This is only an upper
bound using GPU labels and three saved turns; it is not a deployable cheap
selection policy. It shows that retention could recover at most three audited
successes on this panel, while the larger gap is the shortage of trajectories
that ever produced a successful kernel in the first place.
The gain is concentrated in SwiGLU residual (warm/full/audit: 1/9/9 out of 12)
and masked softmax fusion (5/8/11). Residual norm gate was already 12/12 in
all arms, while residual layernorm gate fell from 2/12 warm to 1/12 in both
trained arms. The audit-over-full edge on fresh is entirely in masked softmax;
the result is not uniform across operator families.

## Decision from this run

Selective audits reduced strict GPU calls and training wall time while this
single audited seed achieved a higher final fresh score than the matched
full-verifier seed. It did not reduce summed CPU-plus-GPU verifier work,
establish noninferiority, transfer convincingly to the novel composites, or
show that the model learns to improve kernels over a six-turn trajectory.
Six turns are also far shorter than the long agent trajectories implied by
the broader goal. We therefore cannot claim long-horizon RL scaling from
these results. The next training comparison should give each revision its
own credit signal and use tasks with room for genuine multi-step recovery.
Retaining a good earlier candidate is useful as an inference guard, but the
three-turn oracle bound above is too small to make it the main research bet.
The comparison needs a fresh paired run and held-out trajectory curves, not
just a larger final-pass count.

The audited seed-735 adapter was merged into a five-shard, 8.04 GB bfloat16
checkpoint on the `halo-frontier-cloud` Modal Volume at
`frontier-rl-modal-compiled2-audit-s735-60-t6-merged`. Its
[packaging manifest](results/frontier-rl-modal-compiled2-audit-s735-60-t6/halo_package_manifest.json)
records the base, adapter, and source revisions. Packaging checked that the
shards and configuration were written. An independent [Modal H200 load and
one-token inference](https://modal.com/apps/alphacr792/main/ap-TTRP2GDTVgU3osQTGq0VyW)
then passed in 19.0 seconds. This validates checkpoint loadability, not
full judge evaluation of the merged model.

Prior work already trains multi-turn CUDA kernel writers, including
[Kevin](https://proceedings.iclr.cc/paper_files/paper/2026/hash/86ba836d4c5dd859d795a172911745e2-Abstract-Conference.html).
[LEAP](https://arxiv.org/abs/2608.01804) studies selective multi-turn
expansion and reward dilution. This experiment's narrower contribution is
the measured cost and model-quality tradeoff of selectively auditing the
expensive final GPU reward while using cheap feedback inside a trajectory.
Kevin splits trajectories into turn-level training samples and assigns
discounted future kernel scores to each turn. Its headline inference metric
selects the best verified kernel in a trajectory. Here every sampled turn gets
one terminal group advantage and the final emitted kernel must pass. Those
different credit and selection rules prevent direct score comparisons; they
also identify two plausible failure modes if extra revisions do not help.
