# Can CPU feedback cause kernel repair?

The six-turn audited RL run produced a stronger first-turn kernel policy, but
turn 6 was slightly worse than turn 1. In its training trace 687/960 adjacent
revision pairs repeated identical source, and only 31/960 intermediate pairs
changed CPU proxy pass/fail state. This preflight asks whether better *cheap*
feedback can cause useful revisions before another RL training run is funded.

## Frozen test

- Model: seed-735 audited six-turn adapter at step 60, held fixed.
- Prefix: the same saved first-turn kernel from the audited evaluation for
  both continuations. The source, rather than the original unarchived assistant
  completion, is replayed as the first assistant message.
- Selection: numeric first-turn CPU failures that also failed strict GPU
  verification, chosen by a fixed hash of case and seed. Eight parameter-shift
  prefixes (4 residual LayerNorm, 2 masked softmax, 2 SwiGLU) and 16 novel
  composite prefixes (8 prefix sum, 8 log-sum-exp) are selected before seeing
  either continuation. This is a targeted repair panel, not an unbiased sample
  of overall task quality. After the first four LayerNorm pairs had completed,
  the run order was changed to interleave the same frozen cases by family, so
  an incomplete credit-limited run would include both fresh and novel tasks.
  The already completed pairs were preserved and are skipped on resumption.
- Arms: current generic CPU feedback versus CPU feedback adding the failing
  coordinate, expected and actual values, and max absolute/relative error.
  Both use one tiny CPU interpreter test, the same generated input seed per
  case/turn, the same model, and the same sampling seed. Arm order alternates.
- Horizon: eight total model turns. Strict H200 verification is run on the
  shared first-turn source and each arm's turn-4 and turn-8 sources. The
  verifier uses the same `torch.compile` baseline and >1.05x speed gate.
- Outcomes: paired correct-and-faster recoveries at turns 4 and 8, exact source
  change rate, strict correctness, CPU and GPU verifier seconds, and job wall
  time. Report every completed pair and any incomplete budget stop.

The predeclared go signal is at least four *additional* detailed-only strict
recoveries at turn 8 among 24 paired prefixes, with no comparable increase
in detailed-arm regressions. That would justify a later trained comparison
with turn-level credit, a longer horizon, and held-out trajectory curves. A
positive fork result would establish feedback-driven inference repair only;
it would not itself prove long-horizon RL scaling.

The first Modal invocation used one H200 with a 5,400-second hard timeout and
stopped after the initial pairs so the ordering could be corrected. The resumed
invocation has a 4,000-second hard timeout and stops starting new pairs after
3,300 seconds. Together these caps keep the expected H200, four CPU cores and
32 GiB memory charge below the $9.66 credit balance observed before launch at
the published rates. No paid over-credit run is intended.

## Observed partial preflight

Both Modal invocations were stopped after eight complete matched pairs: four
fresh residual LayerNorm, one fresh masked softmax, one fresh SwiGLU, one novel
prefix sum, and one novel log-sum-exp. This was a deliberate credit allocation
to leave enough for merged-model evaluation; it did not reach the predeclared
24-pair go signal. The [selection](results/frontier-repair-fork-audit-s735-h200-v1/selection.json),
[paired traces](results/frontier-repair-fork-audit-s735-h200-v1/pairs.jsonl),
and [analysis](results/frontier-repair-fork-audit-s735-h200-v1/analysis.json)
record all completed cases. The two app runs are linked in the
[summary](results/frontier-repair-fork-audit-s735-h200-v1/summary.json).

No prefix was strict correct-and-faster at turn 1. At turn 8, neither generic
nor detailed CPU feedback recovered any of the eight. At turn 4, generic
feedback recovered one masked-softmax kernel with 2.38x speedup over compiled
PyTorch; that kernel was lost by turn 8. Detailed feedback had zero turn-4
successes. The arms changed source 20/56 and 18/56 adjacent transitions
respectively, so the negative final result is not merely identical-code
repetition. Generic feedback produced four CPU-proxy passes across its 56
probes; detailed produced none. These targeted, incomplete pairs do not prove
that numeric feedback is generally harmful, but they give no positive signal
for spending the remaining credits on a longer version of this same repair
policy. The strict turn-4/turn-8 checks were only measured here; retaining a
turn-4 candidate during normal deployment would require a way to select it.
