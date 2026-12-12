# Can a kernel writer follow a small change to the formula?

**Completed December 12, 2026.** The [transfer and regression report](TRANSFER_RESULTS.md)
covers 12 checkpoints and 1,152 generated kernels on H200s. The paired panel
used seed 638973155. The original 16-program comparison and its hashes remain
unchanged.

## Why this test

Parameter shifts can reward a memorized template. Wholly new operators
change too many things at once to identify what failed. Following
[Gardner et al.](https://aclanthology.org/2020.findings-emnlp.117/), make
one meaningful edit to a familiar computation and score both sides.

Each pair shares its input generator, three test shapes, tensor seeds, data
types, coefficient, output shape and decoding seeds. Both prompts explicitly
identify the one-dimensional bias or weight. The first test uses 64 columns.
The two larger tests have odd widths, where padded lanes can corrupt reductions.

| Family | Control | Changed |
| --- | --- | --- |
| SwiGLU | Apply SiLU, then multiply by the up projection | Multiply, then apply SiLU |
| RMSNorm | Add the skip after gating | Gate the skip too |
| LayerNorm | Add the skip after gating | Gate the skip too |
| Masked softmax | Modulate probabilities with the residual | Modulate logits before masking and softmax |

The [generator](contrast_panel.py) creates four pairs per family. An integer
seed selects new coefficients, dimensions and tensor seeds. The reference
screen on development seed 527 finds 16/16 controls and 0/16 changed functions
with the same Python structure as a training reference after masking numeric
literals. These are four familiar families. The edits test local adaptation.
They do not establish broad transfer.

## Evaluation contract

1. Fix checkpoints and choose an independent panel seed before scoring.
   Record the seed and panel hash. Keep the same seed for every model.
   Do not select seeds, checkpoints or tasks based on these results.
2. Every teacher must pass all three GPU tests for its own task. Exchange
   the two teachers and require all three tests to fail numerically in
   both directions. A crash, compile error or missing launch invalidates
   this check. The run must stop on any invalid pair.
3. Use one H200, one turn, temperature 0.8, top-p 0.95 and three sampling
   seeds. Pair index i uses 731, 732 and 733 plus 1000i for both variants.
   Each checkpoint produces 96 outputs on 32 prompts.
4. The primary count is **both correct** out of 48 matched draws. Also report
   **both correct and above 1.05× compiled PyTorch** and the two marginal
   scores, by family. Failures stay in the denominator. There are 16
   program pairs with three correlated samples each. Repeated samples are
   not independent programs.
5. Compare base, warm and merged models. For a claim about selective auditing,
   separately compare full, uniform audit and proxy-only training under
   matched seeds and budgets. If the full policy gains nothing over warm
   on changed programs, there is no transfer gain to preserve there.

## Commands

From the head checkout on an isolated cloud GPU runner, set MODEL to an
immutable local snapshot and SEED to the judge's chosen integer in [0, 2³¹).
For a public Hub ID add `--revision` with its commit SHA.

```bash
python -m competition.triton_frontier.eval_public \
  --model "$MODEL" --panel contrast --panel-seed "$SEED" \
  --benchmark-baseline compiled --turns 1
```

The output directory includes `panel/panel.json`, `panel/panel.sha256`,
`panel/cross_checks.jsonl`, `base.jsonl` and `summary.json`. The evaluator
labels the supplied model `base` even when it is a merged checkpoint.
Check the panel hash before comparing results. The `contrast` summary
contains both joint and marginal counts.

## Inspect the existing evidence without running generated kernels

```bash
python -m competition.triton_frontier.release.build_evidence
python -m competition.triton_frontier.audit_break_even
python -m competition.triton_frontier.release.publish_small_assets space --preview /tmp/halo-new-preview
python -m unittest competition.triton_frontier.test_evidence
```

The preview writes a self-contained HTML file into a new folder. It uses
archived one-turn GPU outputs only. The sensitivity slider changes a
hypothetical CPU-label error budget in the recorded groups. Neither this
viewer nor the unit fixtures score new model outputs.
