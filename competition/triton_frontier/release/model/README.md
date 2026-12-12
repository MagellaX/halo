---
license: apache-2.0
base_model: Qwen/Qwen3-4B-Instruct-2507
datasets:
  - alpha69420/halo-kernel-audit-data
library_name: transformers
pipeline_tag: text-generation
tags:
  - triton
  - white-circle-halo-competition
  - reinforcement-learning
---

# Qwen3-4B for fused Triton kernels

On 16 edited kernel formulas, the merged model produced **22/48** kernels
that passed all three correctness checks and ran more than **1.05×** as
fast as compiled PyTorch on an H200. Original Qwen scored **0/48** and
the supervised warm start scored **19/48**. Three draws per formula
share a prompt. All four operator families appeared in training.

This is the merged **seed 731** checkpoint for the White Circle Halo
Competition, `ft-hf` track. Team lead: [@MagellaX](https://github.com/MagellaX).
The [writeup](https://huggingface.co/spaces/alpha69420/halo-kernel-audit-writeup)
covers the method, costs and failure cases.

## What the test measures

Each pair changes the order of operations while keeping inputs, shapes and
sampling seeds fixed. For example, one version applies SiLU before multiplication
and the other applies it afterward. After masking numeric constants, none of
the 16 edited references match a training reference structurally. All 16
controls do. The [protocol](https://github.com/MagellaX/halo/blob/submission/ft-hf/competition/triton_frontier/CONTRAST_TEST.md)
specified separate scores and a primary test requiring correctness on both sides.

| Checkpoint | Edited formulas correct and fast | Both correct | Both correct and fast |
|---|---:|---:|---:|
| Original Qwen3-4B | 0/48 | 0/48 | 0/48 |
| After both supervised stages | 19/48 | 16/48 | 16/48 |
| Merged audited model | 22/48 | 20/48 | 20/48 |

Of 96 original Qwen responses, 91 failed the kernel wrapper contract and five
had syntax errors. Warm SFT is the closer comparison for the effect of RL
and merging. The merged model solved both versions on all three draws for
only one pair.

On a separate parameter-shift panel the merged model scored 37/48. All 16
references share training structure after masking constants. Unmerged audited
adapters showed little transfer to eight new composite programs. Across three
training seeds on the paired task, unmerged proxy-only adapters solved 67/144
pairs, full verification 61/144 and selective audits 58/144.

On 1,223 GSM8K questions, strict final-answer accuracy fell from 1,071 correct
for the base to 956 for warm SFT and 952 for the merged model. Allowing an
extra closing delimiter recovered 142 of the 159 newly missed answers.
See the [transfer report](https://github.com/MagellaX/halo/blob/submission/ft-hf/competition/triton_frontier/TRANSFER_RESULTS.md)
for prompt sensitivity checks. A later pipelined RL study used different
checkpoints and correctness-only evaluations. Its costs and scores do not
describe this model.

## Training and provenance

Trained with Halo (https://github.com/whitecircle/halo). The training and
evaluation code uses the [kernel environment by Josephrp (Tonic)](https://github.com/Josephrp/halo-1/blob/7284eb57692bca85f24f619e1e5c60bd7832be08/halo/environments/tasks/coding/kernels.py).

The [base model](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)
is Qwen3-4B-Instruct-2507 under Apache 2.0. Halo trained LoRA adapters on
the [synthetic dataset](https://huggingface.co/datasets/alpha69420/halo-kernel-audit-data).
The first stage ran 558 steps on 186 curriculum rows. The second used
the step-20 checkpoint from a 120-row frontier dataset. After merging
each stage, Halo ran 60 one-turn GRPO updates with four samples per group.
Of 31 selected prompts, 30 appear twice each in the trace.

A CPU interpreter estimated rewards. Random whole-group H200 audits checked
correctness and speed against `torch.compile`. The final adapter was merged
into five bfloat16 safetensors shards with 8,044,981,832 bytes of weights.
The [package records](https://github.com/MagellaX/halo/tree/submission/ft-hf/competition/triton_frontier/results/frontier-rl-modal-compiled2-audit-s731-60-merged)
include source revisions and SHA-256 checksums.

## Reproduce the evaluation

From the [competition checkout](https://github.com/MagellaX/halo/tree/submission/ft-hf),
run on one H200 in the Halo 1.3.0 image. Generated kernels require isolated
execution and independent verification before use.

```bash
python -m competition.triton_frontier.eval_public \
  --model alpha69420/halo-kernel-audit-qwen3-4b \
  --panel contrast --panel-seed 638973155 --turns 1 --benchmark-baseline compiled
```

For the baseline, use `--model Qwen/Qwen3-4B-Instruct-2507` and
`--revision cdbee75f17c01a7cc42f958dc650907174af0554`.
The evaluator uses temperature 0.8, top-p 0.95 and three sampling seeds per
pair. The `HALO_KERNEL_EVAL` record reports edited-formula successes under
`contrast.total.changed_fast` and joint successes under `contrast.total.both_fast`.
The overall count pools all 96 outputs.
