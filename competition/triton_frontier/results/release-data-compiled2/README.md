---
license: apache-2.0
configs:
  - config_name: curriculum
    data_files:
      - split: train
        path: curriculum_sft.jsonl
  - config_name: frontier
    data_files:
      - split: train
        path: frontier_sft.jsonl
  - config_name: rl
    data_files:
      - split: train
        path: selected_rl_prompts.jsonl
  - config_name: related
    data_files:
      - split: test
        path: fresh_eval.jsonl
  - config_name: composite
    data_files:
      - split: test
        path: novel_eval.jsonl
  - config_name: contrast
    data_files:
      - split: test
        path: contrast-eval-638973155.jsonl
---

# Synthetic Triton kernel training and evaluation data

This release contains the training inputs and three evaluation panels for the
[merged seed-731 model](https://huggingface.co/alpha69420/halo-kernel-audit-qwen3-4b).
The **contrast** panel tests whether the model follows a change in the order
of operations. In the first pair, the control asks for `silu(z) * up` and the
edited prompt asks for `silu(z * up)`. Both use the same inputs and test shapes.

| Configuration | Split | File | Rows | What a row represents |
|---|---|---|---:|---|
| `curriculum` | train | `curriculum_sft.jsonl` | 186 | One supervised chat from 62 programs at three shapes |
| `frontier` | train | `frontier_sft.jsonl` | 120 | One second-stage chat from 40 programs at three shapes |
| `rl` | train | `selected_rl_prompts.jsonl` | 31 | One prompt selected for GRPO. The seed-731 trace used 30 of them twice each |
| `related` | test | `fresh_eval.jsonl` | 16 | One parameter shift in a familiar operator family |
| `composite` | test | `novel_eval.jsonl` | 8 | One program from two new composite families |
| `contrast` | test | `contrast-eval-638973155.jsonl` | 32 | One side of a pair, with 16 controls and 16 edited formulas |

## Load a pair

```python
from datasets import load_dataset

panel = load_dataset("alpha69420/halo-kernel-audit-data", "contrast", split="test")
pair = {r["variant"]: r for r in panel if r["pair"] == "pair_00"}
assert pair["control"]["tests"] == pair["changed"]["tests"]
for variant in ("control", "changed"):
    print(pair[variant]["files"]["prompt.txt"])
```

### Row fields

* **Supervised training.** `messages` contains the system instruction, user prompt
  and assistant teacher kernel, each with `role` and `content`.
* **RL selection.** `case`, `family`, `split` and `prompt` identify the task.
  `selection`, `sampled_correct` and `sampled_unique_sources` describe the selection screen.
* **Related and composite.** Each row has `case`, `family`, `prompt`,
  `reference_py`, `task_py` and `task_yml`. These last three strings contain the
  PyTorch reference and input generator, type definitions and test specification.
* **Contrast.** `case` is unique. Group by `pair` and use `variant` to distinguish
  the familiar formula (`control`) from its edit (`changed`). `family` identifies
  the operation. The original row label `split` is `contrast` and the Hub split
  is `test`. `draw_index` is the zero-based pair index. `tests` lists rows, columns
  and input seeds. `files` contains the strings `prompt.txt`, `reference.py`,
  `task.py` and `task.yml`. The last file specifies three tests and two benchmark
  shapes. `prompt_sha256`, `reference_sha256` and `task_sha256` hash the UTF-8
  bytes of the prompt, reference and `task.yml`. `teacher_sha256` identifies the
  separate teacher kernel that the generator can reconstruct.

## What the evaluation measures

The [paired protocol](https://github.com/MagellaX/halo/blob/1a10ac9371fac235aeba020dbcdb510c22ba5f79/competition/triton_frontier/CONTRAST_TEST.md)
uses four pairs each for SwiGLU, RMSNorm, LayerNorm and masked softmax.
Within a pair, both formulas share the input generator, shapes, coefficients,
input seeds and decoding seeds. Each checkpoint produced three one-turn
samples per prompt on H200. For pair index `i`, the sampling seeds were
731, 732 and 733 plus `1000 * i`. This gives **48 edited draws and 48 control
draws per checkpoint**. The three samples of each formula are correlated.

The [archived results](https://github.com/MagellaX/halo/blob/1a10ac9371fac235aeba020dbcdb510c22ba5f79/competition/triton_frontier/TRANSFER_RESULTS.md)
count a speed win when the kernel passes all three tests and its geometric
mean speedup exceeds 1.05× compiled PyTorch. The original model had 0/48
such wins on edited formulas, warm SFT had 19/48 and the merged model had
22/48. Requiring both formulas to meet that threshold on the same draw
gave 0/48, 16/48 and 20/48 respectively. Failures count in every denominator.

**Limits.** The evaluation prompts have no exact matches in the released
training inputs. After masking numeric literals, the reference structure
matches training for all 16 controls and all 16 related tasks, for none of
the 16 edited formulas and for none of the eight composites. Log-sum-exp
appeared in the curriculum. The paired results measure local edits in four
familiar families. The merged model's 37/48 on the related panel measures
parameter shifts. Audited adapters showed little transfer on the composites.

The prompts, references and tests are public. Use this release to reproduce
the comparison. For a new holdout, freeze checkpoints before choosing a new
seed and keep those examples out of training and model selection.

## Provenance and verification

The [curriculum](https://github.com/MagellaX/halo/blob/1a10ac9371fac235aeba020dbcdb510c22ba5f79/competition/triton_curriculum/panel.py)
and [frontier](https://github.com/MagellaX/halo/blob/1a10ac9371fac235aeba020dbcdb510c22ba5f79/competition/triton_frontier/panel.py)
generators construct synthetic prompts, references and GPU-checked teachers.
The [release builder](https://github.com/MagellaX/halo/blob/1a10ac9371fac235aeba020dbcdb510c22ba5f79/competition/triton_frontier/prepare_release_data.py)
reconstructs the original five files. Their row counts, SHA-256 hashes
and base revision remain in [manifest.json](./manifest.json).

The [contrast generator](https://github.com/MagellaX/halo/blob/1a10ac9371fac235aeba020dbcdb510c22ba5f79/competition/triton_frontier/contrast_panel.py)
used seed `638973155`. [contrast-manifest.json](./contrast-manifest.json)
records two separate SHA-256 hashes.

* [Published JSONL](https://github.com/MagellaX/halo/blob/1a10ac9371fac235aeba020dbcdb510c22ba5f79/competition/triton_frontier/results/contrast-eval-638973155.jsonl) with prompts and reference files
  `340905fa98c93a49a525f4b8081b5a059b241030d149b31a58321d602ec41879`
* [Panel metadata](https://github.com/MagellaX/halo/blob/1a10ac9371fac235aeba020dbcdb510c22ba5f79/competition/triton_frontier/results/contrast-638973155-panel.json) with case hashes, tests and seed
  `6a3999f6795c77d2699c85b1c2729f9416c12d246cebcbb7a4b457a763178469`

To reconstruct the RL panel, run this in the [competition checkout](https://github.com/MagellaX/halo/tree/submission/ft-hf)
with a local dataset copy. It verifies the RL row hash and regenerated prompts.

```bash
python -m competition.triton_frontier.prepare_rl_panel \
  --frozen-release /path/to/release-data-compiled2 --output /tmp/halo-rl-panel
```

## Credits and license

[@MagellaX](https://github.com/MagellaX) led this White Circle Halo Competition
entry in the `ft-hf` track. The [writeup](https://huggingface.co/spaces/alpha69420/halo-kernel-audit-writeup)
reports the comparisons and limitations. The model card documents a strict
math regression. Later pipelined RL runs used separate training panels.

The synthetic materials are separable from Halo under section 6.2 of the
[competition terms](https://whitecircle.com/halo/competition/terms.md).
Third-party materials retain their respective licenses. The training base
was [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554).
