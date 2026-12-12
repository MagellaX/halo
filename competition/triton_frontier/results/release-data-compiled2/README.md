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
---

# Synthetic Triton kernel training and evaluation data

These are the training inputs and two diagnostic panels for the
[merged seed-731 model](https://huggingface.co/alpha69420/halo-kernel-audit-qwen3-4b),
prepared for the White Circle Halo Competition, `ft-hf` track.
Team lead: [@MagellaX](https://github.com/MagellaX).
The [writeup](https://huggingface.co/spaces/alpha69420/halo-kernel-audit-writeup)
reports the model comparisons and limitations.

| File | Rows | Purpose |
|---|---:|---|
| `curriculum_sft.jsonl` | 186 | First supervised stage, 62 programs at three shapes |
| `frontier_sft.jsonl` | 120 | Second supervised stage, 40 programs at three shapes |
| `selected_rl_prompts.jsonl` | 31 | Frozen GRPO selection, of which 30 prompts appeared twice in the seed-731 trace |
| `fresh_eval.jsonl` | 16 | Parameter shifts in four familiar families |
| `novel_eval.jsonl` | 8 | Two new composite families |

## Provenance and reconstruction

The [curriculum](https://github.com/MagellaX/halo/blob/submission/ft-hf/competition/triton_curriculum/panel.py)
and [frontier](https://github.com/MagellaX/halo/blob/submission/ft-hf/competition/triton_frontier/panel.py)
generators construct synthetic prompts, references and teacher kernels
programmatically. Teacher kernels were GPU-checked before training.
The [release builder](https://github.com/MagellaX/halo/blob/submission/ft-hf/competition/triton_frontier/prepare_release_data.py)
reconstructs the five files. `manifest.json` records the base model revision,
row counts and SHA-256 hashes. The supervised rows contain the full chat
messages. The RL rows include prompts and selection statistics.

The synthetic materials are separable from Halo under section 6.2 of the
[competition terms](https://whitecircle.com/halo/competition/terms.md).
Third-party materials retain their respective licenses. The training base
was [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554).

Run this from the [competition checkout](https://github.com/MagellaX/halo/tree/submission/ft-hf)
with the dataset downloaded locally. It verifies the RL row hash and
regenerated prompts before writing the training panel.

```bash
python -m competition.triton_frontier.prepare_rl_panel \
  --frozen-release /path/to/release-data-compiled2 --output /tmp/halo-rl-panel
```

## Evaluation boundaries

The edited-formula evaluation is generated separately by
[contrast_panel.py](https://github.com/MagellaX/halo/blob/submission/ft-hf/competition/triton_frontier/contrast_panel.py)
with seed `638973155` and panel SHA-256
`6a3999f6795c77d2699c85b1c2729f9416c12d246cebcbb7a4b457a763178469`.
After masking numeric literals, zero of 16 edited references and all 16
paired controls share training structure. On the edited formulas, the
merged model scored 22/48 correct and over 1.05× as fast as compiled
PyTorch. The original model scored 0/48 and warm SFT scored 19/48.

Neither diagnostic file has exact prompt matches in training. All 16
`fresh_eval.jsonl` references match training structure after masking
constants, so the merged result of 37/48 measures parameter shifts.
None of the eight composite references match under that check, although
log-sum-exp appeared in the curriculum. Audited adapters showed little
transfer on these composites. See the model card for the strict math
regression. Later pipelined RL runs used separate training panels.
