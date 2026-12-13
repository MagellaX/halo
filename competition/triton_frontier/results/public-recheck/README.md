# Rechecking the public checkpoints

On a fresh evaluation of the two public checkpoints, the original scored **0/48** and the merged checkpoint **24/48** on the edited programs. The first evaluation scored 0/48 and 22/48. Both runs are reported separately.

Each of 16 pairs has a control program and an edit that changes the order of operations.
Each program has three draws. A draw passes the speed gate if all three numerical tests
pass and the geometric mean speedup exceeds 1.05× over compiled PyTorch. The paired
correctness column requires both programs to pass numerically at the same draw seed.

| Checkpoint | Evaluation | Edited correct | Edited correct and fast | Both correct | Controls correct and fast |
| --- | --- | ---: | ---: | ---: | ---: |
| Merged | First | 22/48 | 22/48 | 20/48 | 38/48 |
| Merged | Repeat | 24/48 | 24/48 | 22/48 | 39/48 |
| Original | First | 0/48 | 0/48 | 0/48 | 0/48 |
| Original | Repeat | 0/48 | 0/48 | 0/48 | 0/48 |

I compared outputs by case and sampling seed. Across controls and edits, the original
had 23/96 identical source hashes and 96/96 identical pass-and-speed decisions. The merged checkpoint had
82/96 identical source hashes and 93/96 identical pass-and-speed decisions. On edits alone, the merged checkpoint gained
2 passing draws and lost 0 on the repeat.

Both additional wins came from masked softmax fusion (pair 08, seed 733
and pair 09, seed 731). The other three families held their original edited
scores. One control also flipped (pair 13, seed 732). In all three cases,
the generated code changed and went from passing zero numerical tests to
passing all three. Every merged draw with identical source kept the same
pass-and-speed decision. These are repeat measurements of the same checkpoint.
The two extra wins show why a single seeded run is an imprecise estimate.

[All 192 draws](draws.csv) include the source hash, numerical tests passed, speed on correct
solutions and the prior outcome. Empty speed values indicate failed correctness checks.
[Summary](summary.json) includes the per-family and per-seed counts, timings and data hashes.
The original evaluation records are [here for Qwen](../contrast-638973155-original-r1/summary.json)
and [here for the merged model](../contrast-638973155-merged-r1/summary.json).

## Run conditions

The run used the public Halo 1.3.0 Hopper image and a clean
[GitHub export](https://github.com/MagellaX/halo/tree/1a10ac9371fac235aeba020dbcdb510c22ba5f79).
The scoring code is unchanged in the submitted checkout. One Modal application ran
the two commands in separate workers with one H200 each. They used the same GPU type,
seeds and data. This procedure does not control for differences between physical cards.
The original took 2071.2 seconds and the merged checkpoint 1978.8 seconds
after download. These durations measure evaluation only.

Both checkpoints downloaded anonymously. I compared all eight weight shards against
their Hub SHA-256 values before scoring. The [original](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)
and [merged](https://huggingface.co/alpha69420/halo-kernel-audit-qwen3-4b/tree/3f888e85be8de0c1b3811de1c3002bd23b14f25c) revisions are pinned here for later comparisons.
Run the [two evaluation commands](../../../SUBMISSION.md#how-to-reproduce) on a clean H200 worker.
For the exact merged revision, append `--revision 3f888e85be8de0c1b3811de1c3002bd23b14f25c` to the second command.
Each command uses one turn, temperature 0.8, top-p 0.95, seeds 731–733 and a fixed
offset of 1,000 times the zero-based pair index. The evaluator regenerates panel
638973155 and checks that swapping the teacher solutions between the two programs
in each pair fails the numerical tests.
I checked all 96 rows per checkpoint against the panel, including the prompt and source
hashes, draw seeds, verifier settings and per-pair totals.

This tests whether the released checkpoints reproduce the result on the same panel.
Repeated draws from the same formula are correlated. The families overlap training.
This check cannot establish transfer to new families or equal quality under full
and selective verification. The supervised model and the training-cost study were
outside this rerun.

## Release checks without GPUs

A separate CPU worker in the stock image started without any of the six
released JSONL files. Anonymous download and offline regeneration agreed byte
for byte on 186 curriculum rows, 120 frontier rows, 31 RL prompts and evaluation
sets of 16, 8 and 32 cases. An offline second fetch reused the verified cache.

The commands below run from the repository root. Use separate, empty scratch directories
outside the checkout. The training planner prints the commands it would run. The
[training guide](../../release/WARM.md) explains the two-GPU setup. I checked input
construction and launch plans without retraining the model or running a new merge.

~~~bash
scratch=$(mktemp -d)
python -m competition.triton_frontier.release.fetch_inputs --output "$scratch/download"
python -m competition.triton_frontier.prepare_release_data --output "$scratch/generated"
HF_HUB_OFFLINE=1 python -m competition.triton_frontier.release.fetch_inputs --output "$scratch/download"
python -m competition.triton_frontier.release.rebuild_warm --check-only
mkdir -p "$scratch/plan"
python -m competition.triton_frontier.release.stock_train --scratch "$scratch/plan" --dry-run
python -m competition.triton_frontier.release.stock_train --scratch "$scratch/plan" --stage eval --dry-run
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 python -B -m pytest -q --tb=short -p no:cacheprovider \
  competition/triton_frontier/test*.py competition/triton_frontier/release/test_stock_train.py \
  tests/cpu/grpo/test_competition_frozen_rl_rows.py
~~~

The targeted suite passed 91 tests and 27 subtests with 18 warnings on the CPU worker.
