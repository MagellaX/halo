# Independent kernel transfer check

This research branch adapts public [KernelBench-Verified](https://github.com/facebookresearch/kernel_bench_verified)
tasks to the same `custom_kernel(data)` interface used during Halo training.
It is an **adapted external evaluation**, not an official KernelBench-Verified
leaderboard score. The upstream source is MIT-licensed and pinned to commit
`3fdf6fec7372a4d0cb682635f00e7bdcbc55d50e`; it is kept outside this repo.

Before any model outputs, `external_kernelbench_manifest.json` fixed an
unfiltered syntax-based subset: all 41 Level 1 tasks whose `Model` constructor
calls no `nn`, `torch`, or `F` function and whose `get_init_inputs()` is empty.
These tasks include matrix multiplication, activations, reductions, losses,
and attention. We include failures and timeouts rather than selecting tasks
after seeing model outputs. For problem 100, the generation prompt omits the
test-input function and concrete dimensions as the upstream benchmark requires.

Each task presents its PyTorch model to the merged audited model using the
same system prompt and decoding settings used in our kernel training. The wrapper
requires a Triton implementation of `custom_kernel(data)`. The verifier checks
two seeds at each of four input scales (1, 3, 0.01, -1), requires a real
Triton launch, and times successful kernels against `torch.compile` with TF32
enabled. The primary outcome is the fraction correct and >1.05x faster; report
correctness, compilation failures, timeouts, and results by task family too.

## Pinned first run, 11 December 2026

The H200 generation and verification jobs completed all 41 preregistered
tasks. See `results/external-kbv1-audit/{generations,verdicts}.jsonl` and
`summary.json`; the task manifest SHA-256 is
`0d9c4a830640bd7ba1672c84b4d49275ceaf10e4744f5c3b35f6f9dfddd6720a`.
The verification job ran from research commit `9e1c4c4c`.

* 18/41 tasks reached the candidate verifier. The model passed 0/18 tasks
  (0/144 individual test cases), hence 0/18 were correct and >1.05x faster.
* Of those 18, six candidates launched Triton on all eight tests but returned
  incorrect results. Twelve never launched a valid Triton kernel in the
  verifier; this includes a rejected PyTorch computation in one candidate.
* The other 23/41 could not be scored because the `torch.compile` reference
  preflight failed with CUDA out-of-memory. These are benchmark/harness failures,
  not candidate failures. The original task shapes were retained, including
  extremely large matrices; this adapted evaluation is therefore incomplete.
* The result is a **negative transfer finding for this whole audited model**
  under this single-attempt prompt and harness. No base-model generation was
  run: with zero audited successes, it cannot establish a positive transfer
  advantage, and a base run would not rescue that conclusion.

This run does not measure the selective-audit effect on new tasks. In particular,
the previously measured verifier saving and matched narrow-task quality are
separate findings. A broader claim needs a resource-bounded external protocol
fixed before generation, plus policies trained from the same warm start with
full and selective rewards and tested on disjoint task families at matched
training steps and total cost.

This checks transfer of the **whole trained model**. It cannot by itself
attribute any gain to selective auditing. If the trained model shows a real
external gain, the next comparison is warm, full-verifier, and audited
checkpoints at matched training steps and matched total verifier budgets.
The cost curve must count CPU proxy work, GPU checks, generation, and training.
