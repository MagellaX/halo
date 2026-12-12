# Broad kernel curriculum gate, December 11

## Question

Can a verified, more varied kernel curriculum create enough held-out
correctness to test whether selective verification preserves **model quality**
on work beyond our four related fusion templates? This is a warm-start gate.
It is not itself an audited-versus-full RL comparison.

## Data and fixed selection

The external source is the MIT-licensed
[DRTriton data](https://huggingface.co/datasets/siqi00/DRTriton-Data), with
[generator and training code](https://github.com/Optimization-AI/DRTriton)
inspected at `0fa74a3a7a64b407db4e25789070fec165dafdf7`. The input parquet
SHA-256 and every selected case/source digest are recorded in the
[training manifest](results/drtriton-broad-gate/train_manifest.json). We have
not copied the external model or its weights.

The 2,932 published SFT pairs were screened before GPU training:

* 576 exceeded the static input-element cap; 10 did not fit the expected
  teacher-code format; 2,007 failed **our** source validator, primarily because
  its Python wrapper allows only allocation, metadata inspection, and Triton
  launches. This is an interface constraint, not evidence that those upstream
  kernels are incorrect. It may limit broad transfer.
* The remaining 339 were source-rule compatible. A hash-ordered, operator-
  balanced selection froze 134 cases: 38 one-operator, 64 two-operator, and 32
  higher-composition rows. The cloud meta-tensor pass bounded all intermediate
  tensors for 129/134.
* A separate H200 verifier checked each teacher against four changed-value
  inputs and a `torch.compile` baseline. It scored 133 references, with one
  compiled-reference failure. **126/134 teachers were correct, but only 22/126
  correct teachers exceeded 1.05× compiled PyTorch; median correct-teacher
  speedup was 0.692×.** The broad external rows teach correctness and operator
  syntax; they are weak speed teachers. The
  [teacher verdicts](results/drtriton-broad-gate/teacher_verdicts.jsonl) preserve
  individual outcomes and timing.

The SFT job used the intersection of the GPU-correct and meta-bounded sets:
**125 broad rows**, plus **40 previously verified fast frontier rows** to
rehearse the speed-producing behavior. No row exceeded the 4,096-token cap.
Halo trained a Qwen3-4B LoRA adapter for 165 steps on Modal H200 in 110.4
training seconds; the final checkpoint and exact case IDs are in the
[SFT summary](results/drtriton-broad-gate/sft_summary.json). The cloud job is
[here](https://modal.com/apps/alphacr792/main/ap-y8zvNIvUF7FlAw3GbCZybP).

## Held-out quality gate

The [evaluation manifest](results/drtriton-broad-gate/eval_manifest.json) was
frozen before model generation. It draws from DRTriton's separate `test_v4_*`
files, with zero exact-source overlap against **all** 2,932 SFT rows and
operator signatures absent from the selected broad curriculum. The upstream
rows carry an `extra_info.split` value of `train`, so the file names alone do
not establish an independent benchmark split. The source and operator checks
are our explicit separation criteria.

Those public test files default to huge shapes: only 25 programs met the input
cap, and only eight met the cloud intermediate-size cap **and** compiled
reference preflight. We therefore paired them with 18 previously scorable
adapted [KernelBench-Verified](https://github.com/facebookresearch/kernel_bench_verified)
Level 1 references. The 26 tasks and their selection rule are fixed in
[`broad_transfer_selection.json`](broad_transfer_selection.json). This is an
adapted transfer panel, not an official KernelBench leaderboard score.

The pre-SFT model and new adapter were sampled on the same 26 tasks at
three seeds each, temperature 0.8 and top-p 0.95. Every output went through
the strict GPU verifier against compiled PyTorch. The warm checkpoint passed
**0/78** outputs. Broad SFT passed **6/78** (five of the 18 KBV tasks,
zero of the eight DRT test tasks), but **0/78** were both correct and faster
than 1.05× compiled PyTorch. The six correct outputs had speedups from
**0.000099× to 0.0329×**. The [paired analysis](results/drtriton-broad-gate/paired_analysis.json)
and [per-output verdicts](results/drtriton-broad-gate/broad/verdicts.jsonl)
give task identities and sampling seeds. The small correctness gain does not
yet support a useful broad kernel model or a broad audited-RL claim.
All six successful outputs used a grid with one program per output element
(for example `grid = (N * M,)`), so their poor throughput has a concrete
kernel-structure cause, not just measurement noise.

The next curriculum audited all 339 source-compatible candidates on H200.
**327/339 teachers passed** strict correctness (336 scored; three compiled
references failed), but only **48/327** correct teachers beat the compiled
baseline by more than 1.05×. Median correct-teacher speedup was **0.651×**.
The [full-pool audit](results/drtriton-broad-gate/all-pool/teacher_summary.json)
and [verdicts](results/drtriton-broad-gate/all-pool/teacher_verdicts.jsonl)
retain the changed-value GPU checks. A separate **within-family** transfer
panel was frozen before the next training run.
The 13 panel cases have operator signatures represented in training, while
every training row with the same fused-operator AST is excluded. This tests
program-level transfer within known operators, complementing the eight
unseen-operator DRT cases above. The selection and excluded IDs are fixed in
[`within_family_selection.json`](within_family_selection.json) before training.
Its warm-checkpoint baseline is **0/39** outputs at three seeds. The larger
SFT variant weights verified teachers faster than compiled PyTorch and
rehearses the 40 fast frontier rows; those weights are training choices,
not a measured improvement on their own. The frozen panels below test the
trained checkpoint.
Because the 13 within-family cases are single-operator programs, a separate
[`composition_selection.json`](composition_selection.json) freezes eight
difficulty-1 and four difficulty-2 multioperator tasks. Their exact
`fused_operator` AST clusters are also excluded from the larger SFT pool,
while each constituent operator remains represented in training. This panel
tests recombination more directly; it is still drawn from the same upstream
SFT collection, so we report it separately from the external DRT test files.
The warm checkpoint scored **0/36** on that panel, and all 36 references were
scorable. The verified, resource-bounded training intersection after both
holdouts has **284 distinct broad rows**, including **37 fast teachers**;
fast broad rows are repeated three times, and the 40 fast frontier rehearsal
rows twice, for **438 weighted examples** across two SFT epochs. These are
the exact training mix. Halo trained the Qwen3-4B LoRA adapter for 876 steps
in 401.8 training seconds on Modal H200; the exact checkpoint and case IDs
are in the [run summary](results/drtriton-broad-gate/all-pool/sft_summary.json)
and [training manifest](results/drtriton-broad-gate/all-pool/sft_training_manifest.json).
The [cloud job](https://modal.com/apps/alphacr792/main/ap-x9vk2w9skLFHVUAKnvPkJT)
is the execution trace.

On the frozen 13-task, three-seed **single-operator** within-family panel, the
warm checkpoint scored 0/39 strict correct and 0/39 correct-and-faster; the
larger SFT scored **9/39 correct and 5/39 correct-and-faster**. The five fast
draws came from just three tasks (`torch.mean`, `torch.softmax`, and
`torch.sum`), so draws are correlated and breadth is limited. Two held-out
`torch.mean` outputs reached 2.41× and 3.16× compiled PyTorch, above the
1.15× supplied teacher on that task. The [paired analysis](results/drtriton-broad-gate/within/paired_analysis.json)
and [strict verdicts](results/drtriton-broad-gate/within/all/verdicts.jsonl)
retain every draw. This is a meaningful within-operator quality gain, not
evidence that the same gain transfers to fused or external programs.

On the separately frozen 12-task, three-seed **multioperator composition**
panel, both the warm checkpoint and the larger SFT scored **0/36 correct**
and **0/36 correct-and-faster**. All outputs were scored by the strict GPU
verifier; 26/36 had no reported harness error but failed every strict test. The
[per-output verdicts](results/drtriton-broad-gate/within/composition/all/verdicts.jsonl)
preserve the failures. This is an actual transfer failure for this curriculum,
not an environment launch failure. It blocks a broad audited-RL run on these
same tasks. A useful held-out fused gain would first need a different warm
start or task curriculum, followed by a non-flat full-reward and verifier-cost
screen before matched full versus audited RL.

The larger SFT also finished the **external 26-task panel**: **4/78** outputs
passed strict correctness and **0/78** were correct and more than 1.05× faster
than compiled PyTorch. The four correct outputs came from four of the 18
adapted KernelBench V tasks; none of the eight DRT test tasks passed. Their
speedups were 0.000109× to 0.013972×. All 78 outputs received a strict GPU
verdict. The earlier 125-row SFT scored 6/78 correct and 0 fast on this same
panel, while the warm checkpoint scored 0/78; these are stochastic model draws
at matched sampling seeds, not a controlled estimate of a training-size
effect. The [larger SFT paired analysis](results/drtriton-broad-gate/broad/all/paired_analysis.json),
[summary](results/drtriton-broad-gate/broad/all/summary.json), and
[per-output verdicts](results/drtriton-broad-gate/broad/all/verdicts.jsonl)
retain the final external result. More verified rows improved the separate
within-operator panel but did not yield useful external or fused transfer.

## Broad proxy economics gate

The old CPU interpreter proxy assumed `rows` and `cols` tests and a tensor
output. The DRT adapter instead uses fixed-shape `seed`/`scale` inputs and can
return a list of tensors. The proxy now accepts those task shapes and changes
only the adapter's two CUDA transfers to CPU for interpretation; GPU strict
verification still uses the frozen original references.

On the 12 compositional warm-checkpoint tasks (36 generated outputs), the
[proxy replay](results/drtriton-broad-gate/proxy/composition-warm/summary.json)
completed 9/12 interpreter sessions. Three sessions failed or crashed, so a
safe audit policy would send those groups to the full GPU verifier. The proxy
matched 27/27 comparable strict correctness labels, but **every strict label
was negative**: this does not establish recall on useful kernels. Measured
proxy wall time was 59.0 s; full verifier time was 108.4 s. Using these
per-group times, forcing full checks on the three failed sessions and auditing
25% of the other groups would cost an estimated **105.9 s**, only **2.3%**
less than full verification. This is a replay estimate, not a live training
result, and CPU/GPU billing differs. We then repeated the proxy replay on the
trained model's outputs.

That trained-output replay is now complete on the 13 single-operator tasks.
After allowing list-valued outputs, the proxy agreed with **29/30** comparable
strict correctness labels, including all nine strict successes; it had one
proxy-pass/full-fail case. Three interpreter sessions timed out or crashed.
Measured proxy time was **111.8 s** versus **116.8 s** for full verification.
Forcing full verification on those three failed sessions, then auditing 25%
of the rest, would take an estimated **160.7 s (1.38× full)**. The
[v2 proxy replay](results/drtriton-broad-gate/proxy/within-all-v2/summary.json)
is a correctness signal with no useful verifier-time gap on this panel.
The current CPU proxy therefore fails the cost gate for broad audited RL.

## Evidence retained

The [result directory](results/drtriton-broad-gate) contains the source
manifests, per-case meta and GPU verifier records, SFT metadata, and the
reference-only preflight. The [cloud meta run](https://modal.com/apps/alphacr792/main/ap-rqmaOZIxoC6zK1iX7seZJC)
and [teacher verification run](https://modal.com/apps/alphacr792/main/ap-kBnhzhJj2snMByAMcnJzyI)
are the execution traces. No model-quality conclusion follows from the
teacher pass rate or SFT training loss alone.
