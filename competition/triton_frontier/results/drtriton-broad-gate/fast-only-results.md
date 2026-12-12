# Fast-only broad SFT: frozen-panel result

The [preregistered ablation](fast-only-prereg.md) is complete. It used 37
strict-correct, >1.05x-compiled broad teachers (22 multioperator), plus 40
fast frontier rehearsal cases, for 99 weighted rows and 396 Halo SFT steps.
The same warm checkpoint, frozen panel selections, three generation seeds,
sampling settings, H200 strict verifier, and compiled baseline were used for
the earlier all-teacher SFT and this run. All 153 new evaluation draws were
scored; none was dropped for an infrastructure error.

| Frozen panel | Warm correct / fast | All-teacher correct / fast | Fast-only correct / fast |
| --- | ---: | ---: | ---: |
| Within-family, 13 tasks x 3 | 0 / 0 of 39 | 9 / 5 of 39 | 4 / 2 of 39 |
| Novel composition, 12 tasks x 3 | 0 / 0 of 36 | 0 / 0 of 36 | 0 / 0 of 36 |
| External, 26 tasks x 3 | 0 / 0 of 78 | 4 / 0 of 78 | 3 / 1 of 78 |

“Fast” means strict correctness on every test plus geometric speedup >1.05x
against `torch.compile` on H200. The external panel comprises 18 adapted
KernelBench Verified tasks and 8 DRT tasks, each sampled three times. For the
fast-only model, all three correct external draws were KernelBench tasks;
none of the 24 DRT draws was correct. The two other correct KernelBench draws
were extremely slow (0.00113x and 0.000854x).

The one correct-and-faster external draw was KernelBench task 12, seed 731.
The model converted `diag(A) @ B` into row scaling. It passed all eight tests
at 9.48x in the panel. A separate H200 job replayed the exact frozen source
three times, with all tests passing at 9.58x, 9.57x, and 9.57x. This is a real
single-task result, not evidence of broad transfer. The complete replay
verdicts are in `broad/fast/reverify-hit-12-731.json`.

The route fails its prior gate: zero novel compositions and only one distinct
external task with a correct-and-faster draw, against requirements of at least
two tasks in each panel. Fast-only filtering also reduced within-family
correct-and-faster draws from five to two. The broad CPU interpreter proxy
still has no useful measured end-to-end cost gap. Do not launch a larger broad
audited RL run from this adapter.

This result does not isolate the effect of slow teachers: row count, weighted
mix, and update count changed together. It does show that merely removing
slow teachers did not rescue the frozen generalization gate. Of the 36
composition draws, 12 had source/validation errors and 24 passed that stage
but failed every correctness test. The model needs better structural coverage
and repair feedback before a broad RL campaign can produce informative
rewards. A future warm start should use task-diverse, strict-verified
trajectories and demonstrate new-task correctness before comparing audit cost.

The original three-seed audited-RL result on related fused tasks remains a
separate, narrower finding. This ablation neither negates its measured
verifier savings nor extends its quality claim to these external tasks.
