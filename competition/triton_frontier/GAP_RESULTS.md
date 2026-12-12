# When does a cheap Triton verifier need a GPU audit?

**On a fresh 96-prompt test, a separately executed selective verifier matched all 768 full H200 correctness decisions for $0.561 versus $1.156 in Modal charges.** This is a 51.5% reduction for verification on these fixed outputs. The clearest improvement came from designing a better CPU probe. Selective GPU checks caught the remaining errors on two prompts. The experiments do not establish better RL training.

## Fresh confirmation

I froze [eight formulas and twelve widths](gap_transfer.py) and [the audit rule](GAP_TRANSFER.md) before drawing new samples. The checkpoint produced 768 answers, including one truncated answer, representing 534 different prompt–source pairs. Each prompt has eight samples. The tasks share operation classes with the development panel. This tests transfer inside row-wise kernels, with new expressions, widths, seeds and inputs.

Each policy sees its own CPU probe and candidate text. Count passing programs that match either repair pattern or contain a reduction without an explicit selection. Audit up to 24 prompts with the largest such counts, hashing ties. Commit [the plans](results/gap-transfer/selection.json) before reading GPU results. The GPU checks all three test shapes for every distinct program in a selected prompt. I collected every GPU label separately so missed errors on unaudited prompts are visible.

| Fresh policy | Prompts sent to GPU | False accepts | False rejects | Prompts with errors | Correct pick among four |
|---|---:|---:|---:|---:|---:|
| First four rows | 0 | 185 | 0 | 34 | 51.35% |
| First four plus selective checks | 24 | 108 | 0 | 20 | 55.95% |
| High-risk rows | 0 | 13 | 0 | 2 | 59.11% |
| High-risk rows plus automatic rejection of flagged code | 0 | 0 | 203 | 46 | 43.36% |
| High-risk rows plus selective checks | 24 | **0** | **0** | **0** | **59.90%** |
| Full verification | 96 | 0 | 0 | 0 | 59.90% |

The GPU accepted 309 of 768 outputs. The original CPU passed 494, including 185 incorrect ones. The new probe passed 322, including 13 incorrect ones. Selecting high-risk rows removed 172 of the original 185 errors in aggregate. Forced selection assumes uniform ties across the highest scoring answers. Only 115 of the 192 groups had any correct answer to pick, so perfect verification caps expected correctness at 59.90% here. Choosing answers and classifying every draw are different objectives.

**Where the new probe failed.** The 13 remaining errors span just 11 distinct prompt–source pairs. Seven came from [prompt 58](results/gap-transfer/gpu/058.json) and six from [prompt 59](results/gap-transfer/gpu/059.json). Both are softmax on x plus a scaled residual times a gate, with prompt widths 3,073 and 4,095. The probe evaluated widths 3,073 and 5,271. Its row-selection functions are imperfect approximations to that three-input expression. The bad kernels included padded logits in the denominator. Each of the 13 passed two of three full tests. The other 22 audited prompts had no errors to fix. Flagging code is useful for triage, but rejecting everything flagged silently drops good kernels, including 84 RMS answers.

**How strong is the comparison?** Uniform sampling of exactly 24 prompts would leave 138.75 and 9.75 errors on average for the original and stronger probes respectively. At the same expected extra GPU seconds the corresponding figures are 138.46 and 9.61. The exact chance of an equally good or better uniform draw on the fixed panel is 0.81% for the original rule and 6.05% for the stronger one. The latter is simply (24/96) × (23/95). Thirteen errors do not provide thirteen independent tests. The selective policy won on this panel, with limited evidence for a broader advantage over random auditing on top of the stronger probe.

## Separate live execution and cost

The [live runner](modal_transfer_live.py) received the frozen generations and ran the high-risk CPU probe itself. It recomputed the selection, saved it, then submitted exactly 24 GPU requests. No old labels or saved plan were provided to the decision logic. The [independent check](results/gap-transfer/live/report.json) verified the same plan, zero CPU or GPU verdict changes, and complete agreement with [all 96 GPU checks](results/gap-transfer/report.json).

| Successful execution | CPU prompts | H200 prompts | Sum of verifier seconds | Modal cost |
|---|---:|---:|---:|---:|
| Full | 0 | 96 | 639.81 | $1.15571 |
| Selective | 96 | 24 | 598.14 | $0.56072 |

Modal usage was measured by app, on the same workspace. The 75% reduction in GPU prompt calls translates to **51.5% lower billed cost** and **6.5% fewer summed verifier seconds**. The selective client took 155.39 seconds with parallel execution. These measurements do not establish a latency improvement. They exclude generation, model training and R&D. The direct comparisons below replay actual group costs. The live run above executed the selective path alone.

The first attempt to grade the fresh panel produced invalid sessions at a reduced sandbox memory limit. I excluded the attempt entirely, restored the 32 GB limit of the development runs and reran all 96 prompts. Its $0.446 charge is included in the $21.81 campaign total. All successful GPU scores had three tests per candidate.

## What broke on the first panel

The warm Qwen3-4B checkpoint sampled eight kernels on each of 144 prompts. I kept every draw, including duplicates. The table counts generated outputs only. A pass requires all three H200 correctness tests. A CPU pass means the Triton interpreter accepted four rows at one irregular width.

| Probe | True passes | False passes | True rejects | False rejects |
|---|---:|---:|---:|---:|
| First four rows | 488 | 138 | 526 | 0 |
| Four high-risk rows, developed on this panel | 488 | 0 | 664 | 0 |

The first verifier accepted 626 answers. Of those, **22.0% were wrong**. The 138 mistakes represented 108 distinct prompt–source pairs. All were on centered normalization (103) or softmax (35). Replaying the same four rows on CUDA confirmed that **137 passed there too**. The remaining kernel failed CUDA compilation. The inputs matched the first four rows of the larger tensors on all 144 tasks.

The failure mechanism is visible in the code. Loading zeros into invalid lanes protects a sum until another operation changes those lanes. Subtracting the mean turns padded zeros into minus the mean, contaminating the variance. In softmax, a zero logit contributes positive mass to the denominator. The magnitude depends on width and input values. An ordinary four-row sample frequently hid it within tolerance.

I tested two source edits on H200. Each replay included the original source alongside the edit. The edit rule ran on every matching program, including correct programs. No original verdict changed on replay.

| Separate intervention | Tasks | Draws edited | Passes before → after | Newly passing distinct prompt–source pairs | Original false accepts fixed | Regressions |
|---|---:|---:|---:|---:|---:|---:|
| Restore zeros after subtracting the mean | 36 | 261 | 28 → 191 | 130 | 103 | 0 |
| Mask invalid logits before max and exp | 36 | 256 | 0 → 224 | 189 | 31 | 0 |

Together the edits rescued **387 draws** including **134 of 138** false accepts. These are post-generation interventions. They were checked for correctness only. No repaired output enters a generation, ranking or learning score.

The [replacement probe](GAP_STRESS.md) keeps four rows. It chooses one of the actual test shapes by padding risk, then chooses extreme means, a peak logit and a large input using the task parameters. Generating the input pool and selecting the rows are included in CPU time. This assumes row-local calculations and access to the task generator. The result on this panel is exploratory.

## Did an audit improve the decision?

The model produced two consecutive groups of four per task. The 48 held-out prompts use four formulas excluded from fitting. Nine of 96 groups contain identical code, so the direct decision comparison has 87 eligible choices. **45 of 96 groups had no correct answer.** An auditor cannot fix generation in those groups.

The [direct rule](GAP_CONFIRMATION.md) spends at most a quarter of eligible groups checking those with the most distinct CPU passes, requiring two or more. It uses the first GPU scores to select inside each audited group. Ties get equal probability. All choices are graded on the mean of two additional, independently ordered H200 measurements. Correctness did not flip on any eligible draw. Reward is zero on failure, otherwise 0.25 plus 0.75 times log2 of speedup over compiled PyTorch, with the log term clipped to [0, 1]. Fast requires correctness and speedup strictly above 1.05×.

| Decision on 87 nonidentical groups | GPU groups | Verifier seconds | Fresh reward | Correct and fast |
|---|---:|---:|---:|---:|
| Original CPU | 0 | 371.1 | 0.237137 | 36.49% |
| Uniform auditing | 21 expected | 594.0 | 0.238403 | 36.56% |
| Random GPU only, matched seconds | 55.33 expected | 587.2 | 0.207014 | 31.03% |
| Targeted after original CPU | 21 | 587.2 | 0.242381 | 36.78% |
| High-risk CPU | 0 | 363.8 | 0.242062 | 37.07% |
| Targeted after high-risk CPU | 15 | 517.4 | 0.242381 | 36.78% |
| Full GPU | 87 | 923.3 | 0.242381 | 36.78% |

The original targeted policy matched full verification on both readouts (0.245512 and 0.239251) using 36.4% fewer additive verifier seconds. It spent more than CPU alone. One group, `prob_blend-09/draw1`, contributed 93.9% of the net improvement. Six other groups had small nonzero contributions, two negative. Excluding the largest contributor drops the mean gain to about 0.00033. With the improved probe, the gain is just 0.000319 and the fast fraction decreases slightly. Exact agreement here is understandable. With zero false rejects, if only one distinct program passes CPU, full verification cannot prefer a different valid program. All the consequential CPU ties happened to fit under the budget. This is a property of this sample.

Keeping all 96 groups, mean reward was 0.248354 for the original CPU, 0.252817 for high-risk CPU and 0.253107 for both targeted policies and full GPU. See the per-group contributions in `groups.opportunity.trace` and `stress.opportunity.trace` in the [fit report](results/gap-v1/report.json). Those traces retain the global audit decisions. The separate `held_out_by_family` tables recompute a budget within each family.

## Does a policy learn from the correction?

I used the [locked launch comparison](GAP_PROTOCOL.md) and an [exploratory linear selector](GAP_FOLLOWUP.md). The latter ranks four candidates using static code features and CPU status. It fits on 192 training groups, then commits to choices for all 96 evaluation groups without accessing their GPU results. Evaluation uses the two fresh readouts. The 256 training masks share tasks and timings. They measure sensitivity to which groups receive supervision.

| Fitted selector | Original CPU feature | High-risk CPU feature |
|---|---:|---:|
| CPU supervision only | 0.253109 | 0.252428 |
| 25% random audit with corrected advantages | 0.250255 | 0.252678 |
| Same audit masks and CPU features, inverse weighting without the proxy residual | 0.246738 | 0.252036 |
| Full GPU supervision | 0.252428 | 0.252428 |

The audit beat the corresponding CPU-trained selector on 0/256 masks with the original probe and 94/256 with the stronger probe. With the original probe the audited fit costs 1,740.6 expected verifier seconds including one test deployment, compared with 1,229.8 for the CPU fit. The static GPU-only control at matched seconds scored 0.1692, but it also lacks the CPU feature at inference. Its weakness cannot be attributed to the estimator alone.

On the separate controlled launch task all 96 training CPU labels were flat within group. Across the two held-out readouts, a four-warp default averaged 0.6002, the corrected policy 0.6153, full fitting 0.6169, and GPU-only fitting at the same expected seconds 0.6193. With flat proxy advantages there is no control-variate information. The GPU-only control can afford 62.2% coverage in place of 25%. On separate precision controls the replacement probe reduced false accepts from 174 to 60 and introduced one false reject. These controls never enter the model counts.

For fixed normalized advantages with proxy squared error D, inverse-probability correction has conditional expected squared error (1/p − 1)D. On 257 nonidentical generated groups across both splits, D was 0.12764. At 25% the expected error was 0.38292, versus 0.14971 from GPU-only sampling matched in additive verifier seconds. Removing bias in expectation need not reduce the error of an individual training label.

The original Qwen screening criterion was met by 11/192 training groups, 10 on repeat across four formulas. Eight confirmed cases were centered normalization. The stronger CPU baseline eliminates the main source of disagreement and the small learned selector shows no reliable advantage. I would keep the checkpoint fixed until a new panel shows repeatable headroom over that stronger baseline. None of these experiments updated Qwen.

## What I would test next

Freeze the stronger CPU rule and put a second, independent workload collection behind it. Include reductions with different padding, accumulation, and indexing behavior. Compare selection by disagreement risk, uniform and GPU-only at the same bill. Track false rejects as closely as false accepts. The current top-count rule assigns some prompts zero probability of inspection. It is a verifier routing rule. An unbiased RL correction would also require positive audit probability throughout the training distribution, a recorded propensity for each group and fresh on-policy tests against CPU-only and full training.

## Reproduction and scope

* The Qwen checkpoint is identified in [the sampler](modal_gap_draw.py) and the saved shards. Sampling used temperature 0.8, top-p 0.95, eight sequences per prompt, and an 896-token cap. All model and kernel work ran on Modal using the Halo Hopper image. The original and fresh panels total 1,920 model draws. The 1,152 controlled implementations are separate.
* [Development archive](results/gap-v1/) includes all sampled code, CPU and GPU verdicts, timing repeats, exact-input diagnostic replays, intervention tests and evaluation masks. Repeated sources within a group are executed once and expanded back to draw order. In the confirmation panel deduplication is over the whole prompt.
* [Blind transfer archive](results/gap-transfer/) includes frozen source draws, both CPU probes, committed selections, all H200 verdicts and the independent live replay. The [full comparison](results/gap-transfer/report.json) includes exact finite-panel tails calculated by counting prompt subsets, without treating repeats as extra trials.
* From the repository root, the commands below verify the recorded archives. The last command uses Modal CPU to refit and compare all non-provenance outputs. It reproduced them exactly on the second run with 20 passing tests. The reports retain the original provenance.

```sh
python -m competition.triton_frontier.gap_repair_report
python -m competition.triton_frontier.gap_transfer_report
python -m competition.triton_frontier.gap_live_report
modal run competition/triton_frontier/modal_gap_analyze.py
```

To collect a new blind panel in a separate clean output directory, use [the sampler](modal_gap_transfer.py), then [the CPU scorer](modal_transfer_score.py), freeze the selection file, then invoke the same scorer with `--cuda`. The [live runner](modal_transfer_live.py) is a separate pass and refuses to overwrite existing live evidence. Use a new output path for fresh work. Nothing in these tests changes the Qwen checkpoint or the submission manifest.
