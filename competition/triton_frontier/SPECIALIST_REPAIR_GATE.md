# Broad RL starting-policy decision, December 11

## The question

Can a kernel-trained public checkpoint produce enough *strictly correct and
faster* new compositions under our `custom_kernel(data)` contract to make a
broad full-verifier versus audited-RL comparison informative?

The existing fast-only Qwen3-4B adapter produced 0/36 correct novel
composition draws and only one distinct correct-and-faster external task.
With almost every rollout group at zero reward, more GRPO steps on that
checkpoint are unlikely to teach broad kernel construction. This is a
starting-policy problem before it is an audit-allocation problem.

## What others have already done

* [DRTriton](https://github.com/Optimization-AI/DRTriton) uses 2,026 SFT
  pairs, curriculum RL on roughly 100,000 synthetic programs, and subproblem
  decomposition at inference. The paper reports 20k, 60k and 20k-program
  RL stages over roughly ten days on 8 H100 GPUs, advancing difficulty after
  held-out pass-at-one exceeds 50%. This scale cannot be reproduced inside
  our remaining competition window. Its published Level-2 result with search
  is 92% faster than eager PyTorch and 56% faster than `torch.compile`, under
  its own evaluator. Neither is directly comparable with our strict H200
  1.05x threshold. Its ablation shows that fragment search improves coverage,
  while RL-trained weights supply much of the speed; search alone would not
  establish our desired kernel speed gain.
* [Dr.Kernel](https://github.com/hkust-nlp/KernelGYM/blob/main/drkernel/README.md)
  releases an 8B checkpoint, 8.9k multi-turn cold-start trajectories, a 72k
  RL query pool, and scripts using TRLOO, multi-turn rejection sampling and
  profiling reward. Its native answer is a `ModelNew` class that may retain
  PyTorch operators. That differs from our required `custom_kernel(data)`
  file and strict wrapper. A failure here does not refute native Dr.Kernel.
* [Kevin-32B](https://cognition.com/blog/kevin-32b) trains on iterative
  compile/correctness/performance feedback and assigns credit to individual
  repair turns. Its best-of-16 metric is not our pass-at-one result.
* [Audit Where Hacks Pay](https://arxiv.org/abs/2610.35716) already tests
  budgeted strong-verifier auditing in actual GRPO training, including a
  group-level unbiased advantage correction. In its Countdown-Code setting,
  that correction lost held-out accuracy against a targeted audit rule at
  matched audit budget. An unbiased expected update alone therefore cannot
  establish quality preservation; the full versus audit trained comparison
  is essential. Its low-pass audit rule is specific to caught reward hacks;
  we cannot copy that priority into kernels, where an all-proxy-pass group
  may hide meaningful speed differences. Our targeted arm audits such groups
  more often for that reason.
* [LEAP](https://arxiv.org/abs/2608.01804) prunes expensive multi-turn
  expansion based on the verified first-turn group and uses turn-aware rewards.
  This can save *future turns* after an initial true check. It does not show
  that a near-full-cost proxy plus audits saves first-turn verification.
* The open [KernelBench-Tinker RL recipe](https://github.com/ScalingIntelligence/kernelbench-tinker)
  explicitly warns that all-equal group rewards give no gradient and suggests
  a stronger starting policy. It is a useful implementation reference for
  remote GPU rewards, not evidence that simply increasing our current RL steps
  would cross the novel-composition barrier.
* [GPU Forecasters](https://arxiv.org/html/2605.31464) is the closest concrete
  recipe for a non-execution kernel speed surrogate: it predicts relative
  speed bins from reference/candidate code and routes uncertain candidates
  to hardware. Its reported 14.69 s mean GPT-OSS-20B forecast on A100 versus
  20.16 s for its Triton measurement is a modest single-query gap, and its
  speed forecaster is trained on *valid* candidates. Our true reward also
  includes compilation and correctness; using this as our proxy would require
  a validity estimate, residual calibration, and an end-to-end cost check on
  our much shorter verifier. Its search-ranking gain is not evidence that
  full-reward RL quality survives selective auditing.
* [Kernel-Smith](https://arxiv.org/html/2603.28342) frames the model as a
  local improver of already executable kernels and trains on
  correctness-preserving high-gain edits from evolution traces. This is a
  plausible alternative to asking our 4B adapter to solve unseen compositions
  from scratch. Its reported system and model scale are not a ready-made Halo
  baseline, and its data access is restricted, so we would have to collect our
  own verified edit trajectories.

These works establish that kernel RL, task synthesis and feedback-driven
repair are not new. Our distinct question is whether selective *complete
group* verification reduces actual verifier cost while preserving measured
quality under the same model, tasks, hardware and reward. Related partial
verification methods also exist; the estimator itself is not a novelty claim.

## Frozen preflight

`modal_specialist_repair_gate.py` evaluates
`hkust-nlp/drkernel-8b@990fe42cd4970686b50d9e84f25043270618ed7f` on
the previously frozen 12-case DRT composition panel, three seeds per case,
and at most three serial repair turns. Every attempted program goes through
the same H200 strict verifier and `torch.compile` reference. The strict
verdict is returned as repair feedback. The full source, verdict, timing,
model revision and hashes are written for every turn to a private Modal
Volume. The job has a two-hour hard limit and can resume completed turns.
The scheduler covers all 36 first turns before any second or third turns,
so a budget-limited run spans the panel. The initial invocation completed
two turns of the first task before this ordering issue was caught; both
rows remain in the log and the resumed run reuses them.

This is a compatibility and reward-density gate, not an RL result. The
public checkpoint's training data might contain near-neighbor tasks; exact
source disjointness from our own training data is checked, but we have not
audited every row of Dr.Kernel's public corpus. KernelBench is excluded from
this gate because Dr.Kernel trained on it. The model was trained for a
different answer interface; a poor result could be an interface failure.
To measure that risk, a second prompt arm supplies a compact worked example
in the exact `custom_kernel(data)` format. Its example passes our source
validator. The model, tasks, seeds, sampling settings and strict verifier
are otherwise the same. The arms have separate private trace directories;
this is a prompting diagnostic, not a trained-model gain.

The first two invocations were stopped after their saved outputs showed a
common confound: every specialist generation saved before stopping hit the
2,048-token cap, and several files ended mid-expression. The earlier 4B
fast-only composition evaluation hit that cap on 0/36 outputs, so the cap
especially distorts the specialist check. The next diagnostic uses the same public checkpoint,
worked example, panel, seeds, and verifier but gives it 4,096 tokens and
prefills the assistant answer with the required imports. It evaluates one
turn across the full 36 task/seed pairs before considering repair. This
intervention is a prompt and length change, and its scores must be reported
separately from the truncated pilot.

The first three prefixed 4,096-token attempts also all reached their cap.
Inspecting their raw completions exposed a more specific generation error:
the model finished a code answer, emitted a chat turn boundary, and continued
into a fabricated user turn and another assistant answer. The pinned model's
`generation_config.json` specifies EOS 151643 (`<|endoftext|>`), while its
chat tokenizer also has 151645 (`<|im_end|>`) for the end of a message.
The original `model.generate` call stopped only on the former. It could
therefore grade a later fenced code block instead of the first answer and
turn a completed answer into a 4,096-token truncation. That arm was stopped;
its three failures are an inference-harness diagnostic, not a model score.
The replacement `example_prefill_chatstop` arm explicitly stops on either
token and records whether the assistant turn ended. It has its own run tag.

## Corrected specialist result

The corrected Modal H200 job
[`ap-FWoHwEZ6IDnY0F9QhTaiQl`](https://modal.com/apps/alphacr792/main/ap-FWoHwEZ6IDnY0F9QhTaiQl)
completed all 12 frozen compositions x seeds 731/732/733. Its
[36 raw completions and strict verdicts](results/drkernel8b-composition-chatstop/turns.jsonl),
[machine summary](results/drkernel8b-composition-chatstop/summary.json), and
[failure-stage analysis](results/drkernel8b-composition-chatstop/analysis.json)
are archived. Every completion ended at the assistant turn terminator and
none reached the 4,096-token limit. There were **0/36 all-test passes** and
**0/36 correct outputs faster than `torch.compile` by >1.05x**. Thirty sources were rejected
before execution; six got through source validation but failed the GPU tests.
Two of those six actually launched a Triton kernel, and no candidate recorded
any passing strict test. The predeclared advance requirement of three
distinct fast tasks and six fast episodes failed by a wide margin.

This is a clean negative **compatibility and first-turn reward-density** test
for `hkust-nlp/drkernel-8b` under our `custom_kernel(data)` format. It is not
a benchmark of the checkpoint under its native `ModelNew` prompts, which are
documented in its model card. It also does not establish that no multi-turn
repair path exists. A three-turn expansion here would spend more verification
on a route that has neither a first-turn true-reward signal nor a cheap broad
proxy; we are not launching it as a broad audited-RL campaign.

Before seeing the outputs, the advance criterion is at least three distinct
composition tasks with a strictly correct, >1.05x-compiled candidate and at
least six of the 36 episodes reaching that state. Even if this passes, we
would still need a fresh task-disjoint panel and a measured cheap proxy that
is actually cheaper than complete verification. The present broad CPU proxy
costs nearly as much as the complete verifier, so it cannot support a broad
cost-saving claim by itself.

If the gate fails, do not scale either this public checkpoint or the current
4B adapter into broad audited RL. Diagnose first-turn versus repair-turn
outcomes and interface failures, then choose whether to build a compatible
environment and a verified trajectory curriculum. Keep the completed
three-seed narrow cost-and-quality comparison as the only trained selective
audit result.

## First-principles scaling decision

Broad RL requires two independent gates. First, the starting policy must
produce some strict correct-and-faster rollouts on fresh compositions, with
enough within-group reward variation to make a group-relative update useful.
The current fast-only 4B adapter produced 0/36 strict correct novel-composition
draws. Adding more GRPO steps to this policy would primarily resample zero
reward; a denser compile/partial-test score could teach intermediate skills,
but it is not the true performance objective and must be validated separately.
The published kernel recipes solve this with thousands of verified trajectories,
curricula, and sometimes multi-turn repair or fragment search, rather than an
unconditioned long run on the hardest tasks.

Second, the proxy must cross the measured cost boundary. If its group cost is
`c_proxy` and the audit probability is `p`, the expected group cost is
`c_proxy + p*c_full`, before fallbacks. At `p=0.25`, any saving requires
`c_proxy/c_full < 0.75`; a 50% saving requires `< 0.25`. The measured broad
ratio is 0.957. On that 30-group sample, mean full cost was 3.89 s/group;
getting a 50% verifier-time reduction at `p=0.25` would require a proxy under
0.97 s/group, including its orchestration overhead. Even a much stronger
model cannot make the present broad audit scheme economical. A new cheap
estimator would need to avoid most of
the sandbox startup, compilation, and full-shape work, and we would have to
measure its residuals specifically on high-reward kernels. Higher proxy
agreement on abundant failures would not answer that question.

The viable *research* path is therefore staged: align the model's native
output format with the strict task contract; collect diverse, truly verified
successful and failed repair trajectories, including edits from executable
seed kernels; gate a curriculum by held-out strict correctness and speed;
then measure a genuinely cheap predictor and compare cost-matched full versus
audited RL on a fresh task-disjoint panel.
The alternative near-term competition path is to submit the already measured
three-seed related-task result with its transfer limits stated exactly. Neither
path should be advertised as broad audited RL until both gates pass.

## Cost and variance constraint for any broad follow-up

For a group, the current method pays `c_proxy + p*c_full` in expected
verifier work. It saves work only if `c_proxy/c_full < 1-p`. The measured
broad CPU proxy took 111.8 seconds against 116.8 seconds for complete
verification on the same 30 groups, a ratio of 0.957. At `p=0.25`, the
idealized ratio is already 1.207 before session-failure fallbacks; the
measured fallbacks raise the estimate to 1.38. A better starting model
cannot fix this cost inequality. A broad run must first demonstrate a much
cheaper predictor or a different verifier-cost boundary on fresh groups.

The group correction is unbiased *after* each arm's group reward is
normalized, but its conditional audit variance grows as `(1-p)/p` times
the squared full-minus-proxy advantage residual. A cheap predictor whose
errors track the rare successful kernels could erase quality even with a
positive cost gap. We need cost-matched full versus audited training and
held-out quality, not only a high proxy label-agreement percentage.
