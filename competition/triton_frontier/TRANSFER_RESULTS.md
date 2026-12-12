# What survived a change to the kernel formula?

**Decision on December 12, 2026.** Keep the measured reduction in verifier work as the central result. Hold off on scaling this audit recipe. On paired edits, the merged model gained four joint successes over warm SFT. Across all three training seeds the cheaper proxy-only baseline beat both the full and audited policies in aggregate. A larger run on this distribution would leave the question of when audits help unanswered.

## The new test

We evaluated existing Qwen3-4B-Instruct-2507 checkpoints on Modal H200s. No weights changed. Each of 16 new pairs used the same shapes, input values, coefficients and sampling seeds for two versions of a kernel. We changed which operations happen first. For example, the familiar task computes `SiLU(z) * up` and its sibling computes `SiLU(z * up)`. The [protocol](CONTRAST_TEST.md) was fixed before scoring.

Each of 12 checkpoint runs independently screened all 32 reference kernels. All 384 own-task checks passed 3/3 GPU tests. All 384 swaps ran successfully and produced zero numerical passes in three tests. No reference swap relied on a compiler failure. After masking constants, 16/16 control and 0/16 changed reference programs share training structure. No new prompt or reference was an exact match. This measures local adaptation within four familiar operator families.

We drew three samples per prompt, pairing the sampling seeds. A joint success means **both** programs passed all three GPU tests. A joint speed win additionally requires that each exceeded 1.05× compiled PyTorch, using the geometric mean speedup on its benchmark shapes. There are 16 task pairs and four operation families. The 48 draws share prompts and the three training repetitions share this same panel.

| Stage | Familiar correct | Changed correct | Both correct | Both correct and fast |
| --- | ---: | ---: | ---: | ---: |
| Original | 0/48 | 0/48 | 0/48 | 0/48 |
| Warm SFT | 32/48 | 19/48 | 16/48 | 16/48 |
| Merged audited model, seed 731 | 38/48 | 22/48 | 20/48 | 20/48 |

Of 96 original outputs, 91 failed the wrapper contract and five had syntax errors. This makes warm SFT the useful comparator for the effect of subsequent training and packaging. The merged model gained six joint passes and lost two. It solved both versions at least once for 13/16 pairs, up from 11/16. It did so on all three draws for only **one** of 16 pairs, up from zero. That reliability gap matters for deployment.

| Family | Warm joint | Merged joint | Merged familiar | Merged changed |
| --- | ---: | ---: | ---: | ---: |
| SwiGLU | 3/12 | 5/12 | 12/12 | 5/12 |
| RMSNorm | 6/12 | 5/12 | 12/12 | 5/12 |
| Masked softmax | 4/12 | 7/12 | 10/12 | 7/12 |
| LayerNorm | 3/12 | 3/12 | 4/12 | 5/12 |

Removing masked softmax cuts the net gain to one of 36 draws. The original parameter-shift panel scored 37/48 correct and fast for the merged model. Its single-program requirement differs from joint success. The useful comparison here is 38/48 familiar versus 22/48 changed on this one panel.

## Did selective audits retain the full verification gain?

The fair policy comparison uses **unmerged** step-60 adapters, all starting from the same warm checkpoint. The table reports joint successes. All joint successes also met the speed threshold.

| Training reward | 731 | 732 | 733 | Joint total | Familiar | Changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full verifier | 22 | 20 | 19 | 61/144 | 112/144 | 71/144 |
| CPU proxy plus audits | 21 | 20 | 17 | 58/144 | 107/144 | 67/144 |
| CPU proxy only | 22 | 24 | 21 | 67/144 | 113/144 | 72/144 |

Each seed column has 48 paired draws. Auditing gained seven and lost ten relative to full verification. Relative to proxy-only it gained five and lost 14. The audit deficit against proxy-only was one, four and four across the three seeds. Removing any one operation family left auditing behind both alternatives. With only four families and three training seeds, the observed ordering is descriptive. It does not establish a universal ranking or a noninferiority margin.

The same warm baseline scored 16/48. Full training averaged 20.33/48, auditing 19.33/48 and proxy-only 22.33/48. The audited adapters retained **10 of the full method’s 13 net gains** when subtracting the same warm baseline from each seed. That ratio is unstable because a handful of outcomes change it sharply. The ratio compares aggregate gains. The gains need not occur on the same examples. The three-draw deficit is small in absolute terms but meaningful against this modest improvement.

The earlier [training comparison](SELECTIVE_AUDIT_RESULT.md) recorded 551 versus 131 strict calls and 5,796.7 versus 1,698.7 summed verifier seconds. This is a 70.7% reduction in verifier time for auditing versus full verification. It does not imply the same percentage reduction in total GPU billing. The [audited-group replay](REWARD_SIGNAL.md) found no CPU correctness disagreements among 131 strict checks. The present results give no evidence that paying for audits improved the final policy over proxy-only here.

## Why did changing the formula break the model?

We sent **every clean numerical failure** back to an H200 with only the reference changed to its paired alternative. This is a post-hoc diagnostic. It never changes a score. Repeated identical source at the same destination was tested once, then credited back to each occurrence. The replay uses three numerical checks with an eager reference for timing. No replay time or speedup enters the primary comparison.

The [first attempt](results/countertest-638973155-invalid-attempt.json) produced 249 CUDA out-of-memory errors and zero launches under a 16 GiB sandbox setting. We discarded the whole attempt and repeated the identical request digest under the primary 32 GiB setting. The [valid replay](results/countertest-638973155.json) completed every test for all 83 distinct source and destination combinations across 23 calls.

| Changed task | Numerical misses, all checkpoints | Passed the familiar formula instead |
| --- | ---: | ---: |
| SwiGLU | 84 | 65 |
| RMSNorm | 72 | 0 |
| Masked softmax | 41 | 0 |
| LayerNorm | 71 | 0 |

All 65 matches came from **14 distinct source and destination combinations** in SwiGLU. None of those draws had exactly the same source as its paired control generation. In the reverse direction none of the 116 control misses solved the changed task. This distinguishes implementing an old formula from copying a string. The repeats are correlated and passing three tests only establishes agreement on those inputs.

The [merged outputs](results/contrast-638973155-merged-r1/base.jsonl) illustrate three different errors.

* **SwiGLU, pair 00, draw 733.** The model wrote `(z * up) / (1 + exp(-z))`. The required exponent was `-(z * up)`. The output failed all three edited tests and passed all three familiar ones. Five of the seven merged numerical misses on changed SwiGLU behaved this way.
* **RMSNorm, pair 04, draw 731.** The target was `(norm * weight + a * residual) * gate`. The generated code applied the weight to the residual too. It passed neither formula. A rule that looks only for stale templates would miss this error.
* **LayerNorm, pair 12, control draw 731.** The code subtracted a nonzero mean from padded lanes, then included those lanes in the variance. This is consistent with the observed one pass in three shapes. The archived verdict gives a count, so it cannot identify the passing shape.

The next experiment should put **one question** first. Can the CPU proxy distinguish structurally plausible errors on new training families where full verification changes the group ranking? Collect an independently authored pool with matched near-misses and full verifier labels. Measure disagreement in normalized group advantages and actual verifier seconds. Only if the proxy makes consequential errors should we pay for a new matched training comparison. Keep this panel out of training and draw new held-out pairs. Include full, proxy-only and corrected audit arms with the same warm checkpoint and matched prompts. Predefine the smallest acceptable quality difference before looking at the next scores.

## Did specialization hurt other capabilities?

The model was never trained on these evaluation responses in this experiment. Pretraining exposure to the public benchmarks is unknown. All checkpoint stages used the original Qwen chat tokenizer, greedy decoding, one answer per item, fixed batch order and H200 GPUs. Each table compares identical inputs within a row. These are internal diagnostic scores. The Halo judges use their own evaluation.

| Screen | Items | Original | Warm SFT | Merged |
| --- | ---: | ---: | ---: | ---: |
| Instructions | 96 | 62 | 63 | 63 |
| Knowledge | 114 | 75 | 77 | 76 |
| Tool calls or refusals | 96 | 96 | 96 | 96 |
| Math, strict answer | 96 | 83 | 72 | 71 |
| Python output, separate run | 800 | 248 | 261 | 262 |

The [402-item screen](results/halo-regression-v1-comparison.json) sampled two questions per [MMLU](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe) subject and 96 [GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) questions. Each of eight instruction templates and eight tool situations appeared 12 times. All models failed the multiline instruction template and passed every tool check. The tool checks grade the emitted call or refusal without using a service. A ceiling on this screen says little about unfamiliar tools.

For [Python output prediction](results/halo-python-v1-comparison.json) we used every [CRUXEval-O question](https://huggingface.co/datasets/cruxeval-org/cruxeval/tree/b96af0450242eb4da433032b90998f25588a5d0f) with a direct instruction and 128 tokens. The [grader](python_output.py) compares Python literals including the types of nested values. It never executes generated programs. Merged gained 27 answers and lost 13 against original. Relative to warm it gained just one and lost none. This is a check on reading short functions. A score of 262/800 still leaves 538 misses, and code synthesis, debugging and agentic tool use remain open.

### The math regression is real under the requested output contract

In the screen, 11 of 14 newly missed answers had the correct number followed by a closing `####`. Before scoring the other 1,223 test questions we fixed a primary and a diagnostic grade. The primary requires a final line with `####` followed by the right number, allowing optional whitespace. The diagnostic also accepts a single closing `####`. Reaching the 384-token limit without EOS fails both.

| Remaining GSM8K questions, same 1,223 items | Original | Warm SFT | Merged |
| --- | ---: | ---: | ---: |
| Original instruction, strict | 1,071 | 956 | 952 |
| Original instruction, closing delimiter allowed | 1,105 | 1,124 | 1,131 |
| Original instruction, truncated | 74 | 54 | 42 |
| Describe the hashes in words, strict | 57 | — | 56 |
| Original instruction plus one literal example, strict | 1,096 | 1,123 | 1,125 |

The [confirmed strict result](results/halo-math-v1-comparison.json) dropped **9.73 percentage points** from original to merged. Of the 119 net losses, 115 were already present after SFT. On individual items the merged model gained 40 and lost 159. Of those 159 losses, allowing the closing delimiter recovered 142, six were truncated and 11 remained unmatched. A downstream parser expecting the original format would still reject these outputs.

There is no convincing evidence of better arithmetic from relaxing the grader. The original model hit the token limit more often. Of 44 gains under the relaxed rule, 36 had truncated original answers. Among the 1,138 items finished by both models, the relaxed score was 1,099 for original and 1,095 for merged. This completed subset is descriptive because each model influences which items enter it.

Two exploratory prompt changes used the same 1,223 questions, identical generation settings and the unchanged strict grader. [Describing the required characters in words](results/halo-format-v1-comparison.json) removed the literal `####` from the prompt. Both models often emitted a heading, then the number on the next line. Both scores collapsed. [Appending a literal example](results/halo-example-v1-comparison.json) kept the original instruction intact and showed `#### 12345`. The digits 12345 never occur in the source panel. No model supplied the example number as a strict final answer. Merged scored 173 more correct answers than it did on the original prompt. Relative to the original checkpoint with this same example it gained 46 and lost 17. Of those 46 gains, 34 involved truncated original answers. Among 1,137 items both checkpoints completed, the scores were 1,090 original and 1,091 merged. The two follow-ups measure prompt sensitivity on reused questions. Neither replaces the primary result.

## Reproduce the analysis

[Transfer](results/contrast-638973155-comparison.json) and [replay](results/countertest-638973155-comparison.json) counts can be recomputed from this checkout without running generated code. The [panel](results/contrast-638973155-panel.json) was fixed at seed 638973155. Each run has a job record, generation summary, output file with source text and individual GPU verdicts, teacher scores and negative controls. The [protocol](CONTRAST_TEST.md) includes the command to score a new model on a cloud GPU. Substitute this seed to reproduce the panel. The complete experiment used the Qwen3-4B-Instruct-2507 base, the same two-stage SFT checkpoint, the merged audited 731 model and nine step-60 adapters.

```bash
python -m competition.triton_frontier.analyze_contrast
python -m competition.triton_frontier.countertest
python -m unittest competition.triton_frontier.test_evidence \
  competition.triton_frontier.test_countertest competition.triton_frontier.test_python_output
```

To regrade the text outputs, reconstruct the public question panels in a fresh temporary directory on a connected cloud runner with the project dependencies. The prepare commands download the pinned datasets and perform no inference. The full question panels stay outside Git. The checkers compare the panels, item order, generations, scoring and run conditions against their archived hashes and summaries.

```bash
p=$(mktemp -d)
r=competition/triton_frontier/results
python -m competition.triton_frontier.regression_suite --prepare-only --output "$p/halo-regression-v1"
python -m competition.triton_frontier.math_confirmation --prepare-only --output "$p/halo-math-v1"
python -m competition.triton_frontier.python_output --prepare-only --output "$p/halo-python-v1"
python -m competition.triton_frontier.analyze_regression --root "$r" --panel "$p/halo-regression-v1/panel.jsonl"
python -m competition.triton_frontier.analyze_math_confirmation --panels "$p"
for t in python format example
do
  python -m competition.triton_frontier.analyze_followup --panels "$p" --task "$t"
done
```

The [transfer runner](modal_contrast.py) and [text runner](modal_regression.py) require the archived cloud checkpoints for generation. The [replay runner](modal_countertest.py) uses the archived generated sources on H200 workers without access to the checkpoint volume. GPU timing is specific to this hardware and harness. Regrade commands do not retrain a model, rerun a GPU, or establish public availability of private checkpoints.
