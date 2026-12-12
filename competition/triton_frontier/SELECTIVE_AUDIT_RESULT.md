# Selective GPU audit: measured result and claim boundary

The question is whether a cheap CPU kernel check can guide each rollout group
while full H200 verification audits only selected groups, reducing verifier cost
without losing the useful kernel-coding gain from full-verifier RL. The result
below uses the `compiled2` training reward, which grades correctness and
log speedup against `torch.compile`, capped at 2x. The separate evaluation
metric requires correctness and speedup strictly above 1.05x.

For a nondegenerate four-rollout group, the trainer computes a normalized
advantage from the CPU proxy and audits the entire group with known probability
`p`. Its training advantage is
`A_proxy + (audited / p) * (A_full - A_proxy)`. Conditional on the sampled
group, the audit coin makes this an unbiased estimator of the normalized
full-verifier advantage, provided the full verifier and audit probability are
correct. CPU proxy session errors are audited with probability one. This expectation
does not guarantee that a finite RL run will match full-verifier quality.

## Paired training runs

Each seed starts from the same 20-step frontier SFT checkpoint and uses the
same pool of 31 prompts (26 mixed-correctness groups and five with speed
differences). The traces show 30 distinct prompts twice each in 60 Halo RL
updates, matched in order within each seed. The fresh evaluation uses 16 held-out parameter variants
sampled three times at temperature 0.8 and top-p 0.95. Its 48 draws are not 48
independent tasks: they share four training operator templates.

| Training seed | Fresh correct and >1.05x compiled: warm / full / audit | Strict GPU calls: full / audit | Summed verifier seconds: full / audit | Trainer wall seconds: full / audit |
| --- | ---: | ---: | ---: | ---: |
| 731 | 22 / 35 / 39 of 48 | 183 / 54 | 1851.9 / 702.3 | 2094.0 / 948.5 |
| 732 | 22 / 39 / 36 of 48 | 183 / 57 | 1830.8 / 667.2 | 2068.2 / 901.1 |
| 733 | 22 / 36 / 36 of 48 | 185 / 20 | 2114.0 / 329.2 | 2358.7 / 575.6 |

Across the three pairs, selective audit made **131 versus 551 strict GPU
calls** (76.2% fewer), spent **1698.7 versus 5796.7 summed verifier seconds**
(70.7% less, including the CPU proxy), and took **2425.2 versus 6520.8 trainer
wall seconds** (62.8% less). Full verification beat audit by three fresh draws
in seed 732, audit beat full by four in seed 731, and they tied in seed 733.
That is evidence of useful cost reduction with no consistent measured quality
penalty on this related panel. Three paired seeds do not prove statistical
noninferiority, and the savings should not be read as a billed-dollar ratio.
The [three-seed summary](results/frontier-compiled2-three-seed-summary.json)
summarizes the training traces and case-level evaluations.

The [reward analysis](REWARD_SIGNAL.md) also compares the proxy alone and
checks how much measured speed changes the result after a kernel is correct.

On the predeclared eight-case composite-family panel, full and warm models
scored 2/24 across evaluation draws in every seed. Audit scored 2/24,
1/24, and 2/24. No reliable new-family transfer was observed.

## Packaged candidate

The seed-731 audited LoRA adapter was merged into a complete bfloat16 model
on Modal: five safetensors shards totaling 8,044,981,832 bytes. The
[package manifest](results/frontier-rl-modal-compiled2-audit-s731-60-merged/halo_package_manifest.json)
records the source checkpoint and adapter. A separate H200 job loaded the
checkpoint and generated one token. The merged model remains on a private
Modal Volume, so this is not yet a public judge-rerunnable model artifact.
An independent cloud preflight checked the index and tokenizer files and
[hashed every shard](results/frontier-rl-modal-compiled2-audit-s731-60-merged/release_preflight.json)
before release. The five weight shards total 8,044,981,832 bytes, matching the
packaging manifest.

The exact [public evaluation command](eval_public.py) was then run against
the merged checkpoint on H200, with `--panel fresh --turns 1
--benchmark-baseline compiled`. It scored **37/48 correct and >1.05x faster**.
The [summary](results/frontier-eval-public-frontier-rl-modal-compiled2-audit-s731-60-merged/summary.json)
and [all 48 outputs](results/frontier-eval-public-frontier-rl-modal-compiled2-audit-s731-60-merged/base.jsonl)
are archived. The panel hash matches the adapter evaluation. The unmerged
adapter scored 39/48 on that panel; five generated sources differed after
packaging and two formerly passing draws failed. The reason for sampled-source
drift has not been isolated. The **packaged 37/48** is the result to report for
this candidate.

The same evaluator, panel hash, H200 hardware, temperature, top-p, three
sampling seeds, and compiled baseline gave **0/48** for untouched
`Qwen/Qwen3-4B-Instruct-2507` at revision
`cdbee75f17c01a7cc42f958dc650907174af0554`. Its
[summary](results/frontier-eval-public-qwen3-4b-instruct-2507-cdbee75/summary.json)
and [48 outputs](results/frontier-eval-public-qwen3-4b-instruct-2507-cdbee75/base.jsonl)
are archived. The 0/48 to 37/48 difference measures the whole pipeline:
186-row curriculum SFT, 120-row frontier SFT, then 60 audited RL updates.
The narrower audited-RL-stage comparison is the warm 22/48 to packaged 37/48
for seed 731. A different sampling draw of the unmerged adapter scored 39/48,
as shown above. Neither base-model comparison isolates the effect of selective
auditing; the matched full-versus-audit runs do that.

## Long-horizon boundary

A separate six-turn comparison reduced strict GPU calls, but audit spent
6,120 seconds in CPU plus GPU verification versus 6,068 for full verification.
Turn six did not improve over turn one on the fresh panel, and the targeted
eight-pair feedback fork recovered no final turn-eight successes. The
[six-turn analysis](LONG_HORIZON_EXPERIMENT.md) and
[feedback fork](PREFIX_FORK_EXPERIMENT.md) therefore do not justify a claim
that this method scales RL through long repair trajectories.

The supported claim is narrower: on these related one-turn kernel tasks,
selective CPU-guided audits cut measured verifier work and training time while
the three paired runs retained much of the full-verifier model gain. New
operator families, general coding capabilities, and broader audit fidelity
remain open tests.
