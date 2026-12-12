# Verified Triton curriculum, 9 December 2026

This is a **warm start and diagnostic**, not evidence yet that selective auditing preserves the gains of full-verifier RL.

## Frozen run

- Cloud job: [Hugging Face H200 SFT](https://huggingface.co/jobs/alpha69420/6b190ae9126924c4c85277d4); completed.
- Source revision bundled in the job: `dc3483cf`; bundle SHA-256: `a9877a9ca256478b6c0bbcb9069b3a89192cb22d5f29702e758d23f4bddc7f96`.
- Base: `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`.
- Panel: 84 distinct generated programs, split by program into 62 train and 22 held out. Each had three shapes including a non-power-of-two column count. Another four held-out programs came from the earlier seed panel. Every teacher passed the full GPU Triton verifier before training.
- Halo SFT: 186 rows, LoRA rank 32, three epochs, 558 optimizer steps. The final adapter is in the private bucket `alpha69420/halo-kernel-checkpoints/curriculum-a9877a9ca256/adapter/checkpoint-558`.
- Training took 225.8 seconds; the full job, including teacher verification and paired generation/evaluation, took 1,330.6 seconds. At the launcher's quoted $5/hour H200 rate, that is an estimated $1.85, **not a billed amount**.

## Paired held-out result

| Panel | Base correct | Adapter correct | Adapter correct and >1.05x PyTorch |
| --- | ---: | ---: | ---: |
| 22 programs withheld from the generator's training split | 0/22 | 22/22 | 22/22 |
| Four earlier, structurally different held-out programs | 0/4 | 2/4 | 2/4 |

The adapter's speedups on the 22 in-generator cases had a minimum of 1.153x, median 1.528x, and maximum 3.621x in this run. These tiny shapes and best-of-three timings need repeated measurement before treating speed differences between candidates as a reliable RL reward. On the older panel, the adapter solved both bias-SiLU-residual cases and neither gated-RMSNorm case. All four emitted Triton launches. The failure is thus a correctness/generalization gap, not just missing Triton syntax.

The strong 22/22 result shows acquisition of the taught grammar. It does **not** establish transfer to new kernel structures: the 84 programs cover a small number of underlying pointwise and row-reduction motifs. Near-zero late training loss is consistent with the curriculum becoming easy. The four older cases are a small probe, not a representative benchmark.

The job's `CURRICULUM_DATA.max_tokens` log printed `2` because the bundled code counted fields in the tokenizer's return object rather than token IDs. The repository fixed this after job launch in `4eb1fcbc`; the logged number is invalid. The 2,048-token training limit and successful run are observable, but this job did not record a valid maximum example length.

Raw paired outputs, verifier verdicts, source hashes, panel manifest, trainer state and configuration are in [`results/curriculum_a9877a9ca256`](results/curriculum_a9877a9ca256). The private bucket retains the adapter and full job artifacts. Next decision: calibrate sampled rollout reward diversity and the CPU proxy against full GPU verdicts, then make a harder RL development panel before committing to paired full versus selectively audited RL.

## Four-sample rollout screen on the taught grammar

The subsequent [H200 screen job](https://huggingface.co/jobs/alpha69420/6b190e89126924c4c8527e39) sampled four outputs for each of 40 stratified training prompts at temperature 0.8 and ran the complete GPU gate on every output. It produced 160/160 correct kernels, 159/160 over 1.05x PyTorch, with 569.4 seconds in the full verifier. The job's total estimated hardware cost at $5/hour was $1.55; that is not an invoice.

Crucially, **all four outputs in each group have exactly the same source SHA-256**. There are only 40 unique sources among 160 outputs. The 40 apparently nonflat reward groups are entirely repeated timing measurements of identical code. Even 24 groups with reward spread above 0.05 are timing noise by construction: median within-source range 0.057, empirical 95th percentile 0.094. No group provides a valid speed preference between distinct kernels. The taught grammar is therefore unsuitable for the planned RL comparison in its current form. See [`analyze_screen.py`](analyze_screen.py) and [`results/screen_1da94fe2f1b0`](results/screen_1da94fe2f1b0).

The [CPU interpreter proxy job](https://huggingface.co/jobs/alpha69420/6b19132d126924c4c85283a5) agreed on all 160 binary correctness labels in these saturated groups, but its constant positive reward gives zero group preference. Its offline advantage MSE therefore equaled audit-only MSE; this is no useful control variate for speed ranking. It took 112.8 seconds of CPU verifier time versus 569.4 seconds of GPU full verifier time on separate hardware. These are component timings, not measured end-to-end training savings.

## Out-of-family frontier

The separate [13-task seed screen](https://huggingface.co/jobs/alpha69420/6b1911ff126924c4c8528218) first verified all teachers, then sampled four outputs per task from the same adapter. There were 39 distinct source hashes among 52 outputs, and all 13 groups contained at least two distinct sources. Only 15/52 outputs passed the full GPU gate; three groups had mixed correctness, six were all failing, and three were all passing. This is a genuine but narrow RL frontier. The two gated-RMSNorm holdouts remained at 0/8 sampled passes. The older v1 wall-clock timing was used here, so speed rewards still need recalibration. See [`results/seed_screen_8d8788ec8d44`](results/seed_screen_8d8788ec8d44).

The [seed CPU proxy job](https://huggingface.co/jobs/alpha69420/6b19144a126924c4c85284e2) agreed with the GPU on 50/52 correctness labels. Its two false passes were both masked-softmax outputs; the one tiny CPU test missed failures on the larger GPU grid. In an offline group-advantage calculation, proxy-plus-audit at 25% audit probability had estimated MSE 0.686 versus 1.031 for audit-only (33.5% lower). This is a 13-group calibration estimate, not a model update or a held-out quality gain. Full-verifier component time was 208.4 seconds on H200; proxy component time was 37.7 seconds on CPU Basic. The hardware rates differ, and concurrent training/serving cost is not included. See [`results/seed_proxy_54f629b55ac4`](results/seed_proxy_54f629b55ac4).

## Timing gate correction

The v1 gate synchronized around Python wall-clock calls and gave apparent speed preferences between identical sources. The new `triton-v2-cudagraph` gate uses Triton's CUDA graph event benchmark with three milliseconds of replay per captured call. On [eight identical-source cases reverified four times](https://huggingface.co/jobs/alpha69420/6b19142d6c85904311539e90), median within-source speedup range fell from 0.193 to 0.029, with a maximum new range of 0.056. Timing noise is reduced but still present. This gate version must be used for subsequent RL labels; old v1 speed rewards are not interchangeable with v2. See [`results/bench_cal_a740e56900f8`](results/bench_cal_a740e56900f8).
