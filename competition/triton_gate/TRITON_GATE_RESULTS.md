# Triton verifier transfer gate, December 9, 2026

This is a bounded feasibility experiment for the Halo post-training question: can a cheap estimate select rollout groups for full verification while preserving the gains of training with the full reward? It does **not** establish that claim. The earlier PyTorch-only audit had no Triton output, so this panel first checks a real Triton execution path and the quality of a pinned base model.

## Frozen experiment

- Panel: 13 deterministic cases, 9 train and 4 held out across five fused-kernel families; SHA-256 `285fce4528e87cd6cf691f1ca726c8c51699c1d17b4da243a98a462a9deb3e93`. The held-out families differ from the training families. Teachers are hand-authored and include only five distinct code templates; this is a small smoke panel, not broad evidence of generalization.
- Full verifier: runs three shapes per case on a cloud GPU, blocks PyTorch tensor computation in the candidate, requires actual Triton launches, checks outputs against a reference, and times the accepted candidate against the reference. A separate one-shape GPU proxy and the official Triton CPU interpreter were checked as potential estimators.
- Both GPU probes used the same panel and verifier implementation. They differed in device and Halo image (`hopper-1.3.0` for H200, `blackwell-1.3.0` for RTX PRO 6000).

| Measurement | H200 | RTX PRO 6000 |
| --- | ---: | ---: |
| Verified teacher cases | 13/13 | 13/13 |
| Teacher geometric-mean speedup vs PyTorch, per-case aggregate | 1.424× | 1.333× |
| Full teacher verifier wall time, 13 cases | 52.12 s | 208.56 s |
| One-shape GPU proxy wall time, 13 cases | 50.95 s | 206.63 s |
| Whole probe script wall time | 157.63 s | 643.69 s |
| Quoted hourly price | $5.00 | $2.75 |
| Estimated compute from script wall time | $0.219 | $0.492 |

The cost estimates multiply measured script wall time by [Hugging Face Jobs' quoted GPU hourly rates](https://huggingface.co/docs/hub/en/jobs-pricing). They are not provider bills and exclude scheduling and billing granularity. On this workload, RTX's lower hourly rate did not compensate for its approximately fourfold longer script time. A single test instead of three barely reduced verifier time on either GPU, because setup and compilation dominate this small panel. Neither GPU proxy has a compelling cost advantage here.

The CPU interpreter [job](https://huggingface.co/jobs/alpha69420/6b186e04126924c4c8518c6e) completed 13/13 sessions in 44.87 s total on `cpu-basic`: all 13 teachers passed its probe, all 13 PyTorch-only candidates failed, and a shape-specific wrong Triton candidate **passed**. It is potentially cheap as a filter on separate CPU compute, but cannot predict GPU speed, compilation, or races. Its false positive shows why some full GPU audits remain necessary. If a GPU training job waits synchronously for this CPU result, the idle GPU can erase the dollar saving; end-to-end overlap and selective-audit quality remain unmeasured.

The pinned base `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554` generated **0/13** valid candidates and **0/13** Triton launches, including 0/4 held-out cases, under greedy decoding with a 2048-token cap. Two outputs hit the cap. The teachers preflighted successfully on all 13 cases in the same [base-model job](https://huggingface.co/jobs/alpha69420/6b186cfc6c85904311528b7e), so this is a model-output failure under this prompt and verifier, not a broken teacher environment. An SFT warm-start with paired held-out evaluation is the next quality gate.

## Paired SFT smoke

The [H200 SFT job](https://huggingface.co/jobs/alpha69420/6b186ff96c8590431152931b) verified the 13 teachers, trained a LoRA adapter for 18 optimizer steps on the 9 train prompts (3 distinct teacher programs), and greedily evaluated both pinned base and adapter on the identical 4 held-out prompts with the full GPU verifier. The first attempt [failed before training](https://huggingface.co/jobs/alpha69420/6b186f3a6c85904311529179) because a newer trainer script was bundled over the official image's Halo code; the successful run used the trainer already inside the image.

| Held-out family | Base correct / cases | Adapter correct / cases | Adapter Triton launches | Adapter speedup on passing cases |
| --- | ---: | ---: | ---: | ---: |
| `bias_silu_residual` | 0/2 | 0/2 | 3 per case | none |
| `gated_rmsnorm` | 0/2 | 2/2 | 3 per case | 2.422×, 2.373× |
| **Total** | **0/4** | **2/4** | **3 per case** | **2 correct and >1.05× faster** |

This passes the preregistered smoke criterion. Both passing cases generated the **same source program**, evaluated at two different shapes. It is one successful held-out program pattern, not two independent kernel ideas. The other two cases also launched Triton, but their identical generated source omitted the residual input and computed the wrong SiLU expression; they failed all three correctness tests. The base never launched Triton on these four prompts. Training took 39.07 s and the whole script took 230.08 s, approximately $0.32 at the quoted H200 hourly rate before provider billing granularity.

The result establishes a small, concrete model-quality improvement over the paired base on this panel. It does **not** establish broad kernel generalization, preservation of full-reward RL gains, or selective-audit savings. A larger, independently varied held-out panel and a paired full-versus-audited RL comparison are still needed.

The identical SFT recipe also completed on [RTX PRO 6000](https://huggingface.co/jobs/alpha69420/6b1871c0126924c4c8519492). Both devices produced exactly the same four adapter source hashes and the same 0/4 base, 2/4 adapter correctness result. The two passing RTX cases measured 2.194× and 2.331× against their RTX PyTorch references. Device-specific speedups should not be compared as a GPU ranking because each reference ran on its own device.

| Complete SFT smoke script | H200 | RTX PRO 6000 |
| --- | ---: | ---: |
| Training time | 39.07 s | 45.12 s |
| Whole script wall time | 230.08 s | 412.80 s |
| Quoted hourly price | $5.00 | $2.75 |
| Estimated compute from script wall time | $0.320 | $0.315 |

The roughly 1.3% estimate difference is too small to call a cost win, especially with per-minute billing, job startup and ordinary run variation. RTX is a viable choice for the SFT workflow when wall time is flexible. H200 returns this result about three minutes sooner and was materially cheaper for the verifier-heavy matched probe above.

## Evidence and decision

- [H200 matched probe](https://huggingface.co/jobs/alpha69420/6b186b016c85904311528584): `results/h200_0aea46bd.json`.
- [RTX PRO 6000 matched probe](https://huggingface.co/jobs/alpha69420/6b186b8d6c859043115286d0): `results/rtx_pro_6000_afb003e5.json`.
- [Base-model evaluation](https://huggingface.co/jobs/alpha69420/6b186cfc6c85904311528b7e): `results/h200_base_model_ce2f0820.json`.
- [CPU interpreter probe](https://huggingface.co/jobs/alpha69420/6b186e04126924c4c8518c6e): `results/cpu_interpreter_ac8ccda6.json`.
- [Paired SFT smoke](https://huggingface.co/jobs/alpha69420/6b186ff96c8590431152931b): `results/h200_sft_69ec50c1.json`.
- [Matched RTX SFT smoke](https://huggingface.co/jobs/alpha69420/6b1871c0126924c4c8519492): `results/rtx_sft_e1bc64f3.json`.

**Current decision:** use H200 for rapid feedback and verifier-heavy experiments; RTX PRO 6000 is a reasonable SFT alternative when wall time matters less. The SFT smoke is positive, so expand the quality surface; do not start a large selective-audit RL run yet. The missing evidence is correctness and speed on independently varied new kernels, followed by a controlled full-reward versus selectively audited training comparison with paired prompts, seeds, quality, and end-to-end dollars.
