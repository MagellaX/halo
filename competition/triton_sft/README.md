# Verified Triton SFT warm start

One GPU cloud job verifies all 13 hand-authored Triton teachers, trains a LoRA adapter on the 9 train cases, and runs greedy base and adapter generations against the full verifier on the same 4 family-disjoint holdout cases. The base revision, panel hash, prompts, generations, source hashes, verifier verdicts, timings, and paired outcome are logged as `TRITON_SFT_*` JSON lines. The adapter stays in the job's output directory; this experiment publishes no Hub artifacts.

Run from the Halo repository root in the Halo image. Use the trainer script already in the image, so its entrypoint matches its installed Halo package:

```sh
python -m competition.triton_sft.run --output /tmp/halo-triton-sft-$RUN_ID --sft-script scripts/training/sft.py --train-timeout-s 2400 --usd-per-hour "$QUOTED_GPU_USD_PER_HOUR"
```

From the host, `python -m competition.launch_triton_sft --flavor h200` or `--flavor rtx-pro-6000` bundles the experiment for a Hugging Face Job and selects the matching official Halo image. Both hardware flavors have completed the same paired smoke test; the results are in `competition/triton_gate/TRITON_GATE_RESULTS.md`.

Use a unique output path and a cloud-job wall limit of 90 minutes. Pass the provider's current quoted GPU hourly price to estimate cost from measured wall time; provider billing may include scheduling or other time outside this script. The trainer itself has a 40-minute timeout. The output includes `base.jsonl`, `adapter.jsonl`, `summary.json`, Halo's SFT checkpoint/logs, and the panel manifest. Export the JSON lines and summary from job logs before the job expires.

The recipe follows `examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml` and `agent-docs/data/dataset-formats.md`: pinned `Qwen/Qwen3-4B-Instruct-2507` revision, assistant-only loss, LoRA on attention and MLP projections, batch 1, 2 epochs, 18 optimizer steps. Halo needs a test split to load a dataset, so `test` repeats one training row as an unused placeholder; `eval_strategy=no`. Holdout prompts and solutions never enter training.

This is a smoke gate, not a generalization claim. The 9 cases contain only **3 distinct teacher programs**. A positive smoke result requires at least 2 of 4 correct adapter cases, at least 2 net new correct cases versus the paired base, at least 1 correct kernel faster than the reference by >1.05x, and no regression on a base-correct case. A failed teacher verification, missing full-verifier tests, incomplete 18-step checkpoint, or lower result is a no-go for scaling this recipe. Even a positive smoke result needs at least 20 new family-disjoint holdouts and 3 training seeds before a larger RL run. Costs and quality must be measured together; a successful training loss alone does not pass.
