"""Train a broad verified Triton curriculum and score frozen held-out programs."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
from datasets import Dataset, DatasetDict
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from competition.triton_curriculum.panel import ACTIVATIONS, FUSIONS, PROMPT, REDUCTIONS, SHAPES, build_panel
from competition.triton_model_eval import BASE, BASE_REVISION, SYSTEM_PROMPT
from competition.triton_seed.panel import build_panel as build_seed_panel
from competition.triton_sft.run import emit, evaluate, sha256, verify_teachers
from halo.environments.sandbox.factory import build_sandbox


def prepare_data(panel: list[dict], tokenizer, output: Path) -> Path:
    train = [case for case in panel if case["split"] == "train"]
    heldout = [case for case in panel if case["split"] == "holdout"]
    if len(train) != 62 or len(heldout) != 22:
        raise RuntimeError("Curriculum split changed; freeze a new panel before training")
    messages = []
    for case in train:
        transform = (ACTIVATIONS if case["kind"] == "pointwise" else REDUCTIONS)[case["transform"]][0]
        fusion = FUSIONS[case["fusion"]][0]
        teacher = (output / "panel" / case["case"] / "teacher.py").read_text(encoding="utf-8")
        for rows, cols in SHAPES:
            prompt = PROMPT.format(rows=rows, cols=cols, scale=case["scale"],
                                   transform=transform, fusion=fusion)
            messages.append({"messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": teacher},
            ]})
    lengths = [
        len(tokenizer(tokenizer.apply_chat_template(row["messages"], tokenize=False),
                      add_special_tokens=False)["input_ids"])
        for row in messages
    ]
    if any(length > 2048 for length in lengths):
        raise RuntimeError(f"Curriculum example exceeds 2048 tokens: {max(lengths)}")
    path = output / "train_dataset"
    DatasetDict({"train": Dataset.from_list(messages),
                 "test": Dataset.from_list(messages[:1])}).save_to_disk(str(path))
    emit("CURRICULUM_DATA", {
        "rows": len(messages), "unique_programs": len({case["teacher_sha256"] for case in train}),
        "heldout_programs": len(heldout), "max_tokens": max(lengths),
        "dataset_path": str(path),
    })
    return path


def make_config(dataset_path: Path, output: Path) -> Path:
    config = output / "halo_sft.yaml"
    config.write_text(
        f"""model_name_or_path: {BASE}
model_revision: {BASE_REVISION}
dataset: {dataset_path.as_posix()}
conversation_field: messages
train_on_completions_only: true
assistant_message_template: "<|im_start|>assistant\\n"
use_peft: true
lora_r: 32
lora_alpha: 64
lora_target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - gate_proj
  - up_proj
  - down_proj
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
num_train_epochs: 3.0
gradient_accumulation_steps: 1
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false
learning_rate: 5.0e-5
lr_scheduler_type: constant
warmup_steps: 10
max_length: 2048
packing: false
output_dir: {(output / 'adapter').as_posix()}
eval_strategy: 'no'
save_strategy: steps
save_steps: 186
save_total_limit: 3
save_only_model: true
logging_steps: 10
logging_first_step: true
report_to: none
dataloader_num_workers: 0
seed: 731
bf16: true
""",
        encoding="utf-8",
    )
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sft-script", type=Path, default=Path("scripts/training/sft.py"))
    parser.add_argument("--train-timeout-s", type=int, default=7200)
    parser.add_argument("--usd-per-hour", type=float, default=5.0)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Curriculum training requires a cloud CUDA GPU")
    if not args.sft_script.is_file():
        raise FileNotFoundError(args.sft_script)
    free_disk_gb = shutil.disk_usage("/tmp").free / 1e9
    free_gpu_gb = torch.cuda.mem_get_info()[0] / 1e9
    if free_disk_gb < 30 or free_gpu_gb < 55:
        raise RuntimeError(f"Insufficient cloud capacity: disk={free_disk_gb:.1f} GB, GPU={free_gpu_gb:.1f} GB")
    emit("CURRICULUM_PREFLIGHT", {"free_disk_gb": free_disk_gb, "free_gpu_gb": free_gpu_gb})
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    panel = build_panel(args.output / "panel")
    seed_panel = build_seed_panel(args.output / "seed_panel")
    holdout = [case for case in panel if case["split"] == "holdout"]
    holdout.extend(case for case in seed_panel if case["split"] == "holdout")
    emit("CURRICULUM_START", {
        "base": BASE, "base_revision": BASE_REVISION,
        "panel_sha256": (args.output / "panel" / "panel.sha256").read_text().strip(),
        "n_train_programs": 62, "n_holdout_programs": len(holdout),
        "gpu": torch.cuda.get_device_name(),
    })
    sandbox = build_sandbox("local", memory_limit_mb=32768)
    verify_teachers(panel, args.output / "panel", sandbox)
    verify_teachers([case for case in seed_panel if case["split"] == "holdout"],
                    args.output / "seed_panel", sandbox)
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=BASE_REVISION)
    dataset_path = prepare_data(panel, tokenizer, args.output)
    config = make_config(dataset_path, args.output)
    emit("CURRICULUM_TRAIN_START", {"config_sha256": sha256(config.read_text())})
    train_started = time.perf_counter()
    environment = os.environ.copy()
    environment.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    subprocess.run([sys.executable, str(args.sft_script), str(config)],
                   check=True, timeout=args.train_timeout_s, env=environment)
    train_s = time.perf_counter() - train_started
    checkpoint = args.output / "adapter" / "checkpoint-558"
    if not (checkpoint / "adapter_config.json").is_file():
        raise RuntimeError("558-step Halo adapter checkpoint is missing")
    emit("CURRICULUM_TRAIN_END", {"train_s": train_s, "checkpoint": str(checkpoint)})

    base = AutoModelForCausalLM.from_pretrained(
        BASE, revision=BASE_REVISION, torch_dtype=torch.bfloat16, device_map="auto"
    )
    # The earlier held-out panel has a separate directory and was frozen before this curriculum.
    curriculum_holdout = [case for case in holdout if case["case"].startswith(("pointwise_", "reduction_"))]
    original_holdout = [case for case in holdout if case not in curriculum_holdout]
    base_rows = evaluate("base", base, tokenizer, curriculum_holdout, args.output / "panel",
                         sandbox, args.output / "base_curriculum.jsonl")
    base_rows.update(evaluate("base", base, tokenizer, original_holdout,
                              args.output / "seed_panel", sandbox, args.output / "base_original.jsonl"))
    del base
    gc.collect()
    torch.cuda.empty_cache()

    base = AutoModelForCausalLM.from_pretrained(
        BASE, revision=BASE_REVISION, torch_dtype=torch.bfloat16, device_map="auto"
    )
    adapter = PeftModel.from_pretrained(base, str(checkpoint))
    adapter_rows = evaluate("adapter", adapter, tokenizer, curriculum_holdout,
                            args.output / "panel", sandbox, args.output / "adapter_curriculum.jsonl")
    adapter_rows.update(evaluate("adapter", adapter, tokenizer, original_holdout,
                                 args.output / "seed_panel", sandbox, args.output / "adapter_original.jsonl"))
    paired = []
    for case in holdout:
        before, after = base_rows[case["case"]], adapter_rows[case["case"]]
        if before["prompt_sha256"] != after["prompt_sha256"]:
            raise RuntimeError(f"Paired prompt changed: {case['case']}")
        paired.append({"case": case["case"], "family": case["family"],
                       "split": "original" if case in original_holdout else "curriculum",
                       "base_pass": bool(before["verdict"].get("all_pass")),
                       "adapter_pass": bool(after["verdict"].get("all_pass")),
                       "base_speedup": before["verdict"].get("geom_speedup"),
                       "adapter_speedup": after["verdict"].get("geom_speedup"),
                       "base_triton_launches": before["verdict"].get("triton_launches", 0),
                       "adapter_triton_launches": after["verdict"].get("triton_launches", 0)})
    summary = {"paired": paired, "base_revision": BASE_REVISION,
               "train_rows": 186, "train_programs": 62, "optimizer_steps": 558,
               "holdout_programs": len(holdout), "train_s": train_s,
               "wall_s": time.perf_counter() - started,
               "quoted_usd_per_hour": args.usd_per_hour}
    for split in ("curriculum", "original"):
        subset = [row for row in paired if row["split"] == split]
        summary[split] = {
            "cases": len(subset),
            "base_correct": sum(row["base_pass"] for row in subset),
            "adapter_correct": sum(row["adapter_pass"] for row in subset),
            "base_correct_faster_105": sum(row["base_pass"] and (row["base_speedup"] or 0) > 1.05 for row in subset),
            "adapter_correct_faster_105": sum(row["adapter_pass"] and (row["adapter_speedup"] or 0) > 1.05 for row in subset),
        }
    summary["estimated_gpu_usd"] = summary["wall_s"] * args.usd_per_hour / 3600
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    emit("CURRICULUM_SUMMARY", summary)


if __name__ == "__main__":
    main()
