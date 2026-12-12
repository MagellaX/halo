"""Verify teachers, run Halo LoRA SFT, and compare held-out base and adapter.

Run this module in one GPU cloud job. No model or dataset is published.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from datasets import Dataset, DatasetDict
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from competition.kernel_eval.upstream.kernels import extract_kernel_source
from competition.triton_gate.verifier import run_triton_verifier
from competition.triton_model_eval import BASE, BASE_REVISION, MAX_NEW_TOKENS, SYSTEM_PROMPT
from competition.triton_seed.panel import build_panel
from halo.environments.sandbox.factory import build_sandbox


def emit(tag: str, payload: dict) -> None:
    sys.stdout.write(tag + " " + json.dumps(payload, sort_keys=True) + "\n")
    sys.stdout.flush()


def sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def verify_teachers(panel: list[dict], panel_dir: Path, sandbox) -> None:
    for case in panel:
        directory = panel_dir / case["case"]
        teacher = (directory / "teacher.py").read_text(encoding="utf-8")
        prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
        if sha256(teacher) != case["teacher_sha256"] or sha256(prompt) != case["prompt_sha256"]:
            raise RuntimeError(f"Panel file hash mismatch: {case['case']}")
        verdict, elapsed = run_triton_verifier(
            sandbox,
            submission=teacher,
            task_py=(directory / "task.py").read_text(encoding="utf-8"),
            task_yml=(directory / "task.yml").read_text(encoding="utf-8"),
            reference_src=(directory / "reference.py").read_text(encoding="utf-8"),
            timeout=120.0,
        )
        emit("TRITON_SFT_TEACHER", {
            "case": case["case"], "split": case["split"], "teacher_sha256": case["teacher_sha256"],
            "verdict": verdict, "verifier_s": elapsed,
        })
        if not verdict.get("all_pass") or verdict.get("triton_launches", 0) <= 0:
            raise RuntimeError(f"Teacher not fully verified with a Triton launch: {case['case']}")


def prepare_data(panel: list[dict], panel_dir: Path, output: Path) -> tuple[Path, list[dict]]:
    train = [case for case in panel if case["split"] == "train"]
    heldout = [case for case in panel if case["split"] == "holdout"]
    if len(train) != 9 or len(heldout) != 4 or {c["family"] for c in train} & {c["family"] for c in heldout}:
        raise RuntimeError("Expected 9 train / 4 family-disjoint holdout cases")
    messages = []
    for case in train:
        directory = panel_dir / case["case"]
        messages.append({"messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": (directory / "prompt.txt").read_text(encoding="utf-8")},
            {"role": "assistant", "content": (directory / "teacher.py").read_text(encoding="utf-8")},
        ]})
    dataset_path = output / "train_dataset"
    # Halo requires a test split. This duplicate train row is only a loader placeholder;
    # eval_strategy=no and the genuine held-out cases never enter the SFT dataset.
    DatasetDict({"train": Dataset.from_list(messages), "test": Dataset.from_list(messages[:1])}).save_to_disk(
        str(dataset_path)
    )
    emit("TRITON_SFT_DATA", {
        "train_rows": len(messages), "unique_teacher_programs": len({c["teacher_sha256"] for c in train}),
        "train_families": sorted({c["family"] for c in train}),
        "holdout_families": sorted({c["family"] for c in heldout}),
        "dataset_path": str(dataset_path), "eval_loader_placeholder_from_train": True,
    })
    return dataset_path, messages


def check_train_lengths(tokenizer, messages: list[dict]) -> None:
    lengths = [
        len(tokenizer(tokenizer.apply_chat_template(row["messages"], tokenize=False),
                      add_special_tokens=False)["input_ids"])
        for row in messages
    ]
    emit("TRITON_SFT_TOKEN_LENGTHS", {"lengths": lengths, "max_length": 4096})
    if len(lengths) != 9 or any(length > 4096 for length in lengths):
        raise RuntimeError("Training would silently lose a verified example at max_length=4096")


def evaluate(label: str, model, tokenizer, heldout: list[dict], panel_dir: Path, sandbox, records_path: Path) -> dict:
    model.eval()
    records = []
    with records_path.open("w", encoding="utf-8") as stream:
        for case in heldout:
            directory = panel_dir / case["case"]
            prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
            chat = tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True,
            )
            prompt_ids = tokenizer(chat, return_tensors="pt")["input_ids"].to(model.device)
            started = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(
                    input_ids=prompt_ids, max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False, pad_token_id=tokenizer.eos_token_id,
                )
            generation_s = time.perf_counter() - started
            token_ids = output[0, prompt_ids.shape[1]:].tolist()
            completion = tokenizer.decode(token_ids, skip_special_tokens=True)
            source = extract_kernel_source(completion)
            verdict, verifier_s = run_triton_verifier(
                sandbox, submission=source,
                task_py=(directory / "task.py").read_text(encoding="utf-8"),
                task_yml=(directory / "task.yml").read_text(encoding="utf-8"),
                reference_src=(directory / "reference.py").read_text(encoding="utf-8"),
                timeout=120.0,
            )
            if verdict.get("n_tests") == 0:
                raise RuntimeError(f"Verifier ran zero tests on {label}/{case['case']}: {verdict.get('error')}")
            row = {
                "arm": label, "case": case["case"], "family": case["family"],
                "prompt_sha256": case["prompt_sha256"], "source_sha256": sha256(source),
                "completion": completion, "source": source, "generated_tokens": len(token_ids),
                "hit_generation_limit": len(token_ids) >= MAX_NEW_TOKENS,
                "generation_s": generation_s, "verifier_s": verifier_s, "verdict": verdict,
            }
            records.append(row)
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            stream.flush()
            emit("TRITON_SFT_EVAL", row)
    return {r["case"]: r for r in records}


def make_config(dataset_path: Path, output: Path) -> Path:
    config_path = output / "halo_sft.yaml"
    checkpoint_dir = output / "adapter"
    # Based on examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml. Nine rows,
    # two epochs, batch one: eighteen optimizer steps and one final checkpoint.
    config_path.write_text(
        f"""model_name_or_path: {BASE}
model_revision: {BASE_REVISION}
dataset: {dataset_path.as_posix()}
conversation_field: messages
train_on_completions_only: true
assistant_message_template: "<|im_start|>assistant\\n"
use_peft: true
lora_r: 16
lora_alpha: 32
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
num_train_epochs: 2.0
gradient_accumulation_steps: 1
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false
learning_rate: 1.0e-4
lr_scheduler_type: constant
warmup_steps: 0
max_length: 4096
packing: false
output_dir: {checkpoint_dir.as_posix()}
eval_strategy: 'no'
save_strategy: steps
save_steps: 18
save_total_limit: 1
save_only_model: true
logging_steps: 1
logging_first_step: true
report_to: none
dataloader_num_workers: 0
seed: 731
bf16: true
""",
        encoding="utf-8",
    )
    return config_path


def checkpoint(output: Path) -> Path:
    candidates = sorted((output / "adapter").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    if not candidates or not (candidates[-1] / "adapter_config.json").exists():
        raise RuntimeError("Halo SFT completed without a saved LoRA adapter checkpoint")
    if candidates[-1].name != "checkpoint-18":
        raise RuntimeError(f"Expected 18 optimizer steps, got {candidates[-1].name}")
    return candidates[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/tmp/halo-triton-sft"))
    parser.add_argument("--sft-script", type=Path, default=Path("scripts/training/sft.py"))
    parser.add_argument("--train-timeout-s", type=int, default=2400)
    parser.add_argument("--usd-per-hour", type=float, default=None, help="Quoted GPU-hour price for a cost estimate")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires a cloud CUDA GPU")
    if not args.sft_script.is_file():
        raise FileNotFoundError(f"Bundle the Halo SFT entrypoint: {args.sft_script}")
    if args.train_timeout_s <= 0 or (args.usd_per_hour is not None and args.usd_per_hour <= 0):
        parser.error("train timeout and quoted hourly price must be positive")
    job_started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    panel_dir = args.output / "panel"
    panel = build_panel(panel_dir)
    panel_sha256 = (panel_dir / "panel.sha256").read_text(encoding="utf-8").strip()
    emit("TRITON_SFT_START", {
        "panel_sha256": panel_sha256, "base": BASE, "base_revision": BASE_REVISION,
        "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy", "seed": 731,
        "gpu": torch.cuda.get_device_name(), "sft_script": str(args.sft_script),
    })
    sandbox = build_sandbox("local", memory_limit_mb=32768)
    verify_teachers(panel, panel_dir, sandbox)
    dataset_path, messages = prepare_data(panel, panel_dir, args.output)
    heldout = [case for case in panel if case["split"] == "holdout"]
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=BASE_REVISION)
    check_train_lengths(tokenizer, messages)

    started = time.perf_counter()
    base = AutoModelForCausalLM.from_pretrained(
        BASE, revision=BASE_REVISION, torch_dtype=torch.bfloat16, device_map="auto"
    )
    base_rows = evaluate("base", base, tokenizer, heldout, panel_dir, sandbox, args.output / "base.jsonl")
    del base
    gc.collect()
    torch.cuda.empty_cache()
    base_eval_s = time.perf_counter() - started

    config = make_config(dataset_path, args.output)
    started = time.perf_counter()
    emit("TRITON_SFT_TRAIN_START", {"config": str(config), "config_sha256": sha256(config.read_text(encoding="utf-8"))})
    environment = os.environ.copy()
    environment.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    subprocess.run(
        [sys.executable, str(args.sft_script), str(config)], check=True,
        timeout=args.train_timeout_s, env=environment,
    )
    train_s = time.perf_counter() - started
    adapter_path = checkpoint(args.output)
    emit("TRITON_SFT_TRAIN_END", {"adapter_path": str(adapter_path), "train_s": train_s})

    started = time.perf_counter()
    base = AutoModelForCausalLM.from_pretrained(
        BASE, revision=BASE_REVISION, torch_dtype=torch.bfloat16, device_map="auto"
    )
    adapter = PeftModel.from_pretrained(base, str(adapter_path))
    adapter_rows = evaluate("adapter", adapter, tokenizer, heldout, panel_dir, sandbox, args.output / "adapter.jsonl")
    adapter_eval_s = time.perf_counter() - started

    paired = []
    for case in heldout:
        before = base_rows[case["case"]]
        after = adapter_rows[case["case"]]
        if before["prompt_sha256"] != after["prompt_sha256"]:
            raise RuntimeError(f"Paired prompt changed: {case['case']}")
        paired.append({
            "case": case["case"], "family": case["family"],
            "base_pass": bool(before["verdict"].get("all_pass")),
            "adapter_pass": bool(after["verdict"].get("all_pass")),
            "base_speedup": before["verdict"].get("geom_speedup"),
            "adapter_speedup": after["verdict"].get("geom_speedup"),
            "base_triton_launches": before["verdict"].get("triton_launches", 0),
            "adapter_triton_launches": after["verdict"].get("triton_launches", 0),
        })
    base_pass = sum(row["base_pass"] for row in paired)
    adapter_pass = sum(row["adapter_pass"] for row in paired)
    base_fast = sum(row["base_pass"] and (row["base_speedup"] or 0) > 1.05 for row in paired)
    adapter_fast = sum(row["adapter_pass"] and (row["adapter_speedup"] or 0) > 1.05 for row in paired)
    no_regressions = all(not row["base_pass"] or row["adapter_pass"] for row in paired)
    smoke_positive = (
        adapter_pass >= 2 and adapter_pass - base_pass >= 2
        and adapter_fast >= 1 and adapter_fast >= base_fast and no_regressions
    )
    summary = {
        "panel_sha256": panel_sha256, "base_revision": BASE_REVISION, "n_holdout": 4,
        "base_pass": base_pass, "adapter_pass": adapter_pass,
        "base_correct_and_faster_105": base_fast, "adapter_correct_and_faster_105": adapter_fast,
        "paired": paired, "base_eval_s": base_eval_s, "train_s": train_s,
        "adapter_eval_s": adapter_eval_s, "total_wall_s": time.perf_counter() - job_started,
        "quoted_usd_per_hour": args.usd_per_hour,
        "next_gate": "expand to >=20 new family-disjoint holdouts and >=3 seeds before RL scale-up",
        "smoke_positive": smoke_positive,
        "smoke_criteria": ">=2/4 adapter passes, >=2 net new passes, >=1 correct+faster(1.05x), no lost base passes",
    }
    if args.usd_per_hour is not None:
        summary["estimated_gpu_usd"] = summary["total_wall_s"] * args.usd_per_hour / 3600
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    emit("TRITON_SFT_SUMMARY", summary)


if __name__ == "__main__":
    main()
