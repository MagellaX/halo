"""Train a substantial compositional warm start and evaluate three checkpoints."""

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
from competition.triton_frontier.panel import SHAPES, build_panel
from competition.triton_gate.verifier import run_triton_verifier
from competition.triton_model_eval import MAX_NEW_TOKENS, SYSTEM_PROMPT
from competition.triton_seed.panel import build_panel as build_seed_panel
from halo.environments.sandbox.factory import build_sandbox

PANEL_SHA256 = "7938f79473050fae0398d2bcbd2553c0ec156d823274ca2557df5e90d568c80b"
MERGED = Path("/mnt/checkpoints/merged-curriculum-a9877a9ca256-v2")
STEPS = (40, 80, 120)


def emit(tag: str, payload: dict) -> None:
    sys.stdout.write(tag + " " + json.dumps(payload, sort_keys=True) + "\n")
    sys.stdout.flush()


def prepare_data(panel: list[dict], tokenizer, output: Path) -> Path:
    messages = []
    for case in panel:
        if case["split"] != "train":
            continue
        directory = output / "panel" / case["case"]
        reference = (directory / "reference.py").read_text(encoding="utf-8")
        teacher = (directory / "teacher.py").read_text(encoding="utf-8")
        if hashlib.sha256(teacher.encode()).hexdigest() != case["teacher_sha256"]:
            raise RuntimeError("Teacher source changed since full GPU preflight")
        # The same program appears at three shapes, each still has its own prompt.
        template = (directory / "prompt.txt").read_text(encoding="utf-8")
        if reference.count("def ref_kernel(data):") != 1:
            raise RuntimeError("Invalid frontier reference")
        for rows, cols in SHAPES:
            prompt = template.replace("(47, 79)", f"({rows}, {cols})")
            messages.append({"messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": teacher},
            ]})
    lengths = [len(tokenizer(tokenizer.apply_chat_template(row["messages"], tokenize=False),
                             add_special_tokens=False)["input_ids"]) for row in messages]
    if len(messages) != 120 or max(lengths) > 2048:
        raise RuntimeError(f"Expected 120 complete SFT rows under 2048 tokens; got {len(messages)}, {max(lengths)}")
    path = output / "train_dataset"
    DatasetDict({"train": Dataset.from_list(messages),
                 "test": Dataset.from_list(messages[:1])}).save_to_disk(str(path))
    emit("FRONTIER_SFT_DATA", {"rows": len(messages), "max_tokens": max(lengths),
                               "unique_programs": 40})
    return path


def make_config(dataset: Path, output: Path, stop_step: int | None = None) -> Path:
    config = output / "halo_sft.yaml"
    step_limit = f"max_steps: {stop_step}\n" if stop_step is not None else ""
    save_interval = stop_step or 40
    config.write_text(f"""model_name_or_path: {MERGED}
dataset: {dataset}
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
num_train_epochs: 1.0
{step_limit}gradient_accumulation_steps: 1
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false
learning_rate: 5.0e-5
lr_scheduler_type: constant
warmup_steps: 10
max_length: 2048
packing: false
output_dir: {output / 'adapter'}
eval_strategy: 'no'
save_strategy: steps
save_steps: {save_interval}
save_total_limit: 3
save_only_model: true
logging_steps: 10
logging_first_step: true
report_to: none
dataloader_num_workers: 0
seed: 731
bf16: true
""", encoding="utf-8")
    return config


def evaluate(label: str, model, tokenizer, cases: list[dict], directory: Path,
             sandbox, output: Path) -> dict:
    model.eval()
    correct = fast = 0
    with output.open("w", encoding="utf-8") as stream:
        for case in cases:
            case_dir = directory / case["case"]
            prompt = (case_dir / "prompt.txt").read_text(encoding="utf-8")
            chat = tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True,
            )
            ids = tokenizer(chat, return_tensors="pt")["input_ids"].to(model.device)
            with torch.inference_mode():
                output_ids = model.generate(
                    input_ids=ids, do_sample=False, max_new_tokens=MAX_NEW_TOKENS,
                    pad_token_id=tokenizer.eos_token_id,
                )
            completion = tokenizer.decode(output_ids[0, ids.shape[1]:].tolist(), skip_special_tokens=True)
            source = extract_kernel_source(completion)
            verdict, verifier_s = run_triton_verifier(
                sandbox, submission=source,
                task_py=(case_dir / "task.py").read_text(encoding="utf-8"),
                task_yml=(case_dir / "task.yml").read_text(encoding="utf-8"),
                reference_src=(case_dir / "reference.py").read_text(encoding="utf-8"),
                timeout=120.0,
            )
            if verdict.get("n_tests") == 0:
                raise RuntimeError(f"Verifier ran no tests: {label}/{case['case']}")
            passed = bool(verdict.get("all_pass"))
            correct += passed
            fast += passed and (verdict.get("geom_speedup") or 0) > 1.05
            row = {"arm": label, "case": case["case"], "family": case["family"],
                   "prompt_sha256": case["prompt_sha256"],
                   "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                   "source": source, "verdict": verdict, "verifier_s": verifier_s}
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            stream.flush()
            emit("FRONTIER_SFT_EVAL", {"arm": label, "case": case["case"],
                                      "correct": passed, "speedup": verdict.get("geom_speedup")})
    return {"cases": len(cases), "correct": correct, "correct_faster_105": fast}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sft-script", type=Path, default=Path("scripts/training/sft.py"))
    parser.add_argument("--stop-step", type=int, choices=(20,))
    args = parser.parse_args()
    if not torch.cuda.is_available() or not (MERGED / "config.json").is_file():
        raise RuntimeError("Cloud CUDA GPU and private merged warm checkpoint required")
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    panel = build_panel(args.output / "panel")
    if (args.output / "panel" / "panel.sha256").read_text().strip() != PANEL_SHA256:
        raise RuntimeError("Frontier panel changed since teacher verification")
    seed = build_seed_panel(args.output / "seed_panel")
    heldout = [case for case in panel if case["split"] == "holdout"]
    old_heldout = [case for case in seed if case["split"] == "holdout"]
    tokenizer = AutoTokenizer.from_pretrained(MERGED)
    dataset = prepare_data(panel, tokenizer, args.output)
    config = make_config(dataset, args.output, args.stop_step)
    emit("FRONTIER_SFT_START", {"panel_sha256": PANEL_SHA256,
                                "merged": str(MERGED), "gpu": torch.cuda.get_device_name()})
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    train_started = time.perf_counter()
    subprocess.run([sys.executable, str(args.sft_script), str(config)],
                   check=True, timeout=7200, env=env)
    train_s = time.perf_counter() - train_started
    sandbox = build_sandbox("local", memory_limit_mb=32768)
    steps = (args.stop_step,) if args.stop_step is not None else STEPS
    summary = {"train_s": train_s, "steps": list(steps), "train_rows": 120,
               "train_programs": 40, "frontier_heldout_programs": len(heldout),
               "seed_heldout_programs": len(old_heldout), "arms": {}}
    for label, checkpoint in [("warm", None), *[(f"step-{step}", args.output / "adapter" / f"checkpoint-{step}")
                                                  for step in steps]]:
        base = AutoModelForCausalLM.from_pretrained(
            MERGED, torch_dtype=torch.bfloat16, device_map="auto"
        )
        model = PeftModel.from_pretrained(base, str(checkpoint)) if checkpoint else base
        frontier_result = evaluate(label, model, tokenizer, heldout, args.output / "panel",
                                   sandbox, args.output / f"{label}_frontier.jsonl")
        seed_result = evaluate(label, model, tokenizer, old_heldout, args.output / "seed_panel",
                               sandbox, args.output / f"{label}_seed.jsonl")
        summary["arms"][label] = {"frontier": frontier_result, "seed": seed_result}
        emit("FRONTIER_SFT_ARM", {"arm": label, **summary["arms"][label]})
        del model, base
        gc.collect()
        torch.cuda.empty_cache()
    summary["wall_s"] = time.perf_counter() - started
    summary["estimated_gpu_usd"] = summary["wall_s"] * 5.0 / 3600
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    emit("FRONTIER_SFT_SUMMARY", summary)


if __name__ == "__main__":
    main()
