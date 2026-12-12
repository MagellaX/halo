"""Broad verified-kernel SFT warm start with fast frontier rehearsal rows."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
CASES = Path(os.environ["HALO_DRT_CASES"]) if modal.is_local() else Path("/workspace/drt_cases")
MANIFEST_SHA = (hashlib.sha256((CASES / "manifest.json").read_bytes()).hexdigest()
                if modal.is_local() else "")
MODEL = "merged-frontier-frontier-sft-step20-1d0d93bf3712-step20-f317e83a21df"
PANEL_SHA = "7938f79473050fae0398d2bcbd2553c0ec156d823274ca2557df5e90d568c80b"
app = modal.App("halo-broad-verified-sft")
volume = modal.Volume.from_name("halo-frontier-cloud", version=2)
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
         .entrypoint([])
         .add_local_dir(str(CASES), "/workspace/drt_cases")
         .add_local_dir(str(ROOT / "competition"), "/workspace/competition",
                        ignore=lambda path: (path.is_dir() and path.name in {"results", "__pycache__"})
                        or (path.is_file() and path.suffix != ".py"
                            and path.name not in {"within_family_selection.json",
                                                  "composition_selection.json"})))


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, cpu=1,
              memory=8192, timeout=300)
def probe() -> dict:
    model = Path("/mnt/checkpoints") / MODEL
    scripts = [Path("scripts/training/sft.py"),
               Path("/workspace/scripts/training/sft.py")]
    return {"cwd": str(Path.cwd()), "model_ready": (model / "config.json").is_file(),
            "sft_scripts": [str(path) for path in scripts if path.is_file()]}


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, gpu="H200",
              cpu=8, memory=65536, timeout=5 * 3600)
def train(expected_manifest_sha256: str, source_sha: str, variant: str = "balanced") -> dict:
    from datasets import Dataset, DatasetDict  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    from competition.triton_frontier.panel import build_panel  # noqa: PLC0415
    from competition.triton_model_eval import SYSTEM_PROMPT  # noqa: PLC0415

    store = Path("/mnt/checkpoints")
    model = store / MODEL
    if not (model / "config.json").is_file():
        raise FileNotFoundError(model)
    manifest_file = CASES / "manifest.json"
    if hashlib.sha256(manifest_file.read_bytes()).hexdigest() != expected_manifest_sha256:
        raise RuntimeError("Training case manifest changed")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if variant not in {"balanced", "all", "fast"}:
        raise ValueError(variant)
    preflight = store / ("drtriton-sft-preflight-v2" if variant == "balanced"
                         else "drtriton-sft-preflight-all-v1")
    preflight_summary = json.loads((preflight / "summary.json").read_text(encoding="utf-8"))
    if (preflight_summary["manifest_sha256"] != expected_manifest_sha256
            or preflight_summary["cases"] != len(manifest["cases"])):
        raise RuntimeError("Complete GPU preflight for this exact task set is required")
    verdicts = {row["case"]: row for row in (
        json.loads(line) for line in (preflight / "verdicts.jsonl").read_text().splitlines()
        if line.strip())}
    meta_file = store / ("drtriton-meta-preflight-v1" if variant == "balanced"
                         else "drtriton-meta-preflight-all-v1") / "summary.json"
    meta = json.loads(meta_file.read_text())
    if meta["train"]["manifest_sha256"] != expected_manifest_sha256:
        raise RuntimeError("Meta size preflight changed")
    bounded = set(meta["train"]["bounded_case_ids"])
    excluded_eval = set()
    eval_selection_sha = None
    composition_selection_sha = None
    if variant in {"all", "fast"}:
        selection_file = ROOT / "competition/triton_frontier/within_family_selection.json"
        selection = json.loads(selection_file.read_text(encoding="utf-8"))
        eval_selection_sha = hashlib.sha256(selection_file.read_bytes()).hexdigest()
        if (selection["source_manifest_sha256"] != expected_manifest_sha256
                or selection["meta_summary_sha256"] != hashlib.sha256(meta_file.read_bytes()).hexdigest()):
            raise RuntimeError("Within-family holdout does not match the training preflight")
        excluded_eval = set(selection["excluded_from_training"])
        composition_file = ROOT / "competition/triton_frontier/composition_selection.json"
        composition = json.loads(composition_file.read_text(encoding="utf-8"))
        composition_selection_sha = hashlib.sha256(composition_file.read_bytes()).hexdigest()
        if (composition["source_manifest_sha256"] != expected_manifest_sha256
                or composition["meta_summary_sha256"] != hashlib.sha256(meta_file.read_bytes()).hexdigest()
                or composition["within_selection_sha256"] != eval_selection_sha):
            raise RuntimeError("Compositional holdout does not match the training preflight")
        excluded_eval.update(composition["excluded_from_training"])
    verified = [case for case in manifest["cases"] if case["case"] in bounded
                and case["case"] not in excluded_eval
                and verdicts[case["case"]]["status"] == "scored"
                and verdicts[case["case"]]["verdict"].get("all_pass")]
    if len(verified) < 80 or len({case["operators"] for case in verified}) < 65:
        raise RuntimeError(f"Insufficient broad verified teachers: {len(verified)}")
    output = store / ("drtriton-broad-sft-v1" if variant == "balanced"
                      else f"drtriton-broad-sft-{variant}-v1")
    if output.exists():
        raise FileExistsError(output)
    output.mkdir()
    tokenizer = AutoTokenizer.from_pretrained(model)
    messages = []
    lengths = []
    excluded = []
    fast_broad_rows = 0
    selected_cases = []
    for case in verified:
        fast = (verdicts[case["case"]]["verdict"].get("geom_speedup") or 0) > 1.05
        if variant == "fast" and not fast:
            continue
        directory = CASES / case["case"]
        prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
        teacher = (directory / "teacher.py").read_text(encoding="utf-8")
        if (hashlib.sha256(prompt.encode()).hexdigest() != case["prompt_sha256"]
                or hashlib.sha256(teacher.encode()).hexdigest() != case["teacher_sha256"]):
            raise RuntimeError("Selected training row changed")
        row = {"messages": [{"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": teacher}]}
        count = len(tokenizer(tokenizer.apply_chat_template(row["messages"], tokenize=False),
                              add_special_tokens=False)["input_ids"])
        if count > 4096:
            excluded.append({"case": case["case"], "tokens": count})
        else:
            fast_broad_rows += int(fast)
            repetitions = (2 if case["difficulty"] >= 1 else 1) if variant == "fast" else (
                3 if variant == "all" and fast else 1)
            messages.extend([row] * repetitions)
            lengths.append(count)
            selected_cases.append(case)
    if variant == "fast" and (len(selected_cases) < 30 or
                              sum(case["difficulty"] >= 1 for case in selected_cases) < 20):
        raise RuntimeError("Fast-only training pool is below the preregistered coverage floor")
    if len(messages) < (50 if variant == "fast" else 80):
        raise RuntimeError(f"Too few complete broad examples under 4096 tokens: {len(messages)}")
    weighted_broad_count = len(messages)
    broad_count = len(selected_cases)
    panel = build_panel(output / "frontier_panel")
    if (output / "frontier_panel" / "panel.sha256").read_text().strip() != PANEL_SHA:
        raise RuntimeError("Previously verified fast frontier panel changed")
    for case in panel:
        if case["split"] == "train":
            directory = output / "frontier_panel" / case["case"]
            row = {"messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": (directory / "prompt.txt").read_text()},
                {"role": "assistant", "content": (directory / "teacher.py").read_text()},
            ]}
            messages.extend([row] * (2 if variant == "all" else 1))
    frontier_count = 40 * (2 if variant == "all" else 1)
    if len(messages) != weighted_broad_count + frontier_count:
        raise RuntimeError("Expected 40 fast frontier rehearsal rows")
    dataset = output / "dataset"
    DatasetDict({"train": Dataset.from_list(messages),
                 "test": Dataset.from_list(messages[:1])}).save_to_disk(str(dataset))
    config = output / "sft.yaml"
    config.write_text(f"""model_name_or_path: {model}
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
num_train_epochs: {1.0 if variant == 'balanced' else 4.0 if variant == 'fast' else 2.0}
gradient_accumulation_steps: 1
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false
learning_rate: 5.0e-5
lr_scheduler_type: constant
warmup_steps: 10
max_length: 4096
packing: false
output_dir: {output / 'adapter'}
eval_strategy: 'no'
save_strategy: steps
save_steps: 60
save_total_limit: 3
save_only_model: true
logging_steps: 10
logging_first_step: true
report_to: none
dataloader_num_workers: 0
seed: 731
bf16: true
""", encoding="utf-8")
    training_manifest = {"source_sha": source_sha, "variant": variant,
                         "within_family_selection_sha256": eval_selection_sha,
                         "composition_selection_sha256": composition_selection_sha,
                         "excluded_eval_structure_cases": len(excluded_eval),
                         "task_manifest_sha256": expected_manifest_sha256,
                         "meta_summary_sha256": hashlib.sha256(meta_file.read_bytes()).hexdigest(),
                         "broad_rows": broad_count, "weighted_broad_rows": weighted_broad_count,
                         "fast_broad_rows": fast_broad_rows,
                         "teacher_policy": ("strict_correct_and_compiled_speedup_gt_1.05"
                                            if variant == "fast" else "strict_correct"),
                         "fast_multioperator_rows": sum(case["difficulty"] >= 1
                                                       for case in selected_cases),
                         "frontier_rehearsal_rows": 40,
                         "weighted_frontier_rows": frontier_count,
                         "broad_case_ids": [case["case"] for case in selected_cases],
                         "max_broad_tokens": max(lengths), "excluded_over_length": excluded,
                         "difficulty": dict(Counter(case["difficulty"] for case in selected_cases))}
    (output / "training_manifest.json").write_text(
        json.dumps(training_manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    script = next((path for path in (Path("scripts/training/sft.py"),
                                    Path("/workspace/scripts/training/sft.py")) if path.is_file()), None)
    if script is None:
        raise FileNotFoundError("Official Halo SFT script missing from image")
    started = time.perf_counter()
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    subprocess.run([sys.executable, str(script), str(config)], check=True,
                   timeout=4 * 3600, env=env)
    checkpoints = sorted((output / "adapter").glob("checkpoint-*"),
                         key=lambda path: int(path.name.split("-")[-1]))
    if not checkpoints:
        raise RuntimeError("Halo SFT returned without a checkpoint")
    result = {**training_manifest, "train_s": time.perf_counter() - started,
              "final_checkpoint": str(checkpoints[-1]),
              "checkpoints": [str(path) for path in checkpoints]}
    (output / "summary.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n",
                                         encoding="utf-8")
    volume.commit()
    return result


@app.local_entrypoint()
def main(probe_only: bool = False, variant: str = "balanced") -> None:
    if probe_only:
        sys.stdout.write("DRT_BROAD_SFT_PROBE " + json.dumps(probe.remote(), sort_keys=True) + "\n")
        return
    source_sha = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                         cwd=ROOT, text=True).strip()
    result = train.remote(MANIFEST_SHA, source_sha, variant)
    sys.stdout.write("DRT_BROAD_SFT " + json.dumps(result, sort_keys=True) + "\n")
