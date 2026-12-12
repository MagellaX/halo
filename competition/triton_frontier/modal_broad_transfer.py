"""Matched pre/post-SFT generation and strict verification on frozen broad tasks."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
KBV = Path(os.environ["HALO_KBV_CASES"]) if modal.is_local() else Path("/workspace/kbv")
DRT = Path(os.environ["HALO_DRT_EVAL"]) if modal.is_local() else Path("/workspace/drt")
DRT_ALL = (Path(os.environ["HALO_DRT_ALL"]) if modal.is_local() and os.environ.get("HALO_DRT_ALL")
           else Path("/workspace/drt_all"))
SELECTION = ROOT / "competition/triton_frontier/broad_transfer_selection.json"
WITHIN_SELECTION = ROOT / "competition/triton_frontier/within_family_selection.json"
COMPOSITION_SELECTION = ROOT / "competition/triton_frontier/composition_selection.json"
WARM = "merged-frontier-frontier-sft-step20-1d0d93bf3712-step20-f317e83a21df"
SEEDS = (731, 732, 733)
app = modal.App("halo-broad-transfer-prepost-sft")
volume = modal.Volume.from_name("halo-frontier-cloud", version=2)
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
         .entrypoint([])
         .add_local_dir(str(KBV), "/workspace/kbv")
         .add_local_dir(str(DRT), "/workspace/drt")
         .add_local_dir(str(ROOT / "competition"), "/workspace/competition",
                        ignore=lambda path: (path.is_dir() and path.name in {"results", "__pycache__"})
                        or (path.is_file() and path.suffix != ".py"
                            and path.name not in {"broad_transfer_selection.json",
                                                  "within_family_selection.json",
                                                  "composition_selection.json"})))
if modal.is_local() and os.environ.get("HALO_DRT_ALL"):
    image = image.add_local_dir(str(DRT_ALL), "/workspace/drt_all")


def selected_tasks(expected_selection_sha256: str, panel: str) -> list[dict]:
    if panel not in {"external", "within", "composition"}:
        raise ValueError(panel)
    selection_file = {"external": SELECTION, "within": WITHIN_SELECTION,
                      "composition": COMPOSITION_SELECTION}[panel]
    if hashlib.sha256(selection_file.read_bytes()).hexdigest() != expected_selection_sha256:
        raise RuntimeError("Frozen broad transfer selection changed")
    selection = json.loads(selection_file.read_text(encoding="utf-8"))
    tasks = []
    if panel in {"within", "composition"}:
        manifest_file = DRT_ALL / "manifest.json"
        if hashlib.sha256(manifest_file.read_bytes()).hexdigest() != selection["source_manifest_sha256"]:
            raise RuntimeError("Within-family source manifest changed")
        for case in selection["selected_cases"]:
            directory = DRT_ALL / case["case"]
            prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
            reference = (directory / "reference.py").read_text(encoding="utf-8")
            if (hashlib.sha256(prompt.encode()).hexdigest() != case["prompt_sha256"]
                    or hashlib.sha256(reference.encode()).hexdigest() != case["reference_sha256"]):
                raise RuntimeError("Within-family selected case changed: " + case["case"])
            tasks.append({"label": "drt", "task_id": case["case"],
                          "directory": directory, "prompt": prompt,
                          "prompt_sha256": case["prompt_sha256"]})
        return tasks
    for label, root, section, ids, key in (
        ("kbv", KBV, "kernelbench_verified", selection["kernelbench_verified"]["problem_ids"], "problem_id"),
        ("drt", DRT, "drtriton", selection["drtriton"]["case_ids"], "case"),
    ):
        manifest_file = root / "manifest.json"
        if hashlib.sha256(manifest_file.read_bytes()).hexdigest() != selection[section]["manifest_sha256"]:
            raise RuntimeError(label + " upstream task manifest changed")
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        lookup = {case[key]: case for case in manifest["cases"]}
        for task_id in ids:
            case = lookup[task_id]
            directory = root / (f"{task_id:03d}" if label == "kbv" else task_id)
            prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
            reference = (directory / "reference.py").read_text(encoding="utf-8")
            if (hashlib.sha256(prompt.encode()).hexdigest() != case["prompt_sha256"]
                    or hashlib.sha256(reference.encode()).hexdigest() != case["reference_sha256"]):
                raise RuntimeError("Selected case changed: " + str(task_id))
            tasks.append({"label": label, "task_id": task_id, "directory": directory,
                          "prompt": prompt, "prompt_sha256": case["prompt_sha256"]})
    return tasks


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, gpu="H200",
              cpu=4, memory=32768, timeout=4 * 3600)
def generate(variant: str, expected_selection_sha256: str, source_sha: str,
             panel: str = "external") -> dict:
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    from competition.triton_model_eval import SYSTEM_PROMPT  # noqa: PLC0415

    if variant not in {"warm", "broad", "all", "fast"}:
        raise ValueError(variant)
    tasks = selected_tasks(expected_selection_sha256, panel)
    output = Path("/mnt/checkpoints") / f"{'broad' if panel == 'external' else panel}-transfer-{variant}-v1"
    output.mkdir(exist_ok=True)
    generations = output / "generations.jsonl"
    expected = [(task["label"], task["task_id"], seed)
                for task in tasks for seed in SEEDS]
    existing = ([json.loads(line) for line in generations.read_text(encoding="utf-8").splitlines()
                 if line.strip()] if generations.is_file() else [])
    if len(existing) > len(expected) or any(
        (row["label"], row["task_id"], row["seed"]) != key
        for row, key in zip(existing, expected, strict=False)
    ):
        raise RuntimeError("Saved generations do not match the frozen task order")
    if len(existing) == len(expected):
        return {"variant": variant, "outputs": len(existing), "resumed": True}
    model_path = Path("/mnt/checkpoints") / WARM
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16,
                                                device_map="auto")
    if variant in {"broad", "all", "fast"}:
        run_dir = "drtriton-broad-sft-v1" if variant == "broad" else f"drtriton-broad-sft-{variant}-v1"
        summary = json.loads((Path("/mnt/checkpoints") / run_dir /
                              "summary.json").read_text(encoding="utf-8"))
        model = PeftModel.from_pretrained(model, summary["final_checkpoint"])
    model.eval()
    with generations.open("a", encoding="utf-8") as stream:
        for task in tasks:
            for seed in SEEDS:
                index = tasks.index(task) * len(SEEDS) + SEEDS.index(seed)
                if index < len(existing):
                    continue
                chat = tokenizer.apply_chat_template(
                    [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": task["prompt"]}],
                    tokenize=False, add_generation_prompt=True)
                ids = tokenizer(chat, return_tensors="pt")["input_ids"].to(model.device)
                torch.manual_seed(seed + index * 1000)
                torch.cuda.manual_seed_all(seed + index * 1000)
                with torch.inference_mode():
                    output_ids = model.generate(
                        input_ids=ids, do_sample=True, temperature=0.8, top_p=0.95,
                        max_new_tokens=2048, pad_token_id=tokenizer.eos_token_id)
                completion = tokenizer.decode(output_ids[0, ids.shape[1]:].tolist(),
                                              skip_special_tokens=True)
                row = {"label": task["label"], "task_id": task["task_id"],
                       "seed": seed, "prompt_sha256": task["prompt_sha256"],
                       "completion": completion,
                       "generated_tokens": int(output_ids.shape[-1] - ids.shape[-1]),
                       "hit_limit": output_ids.shape[-1] - ids.shape[-1] >= 2048}
                stream.write(json.dumps(row, sort_keys=True) + "\n")
                stream.flush()
                existing.append(row)
                if len(existing) % 5 == 0:
                    volume.commit()
    run = {"variant": variant, "panel": panel, "source_sha": source_sha,
           "selection_sha256": expected_selection_sha256,
           "outputs": len(existing), "tasks": len(tasks),
           "seeds": list(SEEDS), "temperature": 0.8, "top_p": 0.95,
           "max_new_tokens": 2048}
    (output / "generation_run.json").write_text(json.dumps(run, sort_keys=True, indent=2) + "\n",
                                                encoding="utf-8")
    volume.commit()
    return run


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, gpu="H200",
              cpu=4, memory=32768, timeout=4 * 3600)
def verify(variant: str, expected_selection_sha256: str, source_sha: str,
           panel: str = "external", partial: bool = False) -> dict:
    from competition.kernel_eval.upstream.kernels import extract_kernel_source  # noqa: PLC0415
    from competition.triton_gate.verifier import (  # noqa: PLC0415
        CompiledReferenceError,
        run_triton_verifier_many,
    )
    from halo.environments.sandbox.factory import build_sandbox  # noqa: PLC0415

    if variant not in {"warm", "broad", "all", "fast"}:
        raise ValueError(variant)
    tasks = selected_tasks(expected_selection_sha256, panel)
    output = Path("/mnt/checkpoints") / f"{'broad' if panel == 'external' else panel}-transfer-{variant}-v1"
    generations = [json.loads(line) for line in (output / "generations.jsonl").read_text().splitlines()
                   if line.strip()]
    expected = [(task["label"], task["task_id"], seed)
                for task in tasks for seed in SEEDS]
    if partial:
        generations = generations[:len(generations) // len(SEEDS) * len(SEEDS)]
    if (len(generations) > len(expected) or (not partial and len(generations) != len(expected))
            or any(
                (row["label"], row["task_id"], row["seed"]) != key
                for row, key in zip(generations, expected, strict=False))):
        raise RuntimeError("Generation coverage incomplete or task order changed")
    results_path = output / "verdicts.jsonl"
    previous = ([json.loads(line) for line in results_path.read_text().splitlines()
                 if line.strip()] if results_path.is_file() else [])
    if len(previous) > len(generations):
        raise RuntimeError("Saved verdicts exceed this generation snapshot")
    if len(previous) > len(expected) or any(
        (row["label"], row["task_id"], row["seed"]) != key
        for row, key in zip(previous, expected, strict=False)
    ):
        raise RuntimeError("Saved verdicts do not match task order")
    sandbox = build_sandbox("local", memory_limit_mb=32768)
    with results_path.open("a", encoding="utf-8") as stream:
        while len(previous) < len(generations):
            start = len(previous)
            end = min(((start // len(SEEDS)) + 1) * len(SEEDS), len(generations))
            task = tasks[start // len(SEEDS)]
            directory = task["directory"]
            batch = generations[start:end]
            sources = [extract_kernel_source(row["completion"]) for row in batch]
            valid_indices = [i for i, source in enumerate(sources) if source.strip()]
            outcomes = [{"status": "invalid_output", "verdict": None, "verifier_s": 0.0}
                        for _ in batch]
            if valid_indices:
                try:
                    verdicts, elapsed = run_triton_verifier_many(
                        sandbox, submissions=[sources[i] for i in valid_indices],
                        task_py=(directory / "task.py").read_text(encoding="utf-8"),
                        task_yml=(directory / "task.yml").read_text(encoding="utf-8"),
                        reference_src=(directory / "reference.py").read_text(encoding="utf-8"),
                        timeout=600.0, benchmark_baseline="compiled")
                    for i, verdict in zip(valid_indices, verdicts, strict=True):
                        outcomes[i] = {"status": "scored", "verdict": verdict,
                                       "verifier_s": elapsed / len(valid_indices),
                                       "shared_batch_size": len(valid_indices)}
                except CompiledReferenceError as error:
                    for i in valid_indices:
                        outcomes[i] = {"status": "baseline_error", "error": str(error)[-800:]}
                except Exception as error:
                    for i in valid_indices:
                        outcomes[i] = {"status": "harness_error", "error": repr(error)[-800:]}
            for generation, source, outcome in zip(batch, sources, outcomes, strict=True):
                row = {"label": task["label"], "task_id": task["task_id"],
                       "seed": generation["seed"],
                       "prompt_sha256": task["prompt_sha256"],
                       "source_sha256": hashlib.sha256(source.encode()).hexdigest(), **outcome}
                stream.write(json.dumps(row, sort_keys=True) + "\n")
                stream.flush()
                previous.append(row)
            volume.commit()
    scored = [row for row in previous if row["status"] == "scored"]
    result = {"variant": variant, "panel": panel, "source_sha": source_sha,
              "selection_sha256": expected_selection_sha256,
              "outputs": len(previous), "status": dict(Counter(row["status"] for row in previous)),
              "correct": sum(bool(row["verdict"].get("all_pass")) for row in scored),
              "correct_faster_105": sum(bool(row["verdict"].get("all_pass"))
                                        and (row["verdict"].get("geom_speedup") or 0) > 1.05
                                        for row in scored),
              "by_dataset": {label: {"n": sum(row["label"] == label for row in previous),
                                     "correct": sum(row["label"] == label
                                                    and row["status"] == "scored"
                                                    and row["verdict"].get("all_pass", False)
                                                    for row in previous)}
                             for label in ("kbv", "drt")}}
    summary_file = output / ("summary.json" if len(previous) == len(expected)
                             else "partial_summary.json")
    summary_file.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n",
                            encoding="utf-8")
    volume.commit()
    return result


@app.local_entrypoint()
def main(variant: str = "warm", stage: str = "generate",
         panel: str = "external") -> None:
    source_sha = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                         cwd=ROOT, text=True).strip()
    if panel not in {"external", "within", "composition"}:
        raise ValueError(panel)
    selection_file = {"external": SELECTION, "within": WITHIN_SELECTION,
                      "composition": COMPOSITION_SELECTION}[panel]
    selection_sha = hashlib.sha256(selection_file.read_bytes()).hexdigest()
    if stage == "generate":
        result = generate.remote(variant, selection_sha, source_sha, panel)
    elif stage == "verify":
        result = verify.remote(variant, selection_sha, source_sha, panel)
    elif stage == "verify-partial":
        result = verify.remote(variant, selection_sha, source_sha, panel, True)
    else:
        raise ValueError(stage)
    sys.stdout.write("BROAD_TRANSFER " + json.dumps(result, sort_keys=True) + "\n")
