"""Generate on the predeclared external kernel tasks using a cloud H200."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
CASES = Path(os.environ["HALO_KBV_CASES"]) if modal.is_local() else Path("/workspace/external_cases")
EXPECTED = hashlib.sha256((ROOT / "competition/triton_frontier/external_kernelbench_manifest.json")
                          .read_bytes()).hexdigest() if modal.is_local() else ""
MODEL_DIRS = {
    "base": "qwen3-4b-instruct-2507-cdbee75",
    "audit": "frontier-rl-modal-compiled2-audit-s731-60-merged",
}
SYSTEM_PROMPT = (
    "You are a GPU kernel engineer. Return one Python file with a Triton JIT "
    "kernel and custom_kernel(data). The wrapper may read tensor metadata, "
    "allocate the output, and launch Triton. Compute no output with PyTorch. "
    "No tests, prose, or Markdown fences."
)

app = modal.App("halo-kernelbench-transfer-generate")
volume = modal.Volume.from_name("halo-frontier-cloud", version=2)
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
         .entrypoint([]).add_local_dir(str(CASES), "/workspace/external_cases"))


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, gpu="H200",
              cpu=4, memory=32768, timeout=7200)
def generate(variant: str, source_sha: str, expected_manifest_sha256: str) -> dict:
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    if variant not in MODEL_DIRS:
        raise ValueError(variant)
    manifest_path = CASES / "manifest.json"
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != expected_manifest_sha256:
        raise RuntimeError("External task manifest changed after preregistration")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_path = Path("/mnt/checkpoints") / MODEL_DIRS[variant]
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(model_path)
    output = Path("/mnt/checkpoints/external-kbv1") / variant
    output.mkdir(parents=True, exist_ok=True)
    generations = output / "generations.jsonl"
    existing = ([json.loads(line) for line in generations.read_text(encoding="utf-8").splitlines()
                 if line.strip()] if generations.is_file() else [])
    if len(existing) > len(manifest["cases"]) or any(
        row["problem_id"] != case["problem_id"] or row["variant"] != variant
        or row["prompt_sha256"] != case["prompt_sha256"]
        for row, case in zip(existing, manifest["cases"], strict=False)
    ):
        raise RuntimeError("Saved generations do not match the task manifest")
    if len(existing) == len(manifest["cases"]):
        return {"variant": variant, "cases": len(existing), "output": str(output),
                "manifest_sha256": expected_manifest_sha256, "resumed": True}
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path), dtype=torch.bfloat16, device_map="auto")
    model.eval()
    count = len(existing)
    with generations.open("a", encoding="utf-8") as stream:
        for case in manifest["cases"][count:]:
            pid = case["problem_id"]
            prompt = (CASES / f"{pid:03d}" / "prompt.txt").read_text(encoding="utf-8")
            if hashlib.sha256(prompt.encode("utf-8")).hexdigest() != case["prompt_sha256"]:
                raise RuntimeError(f"Prompt changed for problem {pid}")
            chat = tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT},
                 {"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True)
            ids = tokenizer(chat, return_tensors="pt")["input_ids"].to(model.device)
            torch.manual_seed(731 + pid)
            torch.cuda.manual_seed_all(731 + pid)
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=ids, do_sample=True, temperature=0.8, top_p=0.95,
                    max_new_tokens=2048, pad_token_id=tokenizer.eos_token_id)
            completion = tokenizer.decode(generated[0, ids.shape[1]:].tolist(),
                                          skip_special_tokens=True)
            row = {"variant": variant, "problem_id": pid, "name": case["name"],
                   "prompt_sha256": case["prompt_sha256"], "seed": 731 + pid,
                   "completion": completion,
                   "generated_tokens": int(generated.shape[-1] - ids.shape[-1]),
                   "hit_limit": generated.shape[-1] - ids.shape[-1] >= 2048}
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            stream.flush()
            count += 1
            if count % 5 == 0:
                volume.commit()
    (output / "run.json").write_text(json.dumps({
        "variant": variant, "source_sha": source_sha,
        "task_manifest_sha256": expected_manifest_sha256, "cases": count,
        "model": MODEL_DIRS[variant], "temperature": 0.8, "top_p": 0.95,
        "max_new_tokens": 2048}, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return {"variant": variant, "cases": count, "output": str(output),
            "manifest_sha256": expected_manifest_sha256}


@app.local_entrypoint()
def main(variant: str = "audit") -> None:
    if variant not in MODEL_DIRS:
        raise ValueError(variant)
    source_sha = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                         cwd=ROOT, text=True).strip()
    result = generate.remote(variant, source_sha, EXPECTED)
    sys.stdout.write("KBV_EXTERNAL_GENERATION " + json.dumps(result, sort_keys=True) + "\n")
