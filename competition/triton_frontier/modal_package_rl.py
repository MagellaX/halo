"""Merge a completed RL adapter into a judge-loadable cloud checkpoint."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
BASE = "merged-frontier-frontier-sft-step20-1d0d93bf3712-step20-f317e83a21df"
app = modal.App("halo-triton-frontier-package-rl")
volume = modal.Volume.from_name("halo-frontier-cloud", version=2)
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
         .entrypoint([]))


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, gpu="H200",
              cpu=4, memory=65536, timeout=3600)
def package(arm: str, seed: int, objective: str, steps: int,
            turns: int, source_sha: str) -> dict:
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    store = Path("/mnt/checkpoints")
    base_dir = store / BASE
    slug = (f"frontier-rl-modal-{arm}-s{seed}-{steps}" if objective == "eager4" else
            f"frontier-rl-modal-{objective}-{arm}-s{seed}-{steps}")
    if turns > 1:
        slug += f"-t{turns}"
    adapter_dir = store / slug / "adapter" / f"checkpoint-{steps}"
    output = store / f"{slug}-merged"
    if output.exists():
        raise FileExistsError(output)
    if not (base_dir / "config.json").is_file() or not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError("Complete base and adapter checkpoints are required")
    started = time.perf_counter()
    base = AutoModelForCausalLM.from_pretrained(
        str(base_dir), torch_dtype=torch.bfloat16, device_map="auto")
    tuned = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
    merged = tuned.merge_and_unload(safe_merge=True)
    merged.save_pretrained(output, safe_serialization=True, max_shard_size="2GB")
    tokenizer = AutoTokenizer.from_pretrained(str(base_dir))
    tokenizer.save_pretrained(output)
    shards = sorted(output.glob("*.safetensors"))
    if not shards or not (output / "config.json").is_file():
        raise RuntimeError("Merged checkpoint lacks model shards or configuration")
    training = json.loads((store / slug / "run_manifest.json").read_text(encoding="utf-8"))
    manifest = {"packaging_source_sha": source_sha, "training_source_sha": training["source_sha"],
                "source_base": BASE, "source_adapter": str(adapter_dir.relative_to(store)),
                "output": output.name, "arm": arm, "seed": seed, "steps": steps,
                "turns": turns, "objective": objective,
                "dtype": "bfloat16", "shard_count": len(shards),
                "weight_bytes": sum(item.stat().st_size for item in shards),
                "wall_s": time.perf_counter() - started}
    (output / "halo_package_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    volume.commit()
    return manifest


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, gpu="H200",
              cpu=4, memory=65536, timeout=900)
def validate_package(arm: str, seed: int, objective: str, steps: int,
                     turns: int) -> dict:
    """Load the merged checkpoint independently and generate one token."""
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    slug = f"frontier-rl-modal-{objective}-{arm}-s{seed}-{steps}"
    if turns > 1:
        slug += f"-t{turns}"
    output = Path("/mnt/checkpoints") / f"{slug}-merged"
    if not (output / "halo_package_manifest.json").is_file():
        raise FileNotFoundError(output)
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(output))
    model = AutoModelForCausalLM.from_pretrained(
        str(output), dtype=torch.bfloat16, device_map="auto")
    inputs = tokenizer("Write a Triton kernel.", return_tensors="pt").to(model.device)
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=1, do_sample=False)
    if generated.shape[-1] != inputs["input_ids"].shape[-1] + 1:
        raise RuntimeError("Merged checkpoint did not generate one token")
    return {"output": output.name, "loaded": True, "generated_tokens": 1,
            "wall_s": time.perf_counter() - started}


@app.local_entrypoint()
def main(arm: str = "audit", seed: int = 731, objective: str = "eager4",
         steps: int = 60, turns: int = 1, verify_only: bool = False) -> None:
    if arm not in {"full", "audit"} or objective not in {"eager4", "compiled2"}:
        raise ValueError("Unsupported checkpoint arm or objective")
    if seed < 0 or not 20 <= steps <= 120 or not 1 <= turns <= 8:
        raise ValueError("Unsupported checkpoint seed, steps or turns")
    if verify_only:
        sys.stdout.write("FRONTIER_PACKAGE_VALIDATED " + json.dumps(
            validate_package.remote(arm, seed, objective, steps, turns), sort_keys=True) + "\n")
        return
    source_sha = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                         cwd=ROOT, text=True).strip()
    sys.stdout.write("FRONTIER_PACKAGE_DONE " + json.dumps(
        package.remote(arm, seed, objective, steps, turns, source_sha), sort_keys=True) + "\n")
