"""Cloud-only H200 evaluation against paired semantic edits, with immutable run folders."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import modal

from competition.triton_frontier.modal_eval_rl import MODEL, image, volume
from competition.triton_frontier.modal_validate_public_eval import ORIGINAL, SLUG

app = modal.App("halo-paired-transfer")
SEED = 638973155
MODELS = {"original": ORIGINAL, "warm": MODEL, "merged": SLUG + "-merged"}
ADAPTERS = {f"{arm}-{seed}": f"frontier-rl-modal-compiled2-{arm}-s{seed}-60/adapter/checkpoint-60"
            for seed in (731, 732, 733) for arm in ("full", "audit", "proxy")}
STORE = Path("/mnt/checkpoints")


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, gpu="H200", cpu=4,
              memory=32768, timeout=3600, max_containers=9, retries=0)
def run_arm(variant: str, seed: int, attempt: int, revision: str) -> dict:
    if variant not in MODELS and variant not in ADAPTERS:
        raise ValueError(variant)
    stamp = f"contrast-{seed}-{variant}-r{attempt}"
    root = STORE / stamp
    root.mkdir(exist_ok=False)
    output = root / "eval"
    model = STORE / MODELS.get(variant, MODEL)
    if not (model / "config.json").is_file():
        raise FileNotFoundError(model)
    common = ["--panel", "contrast", "--panel-seed", str(seed), "--turns", "1",
              "--benchmark-baseline", "compiled", "--output", str(output)]
    if variant in MODELS:
        command = ["python3", "-u", "-m", "competition.triton_frontier.eval_public",
                   "--model", str(model), *common]
        label = "base"
    else:
        adapter = STORE / ADAPTERS[variant]
        if not (adapter / "adapter_config.json").is_file():
            raise FileNotFoundError(adapter)
        command = ["python3", "-u", "-m", "competition.triton_frontier.eval_checkpoint",
                   "--base", str(model), "--adapter", str(adapter), "--skip-base", *common]
        label = "adapter"
    started = time.monotonic()
    device = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    record = {"variant": variant, "seed": seed, "attempt": attempt, "code_revision": revision,
              "device": device, "command": command, "call_id": modal.current_function_call_id()}
    (root / "job.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    sys.stdout.write("TRANSFER_START " + json.dumps(record) + "\n")
    sys.stdout.flush()
    try:
        with (
            (root / "events.log").open("x", encoding="utf-8") as log,
            subprocess.Popen(command, cwd="/workspace", stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True) as child,
        ):
            assert child.stdout is not None
            for line in child.stdout:
                log.write(line)
                if line.startswith(("FRONTIER_EVAL_CASE ", "HALO_KERNEL_EVAL ", "TRITON_SFT_TEACHER ")):
                    log.flush()
                if line.startswith("TRITON_SFT_TEACHER "):
                    teacher = json.loads(line.split(" ", 1)[1])
                    if teacher["case"] not in {"pair_00_control", "pair_15_changed"}:
                        continue
                if line.startswith("FRONTIER_EVAL_CASE "):
                    item = json.loads(line.split(" ", 1)[1])
                    if item["seed"] != 733:
                        continue
                if line.startswith(("TRITON_SFT_TEACHER ", "FRONTIER_EVAL_CASE ", "HALO_KERNEL_EVAL ")):
                    sys.stdout.write(variant + " " + line)
                    sys.stdout.flush()
            code = child.wait()
        if code:
            tail = (root / "events.log").read_text(encoding="utf-8")[-1400:]
            raise RuntimeError(f"{variant} failed with {code}: {tail}")
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        result = summary["results"][label]["contrast"]["total"]
        if result["draw_pairs"] != 48 or summary["panel_seed"] != seed:
            raise ValueError("Incomplete contrast run")
        return {"variant": variant, "path": stamp, "panel_sha256": summary["panel_sha256"],
                "elapsed": time.monotonic() - started, "counts": result}
    finally:
        volume.commit()


@app.local_entrypoint()
def main(variants: str = "original,warm,merged", seed: int = SEED, attempt: int = 1) -> None:
    names = variants.split(",")
    if len(set(names)) != len(names) or not set(names) <= (set(MODELS) | set(ADAPTERS)):
        raise ValueError("Unknown or duplicate variant")
    if not 0 <= seed < 2**31 or attempt < 1:
        raise ValueError("Invalid run identifier")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    calls = {name: run_arm.spawn(name, seed, attempt, revision) for name in names}
    sys.stdout.write("TRANSFER_CALLS " + json.dumps({k: c.object_id for k, c in calls.items()}) + "\n")
    sys.stdout.flush()
    errors = []
    for name, call in calls.items():
        try:
            sys.stdout.write("TRANSFER_DONE " + json.dumps(call.get(), sort_keys=True) + "\n")
            sys.stdout.flush()
        except Exception as exc:
            errors.append(f"{name}: {exc!r}")
    if errors:
        raise RuntimeError("\n".join(errors))
