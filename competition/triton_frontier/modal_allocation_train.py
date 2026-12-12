"""One online GRPO arm per app, with the paired Halo/SGLang image and independent metering."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import modal

from competition.triton_frontier.modal_paired_rl import MODEL, image, train_arm, volume

app = modal.App("halo-allocation-comparison")
STEPS = 24
ROOT = Path(__file__).resolve().parent / "results/allocation-v1"


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, gpu="H200:2", cpu=12, memory=65536,
              timeout=2200, retries=0, scaledown_window=2)
def train(arm, seed, rev):
    sys.path.insert(0, "/workspace")
    from competition.triton_frontier.verify_checkpoint import verify  # noqa: PLC0415

    hardware = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                       text=True).strip().splitlines()
    if hardware != ["NVIDIA H200"] * 2:
        raise RuntimeError(hardware)
    store = Path("/mnt/checkpoints")
    if verify(store / MODEL)["total_weight_bytes"] != 8044982000:
        raise ValueError("Mismatched warm start")
    result = train_arm.local(arm, seed, rev, "allocation", STEPS, 1)
    path = Path(result["checkpoint"])
    root = path.parents[1]
    adapter = path / "adapter_model.safetensors"
    state = json.loads((path / "trainer_state.json").read_bytes())
    if not adapter.is_file() or state["global_step"] != STEPS:
        raise RuntimeError("Incomplete optimizer run")
    snapshots = {}
    for step in (12, STEPS):
        folder = root / "adapter" / f"checkpoint-{step}"
        if json.loads((folder / "trainer_state.json").read_bytes())["global_step"] != step:
            raise RuntimeError("Wrong saved step")
        files = {p.name: p.stat().st_size for p in folder.iterdir() if p.is_file()}
        digest = hashlib.sha256((folder / "adapter_model.safetensors").read_bytes()).hexdigest()
        snapshots[str(step)] = {"path": str(folder), "files": files, "sha256": digest}
    if snapshots["12"]["sha256"] == snapshots["24"]["sha256"]:
        raise RuntimeError("No parameter movement after step 12")
    volume.commit()
    return {"snapshots": snapshots, "call": modal.current_function_call_id(), "revision": rev, "result": result, "hardware": hardware,
            "weights_sha256": hashlib.sha256(adapter.read_bytes()).hexdigest(),
            "manifest": json.loads((root / "run_manifest.json").read_bytes()), "history": state["log_history"],
            "trace": [json.loads(row) for row in (root / "trace.jsonl").read_text().splitlines()]}


@app.local_entrypoint()
def main(arm: str, seed: int = 841):
    if arm not in ("center", "uniform") or seed not in (841, 842, 843):
        raise ValueError("Unregistered arm")
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    ROOT.mkdir(exist_ok=True, parents=True)
    dest = ROOT / f"train-{arm}-{seed}.json"
    if dest.exists():
        raise FileExistsError(dest)
    run = train.remote(arm, seed, rev)
    with dest.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(run, allow_nan=False, sort_keys=True) + "\n")
    sys.stdout.write(f"COMPLETE {arm} {seed} steps={len(run['trace'])} {run['weights_sha256']}\n")
