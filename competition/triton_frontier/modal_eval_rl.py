"""Evaluate the matched Modal RL arms on the already frozen fresh panel."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
MODEL = "merged-frontier-frontier-sft-step20-1d0d93bf3712-step20-f317e83a21df"
app = modal.App("halo-triton-frontier-modal-rl-eval")
volume = modal.Volume.from_name("halo-frontier-cloud", version=2)
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
         .entrypoint([]).add_local_dir(
             str(ROOT / "competition"), "/workspace/competition",
             # Modal passes paths relative to the mounted directory, not the process cwd.
             ignore=lambda path: bool({"results", "__pycache__"}.intersection(path.parts))
             or path.suffix not in {"", ".py"},
         ))


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, gpu="H200",
              cpu=4, memory=32768, timeout=4 * 3600)
def evaluate_arm(arm: str, seed: int, panel: str, objective: str,
                 steps: int, base_only: bool, turns: int) -> dict:
    if arm not in ({"base"} if base_only else {"full", "audit", "proxy", "targeted"}) or objective not in {"eager4", "compiled2"}:
        raise ValueError(arm)
    store = Path("/mnt/checkpoints")
    slug = (f"frontier-rl-modal-{arm}-s{seed}-60" if objective == "eager4" and steps == 60 else
            f"frontier-rl-modal-{objective}-{arm}-s{seed}-{steps}")
    if turns > 1:
        slug += f"-t{turns}"
    adapter = store / slug / "adapter" / f"checkpoint-{steps}"
    output = store / f"frontier-eval-{panel}-modal-{objective}-{arm}-s{seed}-{steps}"
    if turns > 1:
        output = Path(str(output) + f"-t{turns}")
    if not base_only and not (adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(adapter)
    command = ["python3", "-m", "competition.triton_frontier.eval_checkpoint",
               "--base", str(store / MODEL), "--output", str(output), "--panel", panel,
               "--temperature", "0.8", "--top-p", "0.95", "--benchmark-baseline",
               "compiled" if objective == "compiled2" else "eager", "--turns", str(turns)]
    if not base_only:
        command.extend(["--adapter", str(adapter), "--skip-base"])
    subprocess.run(command, cwd="/workspace", check=True)
    volume.commit()
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    return {"arm": arm, "output": str(output), "result": summary["results"]["base" if base_only else "adapter"],
            "wall_s": summary["wall_s"]}


@app.local_entrypoint()
def main(arm: str = "both", seed: int = 731, panel: str = "fresh",
         objective: str = "eager4", steps: int = 60, base_only: bool = False,
         turns: int = 1) -> None:
    if arm not in {"full", "audit", "proxy", "targeted", "both", "all"}:
        raise ValueError(arm)
    if seed < 0 or not 20 <= steps <= 120 or not 1 <= turns <= 8 or objective not in {"eager4", "compiled2"}:
        raise ValueError(seed)
    if panel not in {"fresh", "novel", "stress"}:
        raise ValueError(panel)
    selected = (("full", "audit", "proxy") if arm == "all" else
                ("full", "audit") if arm == "both" else (arm,))
    if base_only:
        selected = ("base",)
    calls = {selected_arm: evaluate_arm.spawn(selected_arm, seed, panel, objective, steps, base_only, turns)
             for selected_arm in selected}
    errors = []
    for arm, call in calls.items():
        try:
            sys.stdout.write("MODAL_RL_EVAL_DONE " + json.dumps(call.get(), sort_keys=True) + "\n")
        except Exception as exc:
            errors.append(f"{arm}: {exc!r}")
    if errors:
        raise RuntimeError("; ".join(errors))
