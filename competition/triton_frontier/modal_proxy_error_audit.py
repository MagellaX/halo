"""Fully verify every unaudited rollout that the interpreter could not score."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
app = modal.App("halo-triton-proxy-error-audit")
volume = modal.Volume.from_name("halo-frontier-cloud", version=2)
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
         .entrypoint([]).add_local_dir(
             str(ROOT / "competition"), "/workspace/competition",
             ignore=lambda path: (path.is_dir() and path.name in {"results", "__pycache__"})
             or (path.is_file() and path.suffix != ".py"),
         ))


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, gpu="H200",
              cpu=4, memory=32768, timeout=1200)
def audit_errors(seed: int) -> dict:
    from competition.triton_frontier.panel import build_panel  # noqa: PLC0415
    from competition.triton_gate.verifier import run_triton_verifier  # noqa: PLC0415
    from halo.environments.sandbox.factory import build_sandbox  # noqa: PLC0415

    store = Path("/mnt/checkpoints")
    slug = f"frontier-rl-modal-audit-s{seed}-60"
    trace = store / slug / "trace.jsonl"
    panel_root = Path("/tmp/frontier-proxy-error-panel")
    build_panel(panel_root)
    sandbox = build_sandbox("local", memory_limit_mb=32768)
    rows = []
    for line in trace.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        for group in record["groups"]:
            proxy = group["proxy"]
            if proxy is None or group["audited"]:
                continue
            directory = panel_root / group["case"]
            for index, item in enumerate(proxy["results"]):
                if item["error"] is None:
                    continue
                source = group["sources"][index]
                digest = hashlib.sha256(source.encode()).hexdigest()
                if digest != group["source_hashes"][index]:
                    raise ValueError("Rollout source hash mismatch")
                verdict, verifier_s = run_triton_verifier(
                    sandbox, submission=source,
                    task_py=(directory / "task.py").read_text(encoding="utf-8"),
                    task_yml=(directory / "task.yml").read_text(encoding="utf-8"),
                    reference_src=(directory / "reference.py").read_text(encoding="utf-8"),
                    timeout=120.0,
                )
                rows.append({"step": record["step"], "case": group["case"],
                             "index": index, "source_sha256": digest,
                             "proxy_error": item["error"],
                             "full_all_pass": bool(verdict.get("all_pass")),
                             "full_verdict": verdict, "full_verifier_s": verifier_s})
                sys.stdout.write("FRONTIER_PROXY_ERROR_AUDIT " + json.dumps({
                    "step": record["step"], "case": group["case"],
                    "index": index, "full_all_pass": bool(verdict.get("all_pass"))}) + "\n")
                sys.stdout.flush()
    result = {"checked": len(rows), "false_negative_count": sum(
        row["full_all_pass"] for row in rows), "seed": seed, "rows": rows}
    output = store / slug / "proxy-error-audit.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    volume.commit()
    return {"checked": result["checked"], "false_negative_count": result["false_negative_count"]}


@app.local_entrypoint()
def main(seed: int = 731) -> None:
    if seed < 0:
        raise ValueError(seed)
    sys.stdout.write(json.dumps(audit_errors.remote(seed), sort_keys=True) + "\n")
