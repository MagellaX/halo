"""Measure the CPU proxy against archived strict labels on broad tasks."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import modal

from competition.triton_frontier.modal_broad_transfer import (
    COMPOSITION_SELECTION,
    SELECTION,
    WITHIN_SELECTION,
    image,
    selected_tasks,
    volume,
)

app = modal.App("halo-broad-proxy-replay")


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, cpu=4,
              memory=32768, timeout=1800)
def replay(panel: str, variant: str, selection_sha: str, source_sha: str) -> dict:
    from competition.kernel_eval.upstream.kernels import extract_kernel_source  # noqa: PLC0415
    from competition.triton_gate.interpreter_proxy import run_interpreter_proxy  # noqa: PLC0415
    from halo.environments.sandbox.factory import build_sandbox  # noqa: PLC0415

    if panel not in {"external", "within", "composition"} or variant not in {"warm", "all"}:
        raise ValueError((panel, variant))
    tasks = selected_tasks(selection_sha, panel)
    source_dir = Path("/mnt/checkpoints") / f"{'broad' if panel == 'external' else panel}-transfer-{variant}-v1"
    generations = [json.loads(line) for line in (source_dir / "generations.jsonl").read_text().splitlines()
                   if line.strip()]
    verdicts = [json.loads(line) for line in (source_dir / "verdicts.jsonl").read_text().splitlines()
                if line.strip()]
    if len(generations) != len(verdicts) or len(generations) != len(tasks) * 3:
        raise RuntimeError("Strict labels and generations must be complete")
    if any((g["task_id"], g["seed"], g["prompt_sha256"]) !=
           (v["task_id"], v["seed"], v["prompt_sha256"])
           for g, v in zip(generations, verdicts, strict=True)):
        raise RuntimeError("Generation/verdict join changed")
    output = Path("/mnt/checkpoints") / f"broad-proxy-{panel}-{variant}-v2"
    output.mkdir(exist_ok=True)
    records = output / "records.jsonl"
    previous = [json.loads(line) for line in records.read_text().splitlines()
                if line.strip()] if records.exists() else []
    if any(row["task_id"] != task["task_id"]
           for row, task in zip(previous, tasks, strict=False)) or len(previous) > len(tasks):
        raise RuntimeError("Proxy replay order changed")
    sandbox = build_sandbox("local", memory_limit_mb=32768)
    with records.open("a", encoding="utf-8") as stream:
        for index, task in enumerate(tasks[len(previous):], start=len(previous)):
            directory = task["directory"]
            group = generations[index * 3:(index + 1) * 3]
            full = verdicts[index * 3:(index + 1) * 3]
            sources = [extract_kernel_source(row["completion"]) for row in group]
            try:
                probe = run_interpreter_proxy(
                    sandbox, submissions=sources,
                    task_py=(directory / "task.py").read_text(encoding="utf-8"),
                    task_yml=(directory / "task.yml").read_text(encoding="utf-8"),
                    reference_src=(directory / "reference.py").read_text(encoding="utf-8"),
                    timeout=30.0)
            except Exception as exc:
                probe = {"session_ok": False, "wall_s": None,
                         "results": [{"passed": None, "error": repr(exc)[-500:]}] * 3}
            record = {"task_id": task["task_id"], "label": task["label"],
                      "seeds": [row["seed"] for row in group],
                      "proxy": probe,
                      "strict": [{"status": row["status"],
                                  "all_pass": row["verdict"].get("all_pass")
                                  if row["status"] == "scored" else None,
                                  "geom_speedup": row["verdict"].get("geom_speedup")
                                  if row["status"] == "scored" else None,
                                  "verifier_s": row.get("verifier_s")}
                                 for row in full]}
            stream.write(json.dumps(record, sort_keys=True) + "\n")
            stream.flush()
            previous.append(record)
            volume.commit()
    sessions = [row["proxy"] for row in previous]
    matched = [(p, f) for row in previous
               for p, f in zip(row["proxy"]["results"], row["strict"], strict=True)
               if row["proxy"]["session_ok"] and p["passed"] is not None
               and f["all_pass"] is not None]
    summary = {"panel": panel, "variant": variant, "source_sha": source_sha,
               "selection_sha256": selection_sha, "tasks": len(previous),
               "samples": len(generations),
               "sessions_ok": sum(row["session_ok"] for row in sessions),
               "proxy_wall_s": sum(row["wall_s"] or 0 for row in sessions),
               "strict_verifier_s": sum(row.get("verifier_s") or 0 for item in previous
                                        for row in item["strict"]),
               "comparable_samples": len(matched),
               "correctness_agreement": sum(p["passed"] == f["all_pass"] for p, f in matched),
               "proxy_pass_full_fail": sum(p["passed"] and not f["all_pass"] for p, f in matched)}
    (output / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n",
                                         encoding="utf-8")
    volume.commit()
    return summary


@app.local_entrypoint()
def main(panel: str = "composition", variant: str = "warm") -> None:
    if panel not in {"external", "within", "composition"}:
        raise ValueError(panel)
    selection_file = {"external": SELECTION, "within": WITHIN_SELECTION,
                      "composition": COMPOSITION_SELECTION}[panel]
    selection_sha = hashlib.sha256(selection_file.read_bytes()).hexdigest()
    source_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    sys.stdout.write("BROAD_PROXY " + json.dumps(
        replay.remote(panel, variant, selection_sha, source_sha), sort_keys=True) + "\n")
