"""After training, measure the GPU labels that the cheap and selective trainers could not see."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import modal

from competition.triton_frontier import coverage_data as training
from competition.triton_frontier.modal_eval_rl import image

ROOT = Path(__file__).resolve().parent / "results/coverage-v1"
app = modal.App("halo-coverage-missed-errors")


def read(path):
    return json.loads(path.read_bytes())


def entries():
    cases = {training.panel.case(i)["name"]: i for i in training.MIXED}
    for seed in (831, 832, 833):
        for arm in ("full", "proxy", "audit"):
            doc = read(ROOT / f"train-{arm}-{seed}.json")
            if len(doc["trace"]) != 24 or doc["manifest"]["arm"] != arm or doc["manifest"]["seed"] != seed:
                raise ValueError("Incomplete experiment")
            for step in doc["trace"]:
                for group in step["groups"]:
                    if group["degenerate"]:
                        continue
                    yield arm, seed, cases[group["case"]], group


def union():
    banks = defaultdict(dict)
    for _arm, _seed, i, g in entries():
        for h, s in zip(g["source_hashes"], g["sources"], strict=True):
            if hashlib.sha256(s.encode()).hexdigest() != h:
                raise ValueError("Invalid source")
            banks[i][h] = s
    return banks


@app.function(image=image, gpu="H200", cpu=4, memory=32768, timeout=380,
              max_containers=6, scaledown_window=2, retries=0)
def replay(request):
    sys.path.insert(0, "/workspace")
    from competition.triton_gate.verifier import run_triton_verifier_many  # noqa: PLC0415
    from halo.environments.sandbox.factory import build_sandbox  # noqa: PLC0415

    i, bank, rev = request
    case = training.panel.case(i)
    device = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    if training.panel.panel_sha() != training.PANEL or device != "NVIDIA H200":
        raise ValueError("Wrong panel or device")
    order = sorted(bank)
    total, results = 0.0, {}
    for start in range(0, len(order), 12):
        keys = order[start:start + 12]
        rows, elapsed = run_triton_verifier_many(
            build_sandbox("local", memory_limit_mb=32768), submissions=[bank[k] for k in keys],
            task_py=training.panel.TASK, task_yml=json.dumps({**case["task"], "benchmarks": []}),
            reference_src=case["reference"], timeout=140,
        )
        if any(v["n_tests"] != 3 or (v["n_pass"] == 3) != v["all_pass"] or "out of memory" in str(v).lower()
               or "cuda error" in str(v).lower() for v in rows):
            raise RuntimeError(f"Invalid session {i}")
        total += elapsed
        results.update(dict(zip(keys, rows, strict=True)))
    return {"id": i, "revision": rev, "panel": training.PANEL, "device": device, "outcomes": results,
            "call": modal.current_function_call_id(), "verifier_s": total}


def summarize():
    stats = defaultdict(Counter)
    folder = ROOT / "replay"
    for i, bank in union().items():
        rec = read(folder / f"{i:03d}.json")
        if (rec["id"] != i or rec["panel"] != training.PANEL or rec["device"] != "NVIDIA H200"
                or set(bank) != set(rec["outcomes"])):
            raise ValueError("Inconsistent archive")
    for arm, seed, i, g in entries():
        bank = read(folder / f"{i:03d}.json")["outcomes"]
        y = [bank[h]["all_pass"] and bank[h]["triton_launches"] > 0 for h in g["source_hashes"]]
        q = [s["passed"] for s in g["proxy"]["results"]] if g["proxy"] else y
        if g["audited"] and y != [bool(v["reward"]) for v in g["full"]]:
            raise ValueError("Training GPU labels changed on independent replay")
        for label in (arm, f"{arm}-{seed}", f"{arm}-p{g['audit_probability']}"):
            counts = stats[label]
            counts["groups"] += 1
            counts["draws"] += len(y)
            counts["full_pass"] += sum(y)
            counts["mixed"] += int(len(set(y)) > 1)
            counts["audited"] += int(g["audited"])
            counts["disagreements"] += sum(u != v for u, v in zip(y, q, strict=True))
            counts["false_accept"] += sum(v and not u for u, v in zip(y, q, strict=True))
            counts["false_reject"] += sum(u and not v for u, v in zip(y, q, strict=True))
            counts["missed_groups"] += int(q != y and not g["audited"])
            counts["correction_groups"] += int(q != y and g["audited"])
    return {"stats": stats, "distinct_case_source": sum(len(b) for b in union().values())}


@app.local_entrypoint()
def main():
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    folder = ROOT / "replay"
    folder.mkdir(exist_ok=True)
    jobs = [(i, bank, rev) for i, bank in union().items() if not (folder / f"{i:03d}.json").exists()]
    for record in replay.map(jobs, order_outputs=False):
        with (folder / f"{record['id']:03d}.json").open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
    with (ROOT / "replay.json").open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(summarize(), sort_keys=True, indent=2) + "\n")
