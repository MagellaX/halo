"""Screen before collecting independent CUDA labels. Do not expose the checkpoint to candidates."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys

import modal

from competition.triton_frontier import gap_transfer as study
from competition.triton_frontier.gap_repair import repair, softmax
from competition.triton_frontier.modal_eval_rl import MODEL, image
from competition.triton_frontier.modal_gap_stress import probe
from competition.triton_frontier.modal_gap_transfer import DIGEST, ROOT, write

app = modal.App("halo-gap-blind")
ARMS = ("prefix", "stress")


def read(path):
    return json.loads(path.read_bytes())


def loads():
    if study.panel_sha() != DIGEST:
        raise ValueError("Study changed")
    draws = {}
    for s in range(study.SHARDS):
        part = read(ROOT / f"draw-{s}.json")
        if (part["panel"] != DIGEST or part["device"] != "NVIDIA H200" or part["model"] != MODEL
                or part["shard"] != s or not part["call"]):
            raise ValueError("Wrong draw")
        for j, row in enumerate(part["records"]):
            i = j * study.SHARDS + s
            if (i != row["id"] or row["prompt_sha256"] != study.case(i)["prompt_sha256"]
                    or len(row["siblings"]) != 8 or any(study._sha(v["source"]) != v["digest"] for v in row["siblings"])):
                raise ValueError("Sample mismatch")
            draws[i] = row["siblings"]
    if set(draws) != set(range(study.COUNT)):
        raise ValueError("Missing draws")
    return draws


def risk(src):
    return bool(repair(src) or softmax(src) or ("tl.sum" in src and "tl.where" not in src))


def selection(draws, *, records=None, arms=ARMS):
    plans = {}
    for key in arms:
        counts = {}
        for i, rows in draws.items():
            doc = records[i] if records is not None else read(ROOT / "cpu" / f"{i:03d}.json")
            if (doc["id"] != i or doc["panel"] != DIGEST or not doc["call"] or doc["device"] != "CPU"
                    or doc[key]["elapsed"] <= 0 or set(doc[key]["outcomes"]) != {r["digest"] for r in rows}):
                raise ValueError("Bad probe archive")
            values = doc[key]["outcomes"]
            counts[i] = sum(values[r["digest"]]["passed"] and risk(r["source"]) for r in rows)
        order = sorted(counts, key=lambda i: (-counts[i], study._sha(f"transfer-v1/{i}")))
        plans[key] = {"counts": {str(i): n for i, n in counts.items()}, "check": [i for i in order if counts[i]][:24]}
    return plans


def score(request, cuda, arms=ARMS):
    sys.path.insert(0, "/workspace")
    from competition.triton_gate.interpreter_proxy import run_interpreter_proxy  # noqa: PLC0415
    from competition.triton_gate.verifier import run_triton_verifier_many  # noqa: PLC0415
    from halo.environments.sandbox.factory import build_sandbox  # noqa: PLC0415

    i, rows, rev, lock = request
    item = study.case(i)
    if study.panel_sha() != DIGEST or any(study._sha(r["source"]) != r["digest"] for r in rows):
        raise ValueError("Invalid payload")
    result = {"id": i, "revision": rev, "panel": DIGEST, "device": "CPU", "call": modal.current_function_call_id()}
    bank = {r["digest"]: r["source"] for r in rows}
    order = sorted(bank)
    sandbox = build_sandbox("local", memory_limit_mb=32768 if cuda else 16384)
    args = {"submissions": [bank[d] for d in order], "task_py": study.TASK, "timeout": 100}
    if cuda:
        device = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
        if device != "NVIDIA H200" or not lock:
            raise ValueError("Device or lock mismatch")
        outcomes, elapsed = run_triton_verifier_many(sandbox, **args, reference_src=item["reference"],
                                                     task_yml=json.dumps(item["task"]))
        if any(v["n_tests"] != 3 or v["all_pass"] != (v["n_pass"] == 3)
               or "out of memory" in str(v).lower() for v in outcomes):
            issue = [(v["n_tests"], str(v.get("error"))[-420:]) for v in outcomes]
            raise ValueError(f"Invalid GPU session {i} {issue[:1]}")
        result.update(device=device, lock=lock, elapsed=elapsed, outcomes=dict(zip(order, outcomes, strict=True)))
    else:
        spec, stress = probe(item)
        for name in arms[::1 if i % 2 == 0 else -1]:
            task, ref = item["task"], item["reference"]
            if name == "stress":
                task, ref = {**task, "tests": [spec]}, stress
            proxy = run_interpreter_proxy(sandbox, **args, reference_src=ref, task_yml=json.dumps(task), detailed=True)
            test = spec if name == "stress" else item["task"]["tests"][1]
            if (not proxy["session_ok"] or proxy["test"] != {**test, "rows": 4}
                    or any(type(v["passed"]) is not bool or (v["passed"] and (v["error"] or not v["interpreted_launches"]))
                           for v in proxy["results"])):
                raise ValueError("Invalid interpreter run")
            result[name] = {"outcomes": dict(zip(order, proxy["results"], strict=True)), "test": proxy["test"],
                            "elapsed": proxy["wall_s"]}
    return result


@app.function(image=image, cpu=4, memory=16384, timeout=240, max_containers=12, retries=0)
def cpu(request):
    return score(request, False)


@app.function(image=image, gpu="H200", cpu=4, memory=32768, timeout=130, max_containers=8, retries=0)
def gpu(request):
    return score(request, True)


@app.local_entrypoint()
def main(cuda: bool = False):
    draws = loads()
    target = ROOT / ("gpu" if cuda else "cpu")
    target.mkdir(exist_ok=True)
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    lockfile = ROOT / "selection.json"
    lock = None
    if cuda:
        if read(lockfile)["plans"] != selection(draws):
            raise ValueError("Changed selection rule")
        lock = hashlib.sha256(lockfile.read_bytes()).hexdigest()
    jobs = [(i, rows, rev, lock) for i, rows in draws.items() if not (target / f"{i:03d}.json").exists()]
    for n, row in enumerate((gpu if cuda else cpu).map(jobs, order_outputs=False), 1):
        write(target / f"{row['id']:03d}.json", row)
        if n % 12 == 0 or n == len(jobs):
            sys.stdout.write(f"TRANSFER {n}/{len(jobs)}\n")
            sys.stdout.flush()
    if not cuda and not lockfile.exists():
        write(lockfile, {"plans": selection(draws), "panel": DIGEST, "revision": rev})
