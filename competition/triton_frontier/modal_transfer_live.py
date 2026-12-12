"""Execute one isolated selective pass without access to any previous label or plan."""

from __future__ import annotations

import hashlib
import subprocess
import sys
import time

import modal

from competition.triton_frontier.modal_transfer_score import ROOT, image, loads, score, selection, write

app = modal.App("halo-gap-live")
LIVE = ROOT / "live"


@app.function(image=image, cpu=4, memory=16384, timeout=160, max_containers=12, retries=0)
def cheap(request):
    return score(request, False, arms=("stress",))


@app.function(image=image, gpu="H200", cpu=4, memory=32768, timeout=130, max_containers=8, retries=0)
def audit(request):
    return score(request, True)


@app.local_entrypoint()
def main():
    started = time.monotonic()
    draws = loads()
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    LIVE.mkdir(exist_ok=False)
    probes = {}
    for doc in cheap.map([(i, rows, rev, None) for i, rows in draws.items()], order_outputs=False):
        probes[doc["id"]] = doc
        if len(probes) % 24 == 0:
            sys.stdout.write(f"CPU {len(probes)}\n")
            sys.stdout.flush()
    plan = selection(draws, records=probes, arms=("stress",))["stress"]
    write(LIVE / "probes.json", probes)
    write(LIVE / "plan.json", plan)
    lock = hashlib.sha256((LIVE / "plan.json").read_bytes()).hexdigest()
    jobs = [(i, draws[i], rev, lock) for i in plan["check"]]
    if len(jobs) > 24:
        raise RuntimeError("Over audit budget")
    cpu_done = time.monotonic()
    checked = {}
    for doc in audit.map(jobs, order_outputs=False):
        checked[doc["id"]] = doc
    if set(checked) != set(plan["check"]):
        raise ValueError("Missing audit")
    write(LIVE / "checks.json", checked)
    verdicts = {i: [checked[i]["outcomes"][s["digest"]]["all_pass"] if i in checked
                    else probes[i]["stress"]["outcomes"][s["digest"]]["passed"] for s in rows]
                for i, rows in draws.items()}
    write(LIVE / "verdicts.json", {"answers": verdicts, "elapsed_s": time.monotonic() - started,
                                   "cpu_stage_s": cpu_done - started, "revision": rev, "lock": lock})
    sys.stdout.write(f"Complete {len(probes)} CPU, {len(checked)} GPU\n")
