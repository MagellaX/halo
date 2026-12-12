"""Replay unseen case/source pairs for both allocation arms on the same H200 verifier."""

from __future__ import annotations

import json
import subprocess
import sys

import modal

from competition.triton_frontier import modal_failure_replay as verifier
from competition.triton_frontier.allocation_report import ARMS, ROOT
from competition.triton_frontier.allocation_signal import cached_labels, diagnose, entries, parse_seeds, record_path
from competition.triton_frontier.coverage_report import DEVICE

app = modal.App("halo-allocation-replay").include(verifier.app)


def run_seed(seed, revision):
    banks = verifier.union(entries(seed))
    (ROOT / f"replay-{seed}").mkdir(exist_ok=True)
    jobs, cached = [], {}

    def save_record(record):
        i = record["id"]
        if set(record["outcomes"]) != banks[i].keys() - cached[i].keys():
            raise ValueError(f"Wrong replayed programs at {seed}/{i}")
        record.update(seed=seed, revision=revision, reused_from={h: v[0] for h, v in cached[i].items()})
        record["outcomes"].update({h: v[1] for h, v in cached[i].items()})
        verifier._save(record_path(seed, i), record)

    for i, bank in banks.items():
        if record_path(seed, i).exists():
            continue
        cache = cached_labels(seed, i)
        cached[i] = {h: cache[h] for h in bank.keys() & cache.keys()}
        needed = {h: bank[h] for h in bank.keys() - cache.keys()}
        if needed:
            jobs.append((i, needed))
        else:
            save_record(
                {
                    "id": i,
                    "panel": verifier.PANEL,
                    "device": DEVICE,
                    "outcomes": {},
                    "call": None,
                    "verifier_s": 0.0,
                }
            )
    if jobs:
        for record in verifier.replay.map(jobs, order_outputs=False):
            save_record(record)
    report = diagnose([seed])
    verifier._save(ROOT / f"replay-{seed}.json", report)
    summary = {arm: report["stats"][arm] for arm in ARMS}
    sys.stdout.write(f"REPLAY {seed} {json.dumps(summary, sort_keys=True)}\n")


@app.local_entrypoint()
def main(seeds: str = "841,842,843"):
    selected = parse_seeds(seeds)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for seed in selected:
        run_seed(seed, revision)
