"""Replay nonidentical training groups on H200 and measure the corrections the trainer missed."""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter, defaultdict

import modal
import numpy as np

from competition.audited_group_math import audit_corrected_advantage, group_advantage
from competition.triton_frontier import failure_data as training
from competition.triton_frontier.coverage_report import ARMS, DEVICE, _passed, _read, _seconds, _sha
from competition.triton_frontier.failure_report import ROOT, SEEDS, _train, has_fault
from competition.triton_frontier.failure_schedule import probability
from competition.triton_frontier.modal_eval_rl import image

PANEL = "ab0e26f5ddfb0202ecb24a1a9ceebab68b8ccef67914c6f7b83d3494b626bbc9"
app = modal.App("halo-failure-replay")


def entries(seed):
    if seed not in SEEDS or training.panel_sha() != PANEL:
        raise ValueError("Unregistered training seed or panel")
    cases = {training.case(i)["name"]: i for i in range(training.COUNT)}
    order = None
    for arm in ARMS:
        doc = _read(ROOT / f"train-{arm}-{seed}.json")
        names = _train(doc, arm, seed)
        if doc["manifest"]["selection"]["panel_sha256"] != PANEL or (order is not None and names != order):
            raise ValueError(f"Changed training panel or order at {arm}-{seed}")
        order = names
        for step in doc["trace"]:
            for g in step["groups"]:
                i = cases[g["case"]]
                size = len(set(g["source_hashes"]))
                p = probability(arm, g["sources"])
                coin = int(_sha(f"triton-frontier-audit-v1:{seed}:{g['step']}:{g['group']}:{g['case']}")[:16], 16)
                if (
                    g["degenerate"] is not (size == 1)
                    or g["unique_sources"] != size
                    or g["audit_probability"] != p
                    or g["audited"] is not (coin / 2**64 < p)
                    or len(g["full"]) != 4 * int(g["audited"])
                    or (g["proxy"] is not None) != (size > 1 and arm != "full")
                ):
                    raise ValueError(f"Invalid verifier assignment at {arm}-{seed}/{g['step']}/{g['group']}")
                if size > 1:
                    yield i, g


def union(groups):
    banks = defaultdict(dict)
    for i, g in groups:
        banks[i].update(zip(g["source_hashes"], g["sources"], strict=True))
    return banks


def _check_verdicts(outcomes):
    if has_fault(outcomes.values()):
        raise ValueError("GPU fault in replay session")
    for v in outcomes.values():
        _passed(v)


@app.function(
    image=image, gpu="H200", cpu=4, memory=32768, timeout=380, max_containers=6, scaledown_window=2, retries=0
)
def replay(request):
    sys.path.insert(0, "/workspace")
    from competition.triton_gate.verifier import run_triton_verifier_many  # noqa: PLC0415
    from halo.environments.sandbox.factory import build_sandbox  # noqa: PLC0415

    i, bank = request
    case = training.case(i)
    device = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    if training.panel_sha() != PANEL or device != DEVICE or any(_sha(s) != h for h, s in bank.items()):
        raise ValueError("Replay identity mismatch")
    order = sorted(bank)
    total, outcomes = 0.0, {}
    for start in range(0, len(order), 12):
        keys = order[start : start + 12]
        rows, elapsed = run_triton_verifier_many(
            build_sandbox("local", memory_limit_mb=32768),
            submissions=[bank[k] for k in keys],
            task_py=case["task_py"],
            task_yml=json.dumps(case["task"]),
            reference_src=case["reference"],
            timeout=140,
        )
        total += _seconds(elapsed)
        outcomes.update(zip(keys, rows, strict=True))
    _check_verdicts(outcomes)
    return {
        "id": i,
        "panel": PANEL,
        "device": device,
        "outcomes": outcomes,
        "call": modal.current_function_call_id(),
        "verifier_s": total,
    }


def _path(seed, i):
    return ROOT / f"replay-{seed}" / f"{i:03d}.json"


def _record(seed, i):
    record = _read(_path(seed, i))
    outcomes, reused = record["outcomes"], record["reused_from"]
    fresh = set(outcomes).difference(reused)
    if (
        record["id"] != i
        or record["seed"] != seed
        or record["panel"] != PANEL
        or record["device"] != DEVICE
        or not record["revision"]
        or not outcomes
        or not set(reused) <= set(outcomes)
        or bool(record["call"]) != bool(fresh)
        or (not fresh and record["verifier_s"] != 0)
    ):
        raise ValueError(f"Invalid replay record at {seed}/{i}")
    if fresh:
        _seconds(record["verifier_s"])
    _check_verdicts(outcomes)
    return record


def _cache(i):
    # Only fresh, independently replayed results can be shared. Never read online
    # training verdicts as evidence, even when the trainer ran a GPU session.
    cache = {}
    for seed in SEEDS:
        if not _path(seed, i).exists():
            continue
        record = _record(seed, i)
        for h, verdict in record["outcomes"].items():
            if h in record["reused_from"]:
                continue
            _, prior = cache.setdefault(h, (seed, verdict))
            if _passed(prior) != _passed(verdict):
                raise ValueError(f"Conflicting GPU replays at {i}/{h}")
    return cache


def _metrics(i, g, outcomes):
    y = [_passed(outcomes[h]) for h in g["source_hashes"]]
    audited = g["audited"]
    if audited and (y != [v["reward"] for v in g["full"]] or y != [_passed(v["verdict"]) for v in g["full"]]):
        raise ValueError(f"Training GPU labels changed at {g['arm']}/{i}/{g['step']}")
    truth = group_advantage(y, 0.01)
    counts = {"groups": 1, "draws": len(y), "full_pass": sum(y), "mixed": int(any(truth)), "audited": int(audited)}
    expected = truth
    if g["proxy"] is not None:
        proxy = g["proxy"]
        spec, _ = training.probe(training.case(i))
        rows = proxy["results"]
        q = [r["passed"] for r in rows]
        if (
            proxy["session_ok"] is not True
            or proxy["test"] != {**spec, "rows": 4}
            or len(q) != 4
            or any(type(v) is not bool for v in q)
            or any(r["passed"] and (r["error"] or r["interpreted_launches"] <= 0) for r in rows)
            or len(set(zip(g["source_hashes"], q, strict=True))) != g["unique_sources"]
        ):
            raise ValueError(f"Invalid training probe at {i}")
        cheap = group_advantage(q, 0.01)
        if g["arm"] == "audit":
            expected = audit_corrected_advantage(cheap, truth, audited, g["audit_probability"])
        else:
            expected = cheap
        # Two different constant reward vectors both give zero relative advantage.
        changed = not np.array_equal(cheap, truth)
        counts.update(
            proxy_pass=sum(q),
            disagreements=sum(a != b for a, b in zip(q, y, strict=True)),
            false_accept=sum(a and not b for a, b in zip(q, y, strict=True)),
            false_reject=sum(b and not a for a, b in zip(q, y, strict=True)),
            disagreement_groups=int(q != y),
            changed_advantage_groups=int(changed),
            correction_groups=int(audited and changed),
            missed_groups=int(not audited and changed),
        )
    if len(g["corrected_advantage"]) != 4 or not np.allclose(g["corrected_advantage"], expected, rtol=0, atol=1e-9):
        raise ValueError(f"Recorded training advantage differs at {g['arm']}/{i}/{g['step']}")
    return counts


def summarize(seed):
    groups = list(entries(seed))
    outcomes, fresh, reused, elapsed = {}, 0, 0, 0.0
    for i, bank in union(groups).items():
        rec = _record(seed, i)
        outcomes[i] = rec["outcomes"]
        if set(outcomes[i]) != set(bank):
            raise ValueError(f"Wrong source union at {seed}/{i}")
        for origin in set(rec["reused_from"].values()):
            if origin not in SEEDS or origin == seed:
                raise ValueError("Invalid reuse origin")
            prior = _record(origin, i)
            for h, source_seed in rec["reused_from"].items():
                if source_seed == origin and (h in prior["reused_from"] or prior["outcomes"][h] != outcomes[i][h]):
                    raise ValueError(f"Invalid reused GPU label at {seed}/{i}/{h}")
        reused += len(rec["reused_from"])
        fresh += len(bank) - len(rec["reused_from"])
        elapsed += rec["verifier_s"]
    stats, families = defaultdict(Counter), defaultdict(lambda: defaultdict(Counter))
    for i, g in groups:
        counts = _metrics(i, g, outcomes[i])
        family = training.case(i)["family"]
        labels = [g["arm"]]
        if g["arm"] == "audit":
            labels.extend(["audit-inspected" if g["audited"] else "audit-skipped", f"audit-p{g['audit_probability']}"])
        for label in labels:
            stats[label].update(counts)
            families[family][label].update(counts)
    return {
        "seed": seed,
        "panel": PANEL,
        "distinct_case_source": fresh + reused,
        "fresh_case_source": fresh,
        "reused_case_source": reused,
        "verifier_s": elapsed,
        "stats": stats,
        "by_family": families,
    }


def _save(path, value):
    if path.exists():
        if _read(path) != value:
            raise ValueError(f"Refusing to replace existing evidence at {path}")
        return
    text = json.dumps(value, sort_keys=True, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _run(seed, revision):
    banks = union(entries(seed))
    (ROOT / f"replay-{seed}").mkdir(exist_ok=True)
    jobs, cached = [], {}

    def save_record(record):
        i = record["id"]
        record.update(seed=seed, revision=revision, reused_from={h: v[0] for h, v in cached[i].items()})
        if set(record["outcomes"]) != banks[i].keys() - cached[i].keys():
            raise ValueError("Wrong replayed programs")
        record["outcomes"].update({h: v[1] for h, v in cached[i].items()})
        _save(_path(seed, i), record)

    for i, bank in banks.items():
        cache = _cache(i)
        if _path(seed, i).exists():
            continue
        cached[i] = {h: cache[h] for h in bank.keys() & cache.keys()}
        needed = {h: bank[h] for h in bank.keys() - cache.keys()}
        if needed:
            jobs.append((i, needed))
        else:
            save_record({"id": i, "panel": PANEL, "device": DEVICE, "outcomes": {}, "call": None, "verifier_s": 0.0})
    if jobs:
        for record in replay.map(jobs, order_outputs=False):
            save_record(record)
    report = summarize(seed)
    _save(ROOT / f"replay-{seed}.json", report)
    sys.stdout.write(f"REPLAY {seed} {json.dumps(report['stats'], sort_keys=True)}\n")


@app.local_entrypoint()
def main(seeds: str = "841,842,843"):
    selected = [int(s) for s in seeds.split(",")]
    if len(set(selected)) != len(selected) or not set(selected) <= set(SEEDS):
        raise ValueError("Expected a comma-separated subset of 841,842,843")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for seed in selected:
        _run(seed, revision)
