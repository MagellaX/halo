"""Score the blind audit plans against all H200 labels without fitting or discarding draws."""

from __future__ import annotations

import hashlib
from collections import Counter
from statistics import fmean

from .modal_transfer_score import ARMS, DIGEST, ROOT, loads, read, risk, selection, study, write


def breakdown(data):
    totals = Counter()
    exact = set()
    misses = Counter()
    choice = []
    coverage = []
    for i, digest, scores, y in data:
        for key, q, target in zip(digest, scores, y, strict=True):
            totals[("tp" if target else "fp") if q else ("fn" if target else "tn")] += 1
            if q != target:
                exact.add((i, key))
                misses[i] += 1
        for j in (0, 4):
            c, vals = scores[j:j + 4], y[j:j + 4]
            choice.append(fmean(v for x, v in zip(c, vals, strict=True) if x == max(c)))
            coverage.append(any(c))
    return {"draws": sum(totals.values()), **{k: totals[k] for k in ("tp", "tn", "fp", "fn")},
            "errors": sum(misses.values()), "bad_prompts": len(misses), "distinct_errors": len(exact),
            "errors_by_prompt": dict(misses), "forced_choice": fmean(choice), "groups_with_pass": sum(coverage)}


def summarize(draws, plans, cpus, gpus):
    results = {}
    for key in ARMS:
        combined = {k: [] for k in ("cheap", "reject", "audit", "full")}
        cpu, gpu, extra = 0, 0, 0
        checked = plans[key]["check"]
        for i, rows in draws.items():
            digest = [v["digest"] for v in rows]
            scores = [cpus[i][key]["outcomes"][k]["passed"] for k in digest]
            y = [gpus[i]["outcomes"][k]["all_pass"] for k in digest]
            reject = [q and not risk(r["source"]) for q, r in zip(scores, rows, strict=True)]
            for arm, s in (("cheap", scores), ("reject", reject), ("audit", y if i in checked else scores), ("full", y)):
                combined[arm].append((i, digest, s, y))
            cpu += cpus[i][key]["elapsed"]
            gpu += gpus[i]["elapsed"]
            extra += gpus[i]["elapsed"] if i in checked else 0
        stats = {k: breakdown(v) for k, v in combined.items()}
        n = len(draws)
        by_family = {f: {k: breakdown([r for r in v if study.case(r[0])["family"] == f])
                         for k, v in combined.items()} for f in study.FAMILIES}
        base = stats["cheap"]["errors"]
        actual = stats["audit"]
        # Conditional probability of seeing as many or more errors by sampling exactly m prompts without replacement.
        distribution = [(0, 0)]
        weights = Counter(distribution)
        for i in draws:
            increment = stats["cheap"]["errors_by_prompt"].get(i, 0)
            weights.update({(n0 + 1, e + increment): count for (n0, e), count in weights.items() if n0 < len(checked)})
        possible = [(e, count) for (m, e), count in weights.items() if m == len(checked)]
        tail = sum(w for e, w in possible if e >= base - actual["errors"]) / sum(w for _, w in possible)
        uniform = {"same_count_errors": base * (1 - len(checked) / n),
                   "same_seconds_errors": base * (1 - extra / gpu),
                   "uniform_count_tail": tail}
        results[key] = {"arms": stats, "uniform": uniform, "prompts_checked": len(checked), "by_family": by_family,
                        "verifier_s": {"cpu": cpu, "full": gpu, "audit_extra": extra, "audit_total": cpu + extra},
                        "criterion": bool(actual["fn"] <= stats["cheap"]["fn"]
                                          and actual["errors"] < min(base, stats["reject"]["errors"],
                                                                     uniform["same_count_errors"],
                                                                     uniform["same_seconds_errors"]))}
    return results


def report():
    draws = loads()
    lockfile = ROOT / "selection.json"
    digest = hashlib.sha256(lockfile.read_bytes()).hexdigest()
    plan = read(lockfile)
    if plan["plans"] != selection(draws) or plan["panel"] != DIGEST:
        raise ValueError("Changed audit decisions")
    cpus = {i: read(ROOT / "cpu" / f"{i:03d}.json") for i in draws}
    gpus = {i: read(ROOT / "gpu" / f"{i:03d}.json") for i in draws}
    for i, doc in gpus.items():
        if (doc["id"] != i or doc["panel"] != DIGEST or doc["lock"] != digest or doc["device"] != "NVIDIA H200"
                or not doc["call"] or doc["elapsed"] <= 0 or set(doc["outcomes"]) != {r["digest"] for r in draws[i]}
                or any(r["n_tests"] != 3 or r["all_pass"] != (r["n_pass"] == 3) for r in doc["outcomes"].values())):
            raise ValueError("Invalid transfer labels")
    return {"panel": DIGEST, "lock": digest, "prompts": len(draws), "distinct": sum(len(g["outcomes"]) for g in gpus.values()),
            "truncated": sum(r["truncated"] for rows in draws.values() for r in rows),
            "results": summarize(draws, plan["plans"], cpus, gpus)}


if __name__ == "__main__":
    target = ROOT / "report.json"
    if not target.exists():
        write(target, report())
    else:
        import json

        if read(target) != json.loads(json.dumps(report())):
            raise ValueError("Transfer report changed")
