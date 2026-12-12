"""Post-training diagnostics from the saved files. No checkpoint or provider access."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict

from . import coverage_report as report


def crosscheck(root=report.ROOT):
    seeds = [831, 832, 833]
    summary = report.build_report(root, seeds)
    if summary != report._read(root / "report-831-832-833.json"):
        raise ValueError("Transfer report differs from the archived draws and verdicts")
    names = {report.training.panel.case(i)["name"]: i for i in report.training.MIXED}
    seen, compared = defaultdict(set), defaultdict(Counter)
    records, order = {}, {}
    gradient_families = defaultdict(Counter)
    training_cases = set()
    for seed in seeds:
        for arm in report.ARMS:
            key = f"{arm}-{seed}"
            run = report._read(root / f"train-{key}.json")
            norms = {r["step"]: r["grad_norm"] for r in run["history"] if r.get("grad_norm") is not None}
            order[key] = []
            for row in run["trace"]:
                g = row["groups"][0]
                training_cases.add(g["case"])
                if (norms[row["step"] + 1] > 0) != any(g["corrected_advantage"]):
                    raise ValueError(f"Gradient mismatch at {key}/{row['step']}")
                if any(g["corrected_advantage"]):
                    gradient_families[arm][g["case"].rsplit("-", 1)[0]] += 1
                order[key].append(g["source_hashes"])
                if g["degenerate"]:
                    continue
                i = names[g["case"]]
                if i not in records:
                    doc = report._read(root / "replay" / f"{i:03d}.json")
                    if (doc["id"] != i or doc["device"] != report.DEVICE or not doc["call"]
                            or doc["panel"] != report.training.PANEL):
                        raise ValueError(f"Invalid GPU replay for {i}")
                    records[i] = doc["outcomes"]
                hashes = g["source_hashes"]
                seen["replayed"].update((i, h) for h in hashes)
                truth = [report._passed(records[i][h]) for h in hashes]
                if g["audited"] and truth != [bool(r["reward"]) for r in g["full"]]:
                    raise ValueError(f"Unstable label at {key}/{i}")
                # The full arm never ran a proxy. Do not count those outputs as agreement.
                if g["proxy"] is None:
                    continue
                cheap = [r["passed"] for r in g["proxy"]["results"]]
                for subset in (arm, "all_compared", "inspected" if g["audited"] else "skipped"):
                    seen[subset].update((i, h) for h in hashes)
                    compared[subset].update(
                        groups=1, draws=len(hashes), different_groups=int(truth != cheap),
                        false_accept=sum(q > y for q, y in zip(cheap, truth, strict=True)),
                        false_reject=sum(q < y for q, y in zip(cheap, truth, strict=True)),
                    )
    if {(i, h) for i, r in records.items() for h in r} != seen["replayed"]:
        raise ValueError("Unexpected source in replay")
    for key in compared:
        compared[key]["distinct_case_source"] = len(seen[key])
    matches = {}
    for arm in ("full", "proxy"):
        paired = [(order[f"audit-{s}"], order[f"{arm}-{s}"]) for s in seeds]
        matches[arm] = {
            "same_first_group_seeds": sum(a[0] == b[0] for a, b in paired),
            "same_ordered_groups": sum(i == j for a, b in paired for i, j in zip(a, b, strict=True)),
            "same_first_multiset_seeds": sum(sorted(a[0]) == sorted(b[0]) for a, b in paired),
            "same_multisets": sum(sorted(i) == sorted(j) for a, b in paired for i, j in zip(a, b, strict=True)),
        }
    repeated, faults = {}, []
    for seed in seeds:
        for i in range(report.panel.COUNT):
            record = report._read(root / f"verify-{seed}" / f"{i:03d}.json")
            if record.get("faulted_batch"):
                faults.append([seed, i])
            for h, verdict in record["outcomes"].items():
                passed = report._passed(verdict)
                if repeated.setdefault((i, h), passed) != passed:
                    raise ValueError(f"Inconsistent external or fused grade at {i}/{h}")
    return {
        "compared": dict(compared), "training_replay_pairs": len(seen["replayed"]),
        "training_cases": len(training_cases), "nonzero_gradient_families": dict(gradient_families),
        "matched_to_audit": matches, "distinct_eval_pairs": len(repeated), "fault_retries": faults,
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(crosscheck(), indent=2, sort_keys=True) + "\n")
