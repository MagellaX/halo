"""On the same inputs, does a wrong kernel implement the paired task instead?

This is a post-hoc diagnostic. Only completed numerical failures are eligible.
No outcome replaces a primary result. Read generated code as text only here.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict

from .analyze_contrast import PANEL_SEED, PANEL_SHA, ROOT, analyze
from .analyze_fresh_eval import load_rows

ARCHIVE = ROOT / f"countertest-{PANEL_SEED}.json"


def numeric(v):
    return (v["n_tests"] == 3 and v["triton_launches"] >= 3 and not v["error"]
            and not v["test_errors"] and not v["all_pass"] and 0 <= v["n_pass"] < 3)


def plan(root=ROOT):
    # Revalidate the full primary archive before selecting any output.
    comparison = analyze(root)
    requests = defaultdict(dict)
    draws = []
    for name, run in comparison["runs"].items():
        folder = root / f"contrast-{PANEL_SEED}-{name}-r1"
        label = "adapter" if "-" in name else "base"
        rows = load_rows(folder / f"{label}.jsonl")
        for (case, seed), r in sorted(rows.items()):
            pair, side = case.rsplit("_", 1)
            opposite = f"{pair}_" + ("changed" if side == "control" else "control")
            peer = rows[opposite, seed]
            v = r["verdict"]
            digest = r["source_sha256"]
            if numeric(v):
                requests[opposite][digest] = r["source"]
            draws.append({"run": name, "case": case, "seed": seed, "family": r["family"], "side": side,
                          "target": opposite, "digest": digest, "own_pass": v["all_pass"], "numeric": numeric(v),
                          "peer_pass": peer["verdict"]["all_pass"], "same_source": peer["source_sha256"] == digest})
        if sum(row["run"] == name for row in draws) != 2 * run["counts"]["draw_pairs"]:
            raise ValueError("Primary draw count changed")
    return dict(requests), draws


def request_digest(requests):
    payload = json.dumps(requests, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def index(requests, archive):
    if archive["panel_sha256"] != PANEL_SHA or archive["request_sha256"] != request_digest(requests):
        raise ValueError("Inputs changed")
    calls = archive["calls"]
    if (len({x["call_id"] for x in calls}) != len(calls)
            or {x["target"] for x in calls} != set(requests) or len(calls) != len(requests)):
        raise ValueError("Missing or duplicate calls")
    verified = {}
    for x in calls:
        target = x["target"]
        outcomes = x["outcomes"]
        if (x["device"] != "NVIDIA H200" or x["panel_sha256"] != PANEL_SHA or x["elapsed_s"] <= 0
                or set(outcomes) != set(requests[target])):
            raise ValueError("Mismatched countertest")
        for digest, v in outcomes.items():
            if (v["n_tests"] != 3 or v["gate"] != "triton-v2-cudagraph" or v["benchmark_baseline"] != "eager"
                    or v["triton_launches"] < 3 or v["error"] or v["test_errors"]
                    or not 0 <= v["n_pass"] <= 3 or v["all_pass"] != (v["n_pass"] == 3)):
                raise ValueError("Incomplete numerical countertest")
            verified[target, digest] = v["all_pass"]
    return verified


def summarize(requests, draws, archive):
    verified = index(requests, archive)
    result = {"unique_task_source_checks": len(verified), "by_run": {}, "by_policy": {}, "by_family": {}}
    for row in draws:
        paired_pass = row["numeric"] and verified[row["target"], row["digest"]]
        counts = Counter(draws=1, failed=int(not row["own_pass"]), numeric_failure=int(row["numeric"]),
                         other_task_passed=int(paired_pass), same_source_as_peer=int(paired_pass and row["same_source"]),
                         other_task_passed_and_peer_correct=int(paired_pass and row["peer_pass"]))
        name, side = row["run"], row["side"]
        for section, key in (("by_run", name), ("by_policy", name.split("-")[0]),
                             ("by_family", name + "/" + row["family"])):
            result[section].setdefault(key, {}).setdefault(side, Counter()).update(counts)
    result["scope"] = ("Exploratory. Replay each distinct complete numerical failure on its sibling's three tests. "
                       "Credit matches to the old function on those inputs only. Primary counts are unchanged.")
    return result


def main():
    requests, draws = plan()
    result = summarize(requests, draws, json.loads(ARCHIVE.read_bytes()))
    sys.stdout.write(json.dumps(result, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
