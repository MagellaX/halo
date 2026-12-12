"""Regrade three matching, offline regression runs and compare paired outcomes."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

from . import regression_suite as suite

# Check against the archived run protocol without importing the cloud launcher.
CHECKPOINTS = {
    "original": "qwen3-4b-instruct-2507-cdbee75",
    "warm": "merged-frontier-frontier-sft-step20-1d0d93bf3712-step20-f317e83a21df",
    "merged": "frontier-rl-modal-compiled2-audit-s731-60-merged",
}
CONDITIONS = ("device", "torch", "transformers", "tokenizer", "batch_size", "limits",
              "sampling", "eos_token_id", "pad_token_id")


def read_lf(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


def _json(data: bytes) -> dict:
    return json.loads(data, object_pairs_hook=suite.unique_object)


def regrade(records: list[dict], panel: list[dict]) -> dict[str, dict]:
    """Check identities in generation order because left padding depends on the batch."""
    if len(records) != len(panel):
        raise ValueError("Result count differs from panel")
    by_id = {}
    for r, case in zip(records, panel, strict=True):
        key = case["id"]
        if (key in by_id or any(r[k] != case[k] for k in ("id", "domain", "kind"))
                or not re.fullmatch("[a-f0-9]{64}", r["prompt_sha256"])):
            raise ValueError(f"Duplicate, invalid or misordered probe at {key}")
        tokens, cap = r["generated_tokens"], suite.LIMITS[case["domain"]]
        if type(tokens) is not int or not 0 <= tokens <= cap or r["truncated"] is not (tokens == cap):
            raise ValueError(f"Token count or truncation inconsistent for {key}")
        correct = suite.grade(case, r["output"])
        if r["passed"] is not (correct and not r["truncated"]):
            raise ValueError(f"Regrade disagrees for {key}")
        by_id[key] = r
    return by_id


def load(folder: Path, stage: str, panel: list[dict]) -> tuple[dict, dict, dict]:
    job, summary, manifest = (_json((folder / f"{name}.json").read_bytes()) for name in ("job", "summary", "manifest"))
    data = read_lf(folder / "results.jsonl")
    if suite.digest(data) != job["results_sha256"]:
        raise ValueError(f"Output digest mismatch for {stage}")
    if any(item["panel_sha256"] != suite.PANEL_SHA256 for item in (job, summary, manifest)):
        raise ValueError(f"Panel digest mismatch for {stage}")
    if (manifest["source_sha256"] != suite.digest(read_lf(Path(suite.__file__)))
            or manifest["version"] != suite.VERSION or summary["version"] != suite.VERSION
            or manifest["sizes"] != suite.SIZES or suite.canonical(manifest["sources"]) != suite.canonical(suite.SOURCES)):
        raise ValueError(f"Incompatible suite or benchmark provenance for {stage}")
    expected = [
        "python3", "-u", "-m", "competition.triton_frontier.regression_suite",
        "--model", f"/mnt/checkpoints/{CHECKPOINTS[stage]}",
        "--tokenizer", f"/mnt/checkpoints/{CHECKPOINTS['original']}",
        "--panel", f"/mnt/checkpoints/{suite.VERSION}/panel.jsonl",
        "--output", f"/mnt/checkpoints/{folder.name}",
    ]
    if (job["variant"] != stage or job["command"] != expected or summary["model"] != CHECKPOINTS[stage]
            or job["device"] != summary["device"] or "H200" not in job["device"]
            or summary["tokenizer"] != CHECKPOINTS["original"] or summary["sampling"] != "greedy"
            or summary["limits"] != suite.LIMITS or summary["batch_size"] != 16):
        raise ValueError(f"Unexpected checkpoint or decoding configuration for {stage}")
    records = [_json(line) for line in data.splitlines()]
    indexed = regrade(records, panel)
    if any(summary[k] != v for k, v in suite.summarize(records).items()):
        raise ValueError(f"Archived totals disagree with graded rows for {stage}")
    provenance = {key: job[key] for key in ("revision", "call_id", "results_sha256")}
    provenance["by_domain"] = summary["by_domain"]
    provenance["truncated_ids"] = [row["id"] for row in records if row["truncated"]]
    return indexed, {k: summary[k] for k in CONDITIONS}, provenance


def discordance(gained: int, lost: int) -> float | None:
    """Exact two-sided McNemar reference, conditional on the number of discordant items."""
    n = gained + lost
    if not n:
        return None
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(gained, lost) + 1)) / 2**n)


def pair(left: dict, right: dict, keys: list[str], *, independent: bool) -> dict:
    gained = [k for k in keys if not left[k]["passed"] and right[k]["passed"]]
    lost = [k for k in keys if left[k]["passed"] and not right[k]["passed"]]
    both = sum(left[k]["passed"] and right[k]["passed"] for k in keys)
    delta = len(gained) - len(lost)
    return {
        "n": len(keys), "both_pass": both, "both_fail": len(keys) - both - len(gained) - len(lost),
        "gained": len(gained), "lost": len(lost), "delta": delta,
        "delta_percentage_points": round(100 * delta / len(keys), 4),
        "gained_ids": gained, "lost_ids": lost,
        "gains_from_truncation": sum(left[k]["truncated"] for k in gained),
        "losses_to_truncation": sum(right[k]["truncated"] for k in lost),
        "mcnemar_exact_descriptive_p": discordance(len(gained), len(lost)) if independent else None,
    }


def analyze(root: Path, panel_path: Path, attempt: int = 1) -> dict:
    panel = suite.checked_rows(read_lf(panel_path))
    stages, records, common = {}, {}, {}
    for stage in CHECKPOINTS:
        data, conditions, meta = load(root / f"{suite.VERSION}-{stage}-r{attempt}", stage, panel)
        if common and conditions != common:
            raise ValueError(f"Hardware or generation settings differ for {stage}")
        common = conditions
        records[stage], stages[stage] = data, meta
    if len({meta["call_id"] for meta in stages.values()}) != len(stages):
        raise ValueError("Duplicated cloud call IDs")
    for key in records["original"]:
        if len({rows[key]["prompt_sha256"] for rows in records.values()}) != 1:
            raise ValueError(f"Rendered prompt mismatch for {key}")
    domains = {}
    for domain in suite.SIZES:
        keys = sorted(row["id"] for row in panel if row["domain"] == domain)
        counts = Counter("".join("1" if records[s][k]["passed"] else "0" for s in CHECKPOINTS) for k in keys)
        domains[domain] = {
            "transitions": dict(sorted(counts.items())),
            "pairs": {f"{a}_to_{b}": pair(records[a], records[b], keys, independent=domain in ("knowledge", "math"))
                      for a, b in combinations(CHECKPOINTS, 2)},
        }
    return {
        "panel_sha256": suite.PANEL_SHA256, "suite_sha256": suite.digest(read_lf(Path(suite.__file__))),
        "conditions": common, "stages": stages, "domains": domains,
        "transition_order": list(CHECKPOINTS),
        "notes": "1 means passed. Counts include strict formatting and truncation failures. "
                 "McNemar p values are unadjusted descriptive references for public subsets only. "
                 "Repeated instruction and tool templates do not supply independent draws. "
                 "This screen cannot establish equivalence or reproduce the judges' private suite.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    if args.attempt < 1:
        parser.error("--attempt must be positive")
    sys.stdout.write(json.dumps(analyze(args.root, args.panel, args.attempt), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
