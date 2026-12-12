"""Compare CPU Triton interpreter estimates with frozen GPU rollout labels."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from competition.audited_group_math import group_advantage
from competition.triton_gate.interpreter_proxy import run_interpreter_proxy
from halo.environments.sandbox.factory import build_sandbox


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    summary = json.loads((args.screen / "summary.json").read_text(encoding="utf-8"))
    records = [json.loads(line) for line in (args.screen / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    panel = summary.get("panel", "curriculum")
    expected_groups = {"curriculum": 40, "seed": 13, "frontier": 40}.get(panel)
    if expected_groups is None or summary["groups"] != expected_groups or len(records) != expected_groups or summary["samples"] != expected_groups * 4:
        raise RuntimeError("GPU rollout screen is incomplete")
    args.output.mkdir(parents=True, exist_ok=False)
    sandbox = build_sandbox("local", memory_limit_mb=32768)
    started = time.perf_counter()
    n_unknown = false_pass = false_fail = n_all_pass = 0
    proxy_s = 0.0
    full_advantage_sq = proxy_error_sq = 0.0
    rows = []
    for row in records:
        directory = args.screen / "panel" / row["case"]
        full = [sibling["verdict"] for sibling in row["siblings"]]
        sources = [sibling["source"] for sibling in row["siblings"]]
        proxy = run_interpreter_proxy(
            sandbox, submissions=sources,
            task_py=(directory / "task.py").read_text(encoding="utf-8"),
            task_yml=(directory / "task.yml").read_text(encoding="utf-8"),
            reference_src=(directory / "reference.py").read_text(encoding="utf-8"),
            timeout=120.0,
        )
        proxy_s += proxy["wall_s"]
        if not proxy["session_ok"]:
            n_unknown += 1
            rows.append({"case": row["case"], "session_ok": False, "proxy": proxy})
            continue
        full_pass = [bool(item.get("all_pass")) for item in full]
        proxy_pass = [bool(item["passed"]) for item in proxy["results"]]
        false_pass += sum(p and not f for p, f in zip(proxy_pass, full_pass, strict=True))
        false_fail += sum(f and not p for p, f in zip(proxy_pass, full_pass, strict=True))
        n_all_pass += all(full_pass)
        true_rewards = np.asarray([sibling["reward"] for sibling in row["siblings"]])
        proxy_rewards = np.asarray([0.25 if passed else 0.0 for passed in proxy_pass])
        full_a = group_advantage(true_rewards, 0.01)
        proxy_a = group_advantage(proxy_rewards, 0.01)
        full_advantage_sq += float(np.mean(full_a**2))
        proxy_error_sq += float(np.mean((full_a - proxy_a)**2))
        rows.append({"case": row["case"], "session_ok": True,
                     "full_pass": full_pass, "proxy_pass": proxy_pass,
                     "full_rewards": true_rewards.tolist(),
                     "full_advantages": full_a.tolist(), "proxy_advantages": proxy_a.tolist(),
                     "proxy": proxy})
        sys.stdout.write("TRITON_PROXY_GROUP " + json.dumps({
            "case": row["case"], "full_pass": full_pass, "proxy_pass": proxy_pass,
            "proxy_s": proxy["wall_s"],
        }, sort_keys=True) + "\n")
        sys.stdout.flush()
    known = expected_groups - n_unknown
    if known == 0:
        raise RuntimeError("Every interpreter group was unknown")
    mean_full_sq = full_advantage_sq / known
    mean_delta_sq = proxy_error_sq / known
    result = {
        "screen": str(args.screen), "panel": panel, "groups": expected_groups, "known_groups": known,
        "unknown_groups": n_unknown, "all_full_pass_groups": n_all_pass,
        "proxy_pass_full_fail": false_pass, "proxy_fail_full_pass": false_fail,
        "proxy_wall_s": proxy_s, "wall_s": time.perf_counter() - started,
        "mean_full_advantage_sq": mean_full_sq, "mean_proxy_error_sq": mean_delta_sq,
        "expected_advantage_mse": {
            str(p): {"proxy_plus_audit": (1 - p) / p * mean_delta_sq,
                     "audit_only": (1 - p) / p * mean_full_sq}
            for p in (0.25, 0.5, 0.75)
        },
    }
    (args.output / "records.jsonl").write_text("\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n")
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    sys.stdout.write("TRITON_PROXY_SUMMARY " + json.dumps(result, sort_keys=True) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
