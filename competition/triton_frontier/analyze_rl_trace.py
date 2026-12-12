"""Summarize measured full-verifier and proxy work in a Halo RL trace."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def analyze(path: Path) -> dict:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    if not records:
        raise ValueError("Empty RL trace")
    steps = [record["step"] for record in records]
    if steps != list(range(len(steps))):
        raise ValueError("RL trace has missing or repeated steps")
    arms = {record["arm"] for record in records}
    if len(arms) != 1:
        raise ValueError("RL trace mixes arms")
    result = {"arm": arms.pop(), "steps": len(records), "last_step": steps[-1],
              "groups": 0, "degenerate_groups": 0, "nonzero_advantage_groups": 0,
              "audited_groups": 0, "full_calls": 0, "full_verifier_s": 0.0,
              "full_call_wall_s": 0.0, "proxy_sessions": 0, "proxy_s": 0.0,
              "proxy_error_outputs": 0, "audited_outputs": 0,
              "audited_proxy_error_outputs": 0,
              "proxy_false_passes": 0, "proxy_false_fails": 0,
              "revision_proxy_sessions": 0, "revision_proxy_s": 0.0,
              "revision_proxy_passes": 0, "revision_proxy_failures": 0,
              "revision_proxy_unknown": 0, "revision_trajectories": 0,
              "revision_transitions": 0, "revision_changed": 0,
              "revision_repeated_verdict_flips": 0,
              "revision_repeated_proxy_s": 0.0,
              "revision_fail_to_pass": 0, "revision_pass_to_fail": 0,
              "final_changed_from_first": 0,
              "final_changed_from_penultimate": 0}
    for record in records:
        for group in record["groups"]:
            result["groups"] += 1
            result["degenerate_groups"] += bool(group["degenerate"])
            result["nonzero_advantage_groups"] += any(
                abs(value) > 1e-9 for value in group["corrected_advantage"])
            result["audited_groups"] += bool(group["audited"])
            result["full_calls"] += group["full_calls"]
            histories = group.get("revision_histories", [[] for _ in group["source_hashes"]])
            for history, final_hash in zip(histories,
                                           group["source_hashes"], strict=True):
                if history:
                    result["revision_trajectories"] += 1
                    result["final_changed_from_first"] += history[0]["source_sha256"] != final_hash
                    result["final_changed_from_penultimate"] += history[-1]["source_sha256"] != final_hash
                for previous, current in zip(history, history[1:], strict=False):
                    result["revision_transitions"] += 1
                    result["revision_changed"] += previous["source_sha256"] != current["source_sha256"]
                    result["revision_repeated_verdict_flips"] += (
                        previous["source_sha256"] == current["source_sha256"]
                        and previous["passed"] != current["passed"]
                    )
                    if previous["source_sha256"] == current["source_sha256"]:
                        result["revision_repeated_proxy_s"] += current["wall_s"]
                    result["revision_fail_to_pass"] += previous["passed"] is False and current["passed"] is True
                    result["revision_pass_to_fail"] += previous["passed"] is True and current["passed"] is False
                for turn in history:
                    result["revision_proxy_sessions"] += 1
                    result["revision_proxy_s"] += turn["wall_s"]
                    outcome = ("revision_proxy_unknown" if turn["passed"] is None
                               else "revision_proxy_passes" if turn["passed"]
                               else "revision_proxy_failures")
                    result[outcome] += 1
            seen = set()
            for digest, item in zip(group["source_hashes"], group["full"], strict=False):
                if digest in seen:
                    continue
                seen.add(digest)
                result["full_verifier_s"] += item["verifier_s"] or 0.0
                result["full_call_wall_s"] += item["wall_s"]
            if len(seen) != group["full_calls"]:
                raise ValueError("Full call count does not match unique source hashes")
            proxy = group["proxy"]
            if proxy is None:
                continue
            result["proxy_sessions"] += 1
            result["proxy_s"] += proxy["wall_s"]
            result["proxy_error_outputs"] += sum(
                item["error"] is not None for item in proxy["results"])
            if not group["audited"]:
                continue
            for approximate, verified in zip(proxy["results"], group["full"], strict=True):
                result["audited_outputs"] += 1
                result["audited_proxy_error_outputs"] += approximate["error"] is not None
                result["proxy_false_passes"] += bool(approximate["passed"]) and not bool(
                    verified["verdict"].get("all_pass"))
                result["proxy_false_fails"] += not bool(approximate["passed"]) and bool(
                    verified["verdict"].get("all_pass"))
    result["summed_verifier_s"] = (result["full_verifier_s"] + result["proxy_s"]
                                   + result["revision_proxy_s"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(analyze(args.trace), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
