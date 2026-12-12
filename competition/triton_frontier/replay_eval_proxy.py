"""Compare the CPU proxy with archived full GPU verdicts on held-out outputs."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from competition.triton_gate.interpreter_proxy import run_interpreter_proxy
from halo.environments.sandbox.factory import build_sandbox


def replay(eval_dir: Path, output: Path) -> dict:
    rows = [json.loads(line) for line in (eval_dir / "adapter.jsonl").read_text(
        encoding="utf-8").splitlines()]
    by_case = defaultdict(list)
    for row in rows:
        by_case[row["case"]].append(row)
    if not by_case or any(len(group) != 3 or {row["seed"] for row in group} != {731, 732, 733}
                          for group in by_case.values()):
        raise ValueError("Expected three generation seeds for every held-out case")
    sandbox = build_sandbox("local", memory_limit_mb=32768)
    records = []
    for case, group in sorted(by_case.items()):
        directory = eval_dir / "panel" / case
        proxy = run_interpreter_proxy(
            sandbox,
            submissions=[row["source"] for row in group],
            task_py=(directory / "task.py").read_text(encoding="utf-8"),
            task_yml=(directory / "task.yml").read_text(encoding="utf-8"),
            reference_src=(directory / "reference.py").read_text(encoding="utf-8"),
            timeout=180.0,
        )
        for row, verdict in zip(group, proxy["results"], strict=True):
            if row["verdict"]["n_tests"] != 3:
                raise ValueError(f"Incomplete full verdict for {case}/{row['seed']}")
            records.append({"case": case, "family": row["family"], "seed": row["seed"],
                            "source_sha256": row["source_sha256"],
                            "full_pass": bool(row["verdict"]["all_pass"]),
                            "proxy_pass": verdict["passed"] if proxy["session_ok"] else None,
                            "proxy_error": verdict["error"],
                            "proxy_test": proxy.get("test"),
                            "proxy_session_ok": proxy["session_ok"],
                            "proxy_wall_s_per_group": proxy["wall_s"]})
        sys.stdout.write("PROXY_EVAL_CASE " + json.dumps({"case": case,
            "session_ok": proxy["session_ok"], "disagreements": sum(
                verdict["passed"] is not None
                and verdict["passed"] != bool(row["verdict"]["all_pass"])
                for row, verdict in zip(group, proxy["results"], strict=True))}) + "\n")
        sys.stdout.flush()
    counts = Counter()
    family_counts = defaultdict(Counter)
    for row in records:
        key = ("unknown" if row["proxy_pass"] is None else
               "false_pass" if row["proxy_pass"] and not row["full_pass"] else
               "false_fail" if not row["proxy_pass"] and row["full_pass"] else "agree")
        counts[key] += 1
        family_counts[row["family"]][key] += 1
    result = {"eval_dir": str(eval_dir), "samples": len(records), "cases": len(by_case),
              "counts": dict(counts),
              "per_family": {key: dict(value) for key, value in family_counts.items()},
              "proxy_wall_s": sum(records[i]["proxy_wall_s_per_group"]
                                  for i in range(0, len(records), 3))}
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                                         encoding="utf-8")
    (output / "records.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in records), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.write("PROXY_EVAL_SUMMARY " + json.dumps(replay(args.eval_dir, args.output),
                                                         sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
