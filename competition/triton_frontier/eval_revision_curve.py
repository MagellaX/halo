"""Fully verify saved early revisions to measure quality over a six-turn trajectory."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from competition.triton_frontier.analyze_fresh_eval import compare
from competition.triton_gate.verifier import run_triton_verifier
from halo.environments.sandbox.factory import build_sandbox

EARLY_TURNS = (1, 3)
FINAL_TURN = 6


def curve(eval_dir: Path, output: Path) -> dict:
    metadata = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    if metadata["turns"] != FINAL_TURN or metadata["benchmark_baseline"] != "compiled":
        raise ValueError("Expected the frozen six-turn compiled-baseline evaluation")
    inputs = [path for path in (eval_dir / "adapter.jsonl", eval_dir / "base.jsonl") if path.exists()]
    if len(inputs) != 1:
        raise ValueError("Expected exactly one model's saved trajectories")
    rows = [json.loads(line) for line in inputs[0].read_text(encoding="utf-8").splitlines()]
    if not rows or any(row.get("turns") != FINAL_TURN or
                       len(row.get("revisions", [])) != FINAL_TURN - 1 for row in rows):
        raise ValueError("Saved evaluation has incomplete six-turn trajectories")
    output.mkdir(parents=True, exist_ok=False)
    sandbox = build_sandbox("local", memory_limit_mb=32768)
    paths = {turn: output / f"turn{turn}.jsonl" for turn in (*EARLY_TURNS, FINAL_TURN)}
    verifier_seconds = 0.0
    full_calls = 0
    with (paths[1].open("w", encoding="utf-8") as first,
          paths[3].open("w", encoding="utf-8") as third,
          paths[6].open("w", encoding="utf-8") as final):
        streams = {1: first, 3: third, 6: final}
        for index, row in enumerate(rows):
            directory = eval_dir / "panel" / row["case"]
            if hashlib.sha256((directory / "prompt.txt").read_bytes()).hexdigest() != row["prompt_sha256"]:
                raise ValueError(f"Prompt changed for {row['case']}")
            task_py = (directory / "task.py").read_text(encoding="utf-8")
            task_yml = (directory / "task.yml").read_text(encoding="utf-8")
            reference = (directory / "reference.py").read_text(encoding="utf-8")
            early_correct = {}
            for turn in EARLY_TURNS:
                revision = row["revisions"][turn - 1]
                source = revision["source"]
                if hashlib.sha256(source.encode()).hexdigest() != revision["source_sha256"]:
                    raise ValueError(f"Revision changed for {row['case']}/{row['seed']}/{turn}")
                verdict, seconds = run_triton_verifier(
                    sandbox, submission=source, task_py=task_py, task_yml=task_yml,
                    reference_src=reference, timeout=240.0, benchmark_baseline="compiled",
                )
                if verdict.get("n_tests") == 0:
                    raise RuntimeError(f"Verifier ran no tests for {row['case']}/{row['seed']}/{turn}")
                measured = {key: row[key] for key in ("label", "case", "family", "seed", "prompt_sha256")}
                measured.update({"source": source, "source_sha256": revision["source_sha256"],
                                 "verdict": verdict, "verifier_s": seconds, "turns": turn})
                streams[turn].write(json.dumps(measured, sort_keys=True) + "\n")
                streams[turn].flush()
                early_correct[turn] = bool(verdict.get("all_pass"))
                verifier_seconds += seconds or 0.0
                full_calls += 1
            measured = {key: row[key] for key in ("label", "case", "family", "seed", "prompt_sha256",
                                                   "source", "source_sha256", "verdict", "verifier_s", "turns")}
            streams[FINAL_TURN].write(json.dumps(measured, sort_keys=True) + "\n")
            streams[FINAL_TURN].flush()
            sys.stdout.write("FRONTIER_CURVE_CASE " + json.dumps({"case": row["case"],
                             "seed": row["seed"], "index": index + 1,
                             "correct": {str(turn): early_correct[turn] for turn in EARLY_TURNS}
                             | {str(FINAL_TURN): bool(row["verdict"].get("all_pass"))}}) + "\n")
            sys.stdout.flush()
    scores = compare({f"turn{turn}": path for turn, path in paths.items()})
    summary = {"source_eval": str(eval_dir), "source_rows": len(rows),
               "full_calls_made": full_calls, "full_verifier_s": verifier_seconds,
               "scores": scores}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                                          encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = curve(args.eval_dir, args.output)
    sys.stdout.write("FRONTIER_CURVE_DONE " + json.dumps({
        "output": str(args.output), "full_calls_made": summary["full_calls_made"],
        "correct_and_faster": {turn: row["correct_and_faster"]
                               for turn, row in summary["scores"]["arms"].items()},
    }, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
