"""Validate fixed-panel transfer artifacts and report paired outcomes without running kernels."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from .analyze_fresh_eval import load_rows, outcomes
from .analyze_regression import CHECKPOINTS
from .contrast_panel import build_contrast_panel, score_pairs
from .release.build_evidence import overlap

PANEL_SEED = 638973155
PANEL_SHA = "6a3999f6795c77d2699c85b1c2729f9416c12d246cebcbb7a4b457a763178469"
POLICIES = ("full", "audit", "proxy")
SEEDS = (731, 732, 733)
ROOT = Path(__file__).resolve().parent / "results"


def _read(path: Path):
    return json.loads(path.read_bytes())


def _lines(path: Path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def panel(root: Path):
    with TemporaryDirectory() as td:
        folder = Path(td) / "panel"
        cases = build_contrast_panel(folder, PANEL_SEED)
        data = (root / f"contrast-{PANEL_SEED}-panel.json").read_bytes().replace(b"\r\n", b"\n")
        if data != (folder / "panel.json").read_bytes() or hashlib.sha256(data).hexdigest() != PANEL_SHA:
            raise ValueError("Recorded panel differs from generator")
        prompts = [(folder / c["case"] / "prompt.txt").read_text(encoding="utf-8") for c in cases]
    training = []
    for name in ("curriculum_sft", "frontier_sft", "selected_rl_prompts"):
        rows = _lines(root / "release-data-compiled2" / f"{name}.jsonl")
        training.extend(r["prompt"] if "prompt" in r else r["messages"][1]["content"] for r in rows)
    return cases, {kind: overlap(training, prompts[i::2]) for i, kind in enumerate(("control", "changed"))}


def teachers(folder, cases):
    positive = _lines(folder / "teachers.jsonl")
    negative = _lines(folder / "cross_checks.jsonl")
    for i, (c, own, other) in enumerate(zip(cases, positive, negative, strict=True)):
        if (own["case"] != c["case"] or own["teacher_sha256"] != c["teacher_sha256"]
                or other["case"] != c["case"] or other["other_teacher"] != cases[i ^ 1]["case"]):
            raise ValueError("Wrong teacher or pair")
        for entry, expected in ((own, 3), (other, 0)):
            v = entry["verdict"]
            if (v["error"] or v["test_errors"] or v["n_pass"] != expected or v["n_tests"] != 3
                    or v["triton_launches"] < 3 or v["all_pass"] != (expected == 3)):
                raise ValueError("Positive or negative teacher control failed")


def run(folder: Path, name: str, cases: list[dict]):
    summary, job = _read(folder / "summary.json"), _read(folder / "job.json")
    base = name in CHECKPOINTS
    label = "base" if base else "adapter"
    model = CHECKPOINTS[name if base else "warm"]
    revision = ("d516ec0ad72f58361900434d6647cc6582afdc79" if base or name.endswith("-731")
                else "4b54633ac8217913d8dffb11b4fd974c1f2f3aad")
    runner = "eval_public" if base else "eval_checkpoint"
    command = ["python3", "-u", "-m", f"competition.triton_frontier.{runner}",
               "--model" if base else "--base", f"/mnt/checkpoints/{model}"]
    if not base:
        policy, train_seed = name.split("-")
        command.extend(["--adapter", f"/mnt/checkpoints/frontier-rl-modal-compiled2-{policy}-s{train_seed}-60"
                        "/adapter/checkpoint-60", "--skip-base"])
    command.extend(["--panel", "contrast", "--panel-seed", str(PANEL_SEED), "--turns", "1",
                    "--benchmark-baseline", "compiled", "--output", f"/mnt/checkpoints/{folder.name}/eval"])
    if job["code_revision"] != revision or job["command"] != command or job["attempt"] != 1:
        raise ValueError(f"Unexpected source revision or CLI for {name}")
    if (job["variant"] != name or job["seed"] != PANEL_SEED or job["device"] != "NVIDIA H200"
            or summary["panel_sha256"] != PANEL_SHA or summary["panel_seed"] != PANEL_SEED
            or summary["panel"] != "contrast" or summary["benchmark_baseline"] != "compiled"
            or summary["temperature"] != 0.8 or summary["top_p"] != 0.95 or summary["turns"] != 1
            or summary["resume"] or summary["base_skipped"] != (not base)
            or Path(summary["base"]).name != model or set(summary["results"]) != {label}):
        raise ValueError(f"Run configuration mismatch for {name}")
    if base and summary["adapter"] is not None:
        raise ValueError("Unexpected adapter")
    if not base:
        arm, seed = name.split("-")
        if not summary["adapter"].endswith(f"/frontier-rl-modal-compiled2-{arm}-s{seed}-60/adapter/checkpoint-60"):
            raise ValueError("Mismatched training policy or checkpoint")
    teachers(folder, cases)
    path = folder / f"{label}.jsonl"
    counts = score_pairs(cases, path)
    if counts != summary["results"][label]["contrast"]:
        raise ValueError("Recomputed pair counts disagree with summary")
    rows = load_rows(path)
    if any(row["label"] != label for row in rows.values()):
        raise ValueError("Mixed checkpoint labels")
    draws = {}
    for left, right in zip(cases[::2], cases[1::2], strict=True):
        for seed in SEEDS:
            a, b = (rows[c["case"], seed] for c in (left, right))
            control, changed = outcomes(a), outcomes(b)
            draws[left["pair"], seed] = {
                "control": control[0], "changed": changed[0], "both": control[0] * changed[0],
                "both_fast": control[1] * changed[1], "identical": a["source_sha256"] == b["source_sha256"],
            }
    return {
        "call_id": job["call_id"], "code_revision": job["code_revision"], "wall_s": summary["wall_s"],
        "attempt": job["attempt"], "counts": counts["total"], "by_family": counts["by_family"],
        "distinct_pairs_with_joint_success": len({p for (p, _), v in draws.items() if v["both"]}),
        "pairs_by_joint_successes": [sum(
            sum(draws[c["pair"], seed]["both"] for seed in SEEDS) == k for c in cases[::2]
        ) for k in range(len(SEEDS) + 1)],
        "control_only_identical_source": sum(v["control"] and not v["changed"] and v["identical"]
                                             for v in draws.values()),
        "outputs_sha256": hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
    }, draws


def paired(first: dict, second: dict) -> dict:
    if first.keys() != second.keys():
        raise ValueError("Unmatched draws")
    comparisons = {}
    for metric in ("control", "changed", "both", "both_fast"):
        gained = sum(second[k][metric] and not first[k][metric] for k in first)
        lost = sum(first[k][metric] and not second[k][metric] for k in first)
        comparisons[metric] = {"n": len(first), "gained": gained, "lost": lost, "net": gained - lost}
    return comparisons


def robustness(first, second, cases):
    """Descriptive sensitivity to dropping one whole family or fixing a training seed."""
    family = {c["pair"]: c["family"] for c in cases}
    keys = sorted(first)
    if first.keys() != second.keys() or len(keys) not in (48, 144):
        raise ValueError("Mismatched primary outcomes")

    def subset(selected):
        return paired({k: first[k] for k in selected}, {k: second[k] for k in selected})["both"]

    stats = {"excluding_family": {f: subset([k for k in keys if family[k[-2]] != f])
                                  for f in sorted(set(family.values()))}}
    if len(keys) == 144:
        stats["by_training_seed"] = {str(s): subset([k for k in keys if k[0] == s]) for s in SEEDS}
    return stats


def analyze(root: Path, stages_only: bool = False) -> dict:
    cases, matches = panel(root)
    names = list(CHECKPOINTS)
    if not stages_only:
        names.extend(f"{policy}-{seed}" for policy in POLICIES for seed in SEEDS)
    runs, draws = {}, {}
    for name in names:
        folder = root / f"contrast-{PANEL_SEED}-{name}-r1"
        runs[name], draws[name] = run(folder, name, cases)
    if len({v["call_id"] for v in runs.values()}) != len(runs):
        raise ValueError("Duplicate cloud call IDs")
    result = {
        "panel_seed": PANEL_SEED, "panel_sha256": PANEL_SHA, "training_overlap": matches,
        "runs": runs,
        "joint_sensitivity": {"warm_to_merged": robustness(draws["warm"], draws["merged"], cases)},
        "stage_comparisons": {f"{a}_to_{b}": paired(draws[a], draws[b]) for a, b in combinations(CHECKPOINTS, 2)},
        "scope": "16 matched task pairs from four familiar families, three decoding seeds per pair. "
                 "Training replicates share the task panel. Both-correct is primary. Both-fast requires "
                 "correctness and >1.05x compiled speed on both variants.",
    }
    if not stages_only:
        pooled, comparisons = {}, {}
        for arm in POLICIES:
            counts = Counter()
            outcomes_by_seed = {}
            for seed in SEEDS:
                name = f"{arm}-{seed}"
                counts.update(runs[name]["counts"])
                outcomes_by_seed.update({(seed, *key): item for key, item in draws[name].items()})
            pooled[arm] = dict(counts)
            comparisons[arm] = outcomes_by_seed
        result["pooled_counts"] = pooled
        for a, b in (("full", "audit"), ("proxy", "audit"), ("proxy", "full")):
            result["joint_sensitivity"][f"{a}_to_{b}"] = robustness(comparisons[a], comparisons[b], cases)
        result["policy_comparisons"] = {f"{a}_to_{b}": paired(comparisons[a], comparisons[b])
                                        for a, b in (("full", "audit"), ("proxy", "audit"), ("proxy", "full"))}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--stages-only", action="store_true")
    args = parser.parse_args()
    sys.stdout.write(json.dumps(analyze(args.root, args.stages_only), sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
