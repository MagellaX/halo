"""Pair two final allocation policies with the fixed failure-v1 H200 evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from . import failure_eval_panel as panel
from . import failure_report as prior
from .coverage_report import BOOTSTRAPS, STEPS, _difference, _seconds
from .failure_report import SEEDS, validate_draw, validate_grade

ROOT = Path(__file__).resolve().parent / "results/allocation-v1"
ARMS = ("center", "uniform")
ALL_ARMS = ("warm", *prior.ARMS, *reversed(ARMS))
ENGINE_SHA = "6ffae1c14480e28537f3fe5f8416bf774dba4589064e5e878befe75352e3872b"


def _engine_sha():
    # Same files at every archived draw and grade revision. Normalize checkout line endings.
    files = ("modal_eval_rl.py", "modal_failure_eval.py", "../triton_gate/verifier.py",
             "../triton_model_eval.py", "../kernel_eval/upstream/kernels.py")
    folder = Path(__file__).resolve().parent
    hashes = {name: hashlib.sha256((folder / name).read_text(encoding="utf-8").encode()).hexdigest() for name in files}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def checkpoint(arm, seed):
    return f"/mnt/checkpoints/frontier-rl-modal-allocation-{arm}-s{seed}-{STEPS}/adapter/checkpoint-{STEPS}"


def _train(doc, arm, seed):
    """Check the allocation-specific checkpoint before applying the original run contract."""
    path = checkpoint(arm, seed)
    final = doc["snapshots"][str(STEPS)]
    if (arm not in ARMS or seed not in SEEDS or doc["result"]["checkpoint"] != path or final["path"] != path
            or final["sha256"] != doc["weights_sha256"] or final["sha256"] == doc["snapshots"]["12"]["sha256"]):
        raise ValueError(f"Unexpected allocation checkpoint or weights at {arm}-{seed}")
    # The shared validator expects the failure-v1 namespace. Only the path prefix differs.
    result = {**doc["result"], "checkpoint": prior.checkpoint(arm, seed)}
    return prior._train({**doc, "result": result}, arm, seed)


def _merge(grades, doc, seed, i, needed):
    verdicts = validate_grade(doc, seed, i, needed)
    _seconds(doc["elapsed"])
    for digest, passed in verdicts.items():
        if grades.setdefault((i, digest), passed) != passed:
            raise ValueError(f"Changed GPU grade across seeds at {seed}/{i}/{digest}")


def _contract(manifest):
    # Only the arm-specific working directories and snapshot cadence may differ.
    config = dict(manifest["config"])
    for key in ("dataset", "output_dir", "save_steps", "save_total_limit"):
        config.pop(key, None)
    config["environment_kwargs"] = {k: v for k, v in config.get("environment_kwargs", {}).items() if k != "cases_root"}
    return config, manifest["selection"]


class Evaluation:
    """Load the immutable cache first. A new seed only needs its own allocations."""

    def __init__(self, root=ROOT, archive=prior.ROOT):
        if panel.panel_sha() != panel.DIGEST:
            raise ValueError("Changed evaluation panel")
        if _engine_sha() != ENGINE_SHA:
            raise ValueError("Changed verifier, image or sampling code. Historical grades cannot be reused.")
        self.root = root
        self.archive = archive
        self.cases = [panel.case(i) for i in range(panel.COUNT)]
        self.draws, self.runs, self.inputs, self.contracts, self.cache = {}, {}, {}, {}, {}
        self._draw(archive, "warm", None)
        for seed in SEEDS:
            for arm in prior.ARMS:
                self._load(archive, arm, seed)
            for i in range(panel.COUNT):
                doc = self._read(archive, f"verify-{seed}/{i:03d}.json")
                needed = self._sources(("warm", *prior.ARMS), seed, i)
                _merge(self.cache, doc, seed, i, needed)

    def _read(self, root, name):
        data = (root / name).read_bytes()
        self.inputs[f"{root.name}/{name}"] = hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()
        return json.loads(data)

    def _draw(self, root, key, weights):
        doc = self._read(root, f"draw-{key}.json")
        self.draws[key] = validate_draw(doc, key, weights, self.cases)
        self.runs.setdefault(key, {}).update(draw_call=doc["call"], draw_revision=doc["revision"])

    def _load(self, root, arm, seed, draw=True):
        key = f"{arm}-{seed}"
        doc = self._read(root, f"train-{key}.json")
        order = (_train if arm in ARMS else prior._train)(doc, arm, seed)
        contract = order, _contract(doc["manifest"])
        if self.contracts.setdefault(seed, contract) != contract:
            raise ValueError(f"Unmatched training order, selection or settings at {key}")
        weights = doc["weights_sha256"]
        self.runs[key] = {"weights_sha256": weights, "revision": doc["revision"], "train_call": doc["call"],
                          "checkpoint": doc["result"]["checkpoint"], "groups": len(order),
                          "distinct_prompts": len(set(order))}
        if draw:
            self._draw(root, key, weights)
        return weights

    def _sources(self, arms, seed, i):
        return {item["digest"]: item["source"] for arm in arms
                for item in self.draws["warm" if arm == "warm" else f"{arm}-{seed}"][i]}

    def weights(self, arm, seed):
        return self._load(self.root, arm, seed, draw=False)

    def plan(self, seed):
        """Return unseen sources and a reproducible record of exactly which labels were reused."""
        for arm in ARMS:
            self._load(self.root, arm, seed)
        fresh, reused = {}, {}
        for i in range(panel.COUNT):
            banks = self._sources(ARMS, seed, i)
            missing = {d: s for d, s in banks.items() if (i, d) not in self.cache}
            if missing:
                fresh[i] = missing
            reused[str(i)] = sorted(set(banks) - set(missing))
        current = {f"{self.root.name}/{kind}-{arm}-{seed}.json" for arm in ARMS for kind in ("train", "draw")}
        inputs = {k: v for k, v in self.inputs.items() if k.startswith(f"{self.archive.name}/") or k in current}
        return fresh, {
            "panel": panel.DIGEST, "seed": seed, "cache": self.archive.name, "input_sha256": inputs,
            "engine_sha256": ENGINE_SHA,
            "reused": reused, "fresh": {str(i): sorted(bank) for i, bank in fresh.items()},
        }

    def score(self, seed, grades):
        fresh, plan = self.plan(seed)
        if self._read(self.root, f"plan-{seed}.json") != plan:
            raise ValueError(f"Changed draw, training, cache or verification plan for {seed}")
        folder = self.root / f"verify-{seed}"
        if {p.name for p in folder.glob("*.json")} != {f"{i:03d}.json" for i in fresh}:
            raise ValueError(f"Unexpected or missing H200 grade files for {seed}")
        elapsed, retries, sessions = 0.0, [], len(fresh)
        for i, needed in fresh.items():
            doc = self._read(self.root, f"verify-{seed}/{i:03d}.json")
            _merge(grades, doc, seed, i, needed)
            elapsed += doc["elapsed"]
            if doc["faulted_batch"] is not None:
                sessions += len(needed)
                retries.append(i)
        stats = {"reused_pairs": sum(map(len, plan["reused"].values())), "fresh_pairs": sum(map(len, fresh.values())),
                 "fresh_prompts": len(fresh), "verifier_s": elapsed, "sessions": sessions, "fault_retries": retries}
        scores = {}
        for arm in ALL_ARMS:
            key = "warm" if arm == "warm" else f"{arm}-{seed}"
            scores[arm] = [[grades[i, s["digest"]] for s in batch] for i, batch in enumerate(self.draws[key])]
        return scores, stats


def _contrasts(names, width, values, seeds):
    clusters = list(dict.fromkeys(names))
    if not names or names != [c for c in clusters for _ in range(width)]:
        raise ValueError("Expected balanced contiguous formula clusters")
    samples = np.random.default_rng(panel.SEED).integers(len(clusters), size=(BOOTSTRAPS, len(clusters)))
    return {f"{left}_vs_{right}": _difference(values[left], values[right], seeds, clusters, samples)
            for right, left in combinations(ALL_ARMS, 2)}


def _count(matrix):
    return {"correct": int(matrix.sum()), "draws": int(matrix.size), "any_correct_prompts": int(matrix.any(-1).sum())}


def _panel_report(split, evaluation, scores, seeds):
    cases = [case for case in evaluation.cases if case["split"] == split]
    ids = [c["id"] for c in cases]
    values = {a: np.asarray([scores[s][a] for s in seeds], dtype=int)[:, ids, :] for a in ALL_ARMS}
    counts, totals = {}, {}
    for arm, matrix in values.items():
        # Repeat the single shared warm draw only for paired subtraction.
        observed = matrix[:1] if arm == "warm" else matrix
        totals[arm] = _count(observed)
        for seed, rows in zip(seeds[:len(observed)], observed, strict=True):
            key = "warm" if arm == "warm" else f"{arm}-{seed}"
            batches = evaluation.draws[key]
            counts[key] = {**_count(rows), "unique_sources": sum(len({s["digest"] for s in batches[i]}) for i in ids),
                           "truncated": sum(s["truncated"] for i in ids for s in batches[i])}
    names = [c["family" if split == "fused" else "name"] for c in cases]
    differences = _contrasts(names, len(panel.coverage.WIDTH) if split == "fused" else 1, values, seeds)
    result = {"counts": counts, "totals": totals, "prompts": len(ids), "clusters": len(set(names)),
              "rates": {a: float(m.mean()) for a, m in values.items()}, "differences": differences,
              "no_loss_interval": "ci95"}
    if split == "target":
        families = [c["family"] for c in cases]
        grouped = _contrasts(families, len(panel.failure_data.EVAL_SHAPES), values, seeds)
        result["no_loss_interval"] = "family_ci95"
        result["family_counts"] = {
            name: {a: _count((m[:1] if a == "warm" else m)[:, np.array(families) == name]) for a, m in values.items()}
            for name in dict.fromkeys(families)
        }
        for key, contrast in differences.items():
            contrast.update(family_ci95=grouped[key]["ci95"], per_family=grouped[key]["per_formula"])
    result["positive_full_gain"] = result["rates"]["full"] > result["rates"]["warm"]
    for arm in ARMS:
        diff = differences[f"{arm}_vs_full"]
        result[f"{arm}_matches_or_exceeds_full"] = diff["delta"] >= 0
        result[f"{arm}_lower_bound_nonnegative"] = diff[result["no_loss_interval"]][0] >= 0
    return result


def build_report(root=ROOT, seeds=SEEDS, archive=prior.ROOT):
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(SEEDS):
        raise ValueError("Specify a nonempty subset of the registered seeds")
    study = Evaluation(root, archive)
    grades = dict(study.cache)
    scores, evaluation = {}, {}
    for seed in seeds:
        scores[seed], evaluation[str(seed)] = study.score(seed, grades)
    return {
        "panel": panel.DIGEST, "seeds": list(seeds), "decoding": panel.decoding(), "runs": study.runs,
        "engine_sha256": ENGINE_SHA, "device": prior.DEVICE, "model": prior.MODEL,
        "input_sha256": study.inputs, "evaluation": evaluation, "cache_pairs": len(study.cache),
        "distinct_eval_pairs": len(grades), "distinct_new_pairs": len(grades) - len(study.cache),
        "bootstrap": {"seed": panel.SEED, "samples": BOOTSTRAPS,
                      "unit": "Paired over observed training seeds, fixed shared warm draws. Resample external "
                              "formulas or fused families. Targets include 16-prompt and four-family intervals."},
        "panels": {s: _panel_report(s, study, scores, seeds) for s in ("external", "fused", "target")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    seeds = [int(s) for s in parser.parse_args().seeds.split(",")]
    report = build_report(ROOT, seeds)
    path = ROOT / f"report-{'-'.join(map(str, seeds))}.json"
    path.write_text(json.dumps(report, allow_nan=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(f"{path}\n")


if __name__ == "__main__":
    main()
