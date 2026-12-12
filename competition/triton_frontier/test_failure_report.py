"""Synthetic archives for matched final adapter, prompt and GPU-grade checks."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from . import failure_eval_panel as panel
from . import failure_report as report


def _training(arm, seed):
    common = {"arm": arm, "seed": seed, "steps": 24, "turns": 1}
    config = {"seed": seed, "data_seed": seed, "max_steps": 24, "max_turns": 1, "num_generations": 4,
              "model_name_or_path": f"/mnt/checkpoints/{report.MODEL}"}
    trace = []
    for step in range(24):
        groups = [{"step": step, "arm": arm, "group": index, "case": f"prompt-{2 * step + index}",
                   "sources": ["same"] * 4, "source_hashes": [report._sha("same")] * 4} for index in (0, 1)]
        trace.append({"arm": arm, "step": step, "groups": groups})
    return {
        "result": {**common, "checkpoint": report.checkpoint(arm, seed)},
        "manifest": {**common, "config": config, "source_sha": "test", "reward_objective": "coverage",
                     "model": {"total_weight_bytes": 8044982000}},
        "revision": "test", "call": arm, "hardware": [report.DEVICE] * 2,
        "weights_sha256": report._sha(f"{arm}-{seed}"), "trace": trace,
    }


def _archive():
    files = {}
    common = {"device": report.DEVICE, "revision": "test", "call": "mock", "panel": panel.DIGEST}
    for seed in report.SEEDS:
        for arm in ("warm", *report.ARMS):
            key, weights = "warm", None
            if arm != "warm":
                key = f"{arm}-{seed}"
                train = _training(arm, seed)
                weights = train["weights_sha256"]
                files[f"train-{key}.json"] = train
            records = []
            for i in range(panel.COUNT):
                doc = files.setdefault(f"verify-{seed}/{i:03d}.json", {
                    **common, "seed": seed, "id": i, "outcomes": {}, "elapsed": 2.0, "faulted_batch": None,
                })
                passes = {"warm": 0, "full": 2, "proxy": 1, "audit": seed - 840}[arm]
                siblings = []
                for j in range(4):
                    passed = j < passes
                    source = str(passed)
                    digest = report._sha(source)
                    doc["outcomes"][digest] = {"all_pass": passed, "n_tests": 3, "n_pass": 3 if passed else 2,
                                               "triton_launches": 3}
                    siblings.append({"source": source, "digest": digest, "truncated": j == 3})
                records.append({"id": i, "siblings": siblings, "prompt_sha256": panel.case(i)["prompt_sha256"],
                                "seed": 128419 + i // 8 * 8})
            files[f"draw-{key}.json"] = {**common, "key": key, "weights_sha256": weights, "records": records,
                                         "model": report.MODEL, "decoding": panel.decoding()}
    return files


class FailureReportTest(unittest.TestCase):
    def setUp(self):
        self.files = _archive()

    def summarize(self):
        with patch.object(report, "_read", side_effect=lambda path: self.files[path.as_posix()]):
            return report.build_report(Path(), list(report.SEEDS))

    def test_original_panel_and_new_targets(self):
        self.assertEqual(panel.panel_sha(), panel.DIGEST)
        self.assertEqual(panel.COUNT, 66)
        for i in range(50):
            self.assertEqual(panel.case(i), panel.coverage.case(i))
        for i in range(16):
            self.assertEqual(panel.case(50 + i), {**panel.failure_data.eval_case(i), "id": 50 + i, "split": "target"})
        train = {panel.failure_data.case(i)["prompt_sha256"] for i in range(panel.failure_data.COUNT)}
        self.assertTrue(train.isdisjoint(panel.case(i)["prompt_sha256"] for i in range(66)))

    def test_matched_rates_and_single_warm_denominator(self):
        summary = self.summarize()
        json.dumps(summary, allow_nan=False)
        panels = summary["panels"]
        self.assertEqual([panels[k]["clusters"] for k in ("external", "fused", "target")], [18, 8, 16])
        target = panels["target"]
        self.assertEqual(target["counts"]["warm"]["draws"], 64)
        self.assertEqual(target["counts"]["audit-843"]["correct"], 48)
        self.assertEqual(target["counts"]["audit-843"]["truncated"], 16)
        self.assertEqual(target["rates"]["audit"], 0.5)
        diff = target["differences"]["audit_vs_full"]
        self.assertEqual(diff["per_seed"], {"841": -0.25, "842": 0, "843": 0.25})
        self.assertEqual(diff["ci95"], [0, 0])
        self.assertEqual(len(diff["per_family"]), 4)
        self.assertEqual(summary["distinct_eval_pairs"], 132)
        self.assertEqual(summary["training"]["proxy-842"]["groups"], 48)

    def test_no_loss_uses_family_interval_for_related_targets(self):
        for seed in report.SEEDS:
            for row in self.files[f"draw-audit-{seed}.json"]["records"][50:]:
                # An apparent gain on three families, a loss on the fourth.
                row["siblings"] = [row["siblings"][0 if row["id"] < 62 else -1]] * 4
        target = self.summarize()["panels"]["target"]
        diff = target["differences"]["audit_vs_full"]
        self.assertGreaterEqual(diff["ci95"][0], 0)
        self.assertLess(diff["family_ci95"][0], 0)
        self.assertFalse(target["audit_lower_bound_nonnegative"])

    def test_reject_identity_or_batch_drift(self):
        train = self.files["train-proxy-841.json"]
        row = train["trace"][0]
        draw = self.files["draw-full-841.json"]
        grade = self.files["verify-841/065.json"]
        for obj, key, value in (
            (train, "hardware", [report.DEVICE]), (train, "weights_sha256", self.files["train-full-841.json"]["weights_sha256"]),
            (row, "groups", row["groups"][:1]), (row["groups"][1], "case", "wrong"),
            (row["groups"][1], "sources", []), (draw["records"][50], "seed", 128469),
            (draw["decoding"], "top_k", 21), (draw, "weights_sha256", None),
            (grade, "outcomes", {}), (grade, "seed", 842),
        ):
            with self.subTest(key=key), patch.dict(obj, {key: value}), self.assertRaises(ValueError):
                self.summarize()

    def test_isolated_retry_required_and_cross_seed_gpu_drift(self):
        doc = self.files["verify-841/016.json"]
        outcome = doc["outcomes"][report._sha("False")]
        outcome["test_errors"] = ["CUDA error: illegal memory access"]
        with self.assertRaisesRegex(ValueError, "fault recovery"):
            self.summarize()
        doc["faulted_batch"] = {h: v.copy() for h, v in doc["outcomes"].items()}
        stats = self.summarize()["evaluation"]["841"]
        self.assertEqual((stats["sessions"], stats["fault_retries"]), (68, [16]))
        outcome.update(n_pass=3, all_pass=True, test_errors=[])
        with self.assertRaisesRegex(ValueError, "Changed GPU grade"):
            self.summarize()
