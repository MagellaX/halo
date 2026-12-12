"""Metadata checks for H200 reuse, checkpoint identity and paired cluster estimates."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from . import allocation_report as report
from .coverage_report import _sha
from .test_failure_report import _archive, _training

OLD = Path("failure-v1")
NEW = Path("allocation-v1")


class AllocationTest(unittest.TestCase):
    def setUp(self):
        self.files = {OLD / path: doc for path, doc in _archive().items()}
        for seed in report.SEEDS:
            for arm in report.prior.ARMS:
                self.files[OLD / f"train-{arm}-{seed}.json"]["manifest"]["selection"] = {"selected": 48}
            for arm in report.ARMS:
                key = f"{arm}-{seed}"
                train = _training(arm, seed)
                path = report.checkpoint(arm, seed)
                train["result"]["checkpoint"] = path
                train["snapshots"] = {"24": {"path": path, "sha256": train["weights_sha256"]},
                                      "12": {"sha256": _sha(f"half-{key}")}}
                train["manifest"]["selection"] = {"selected": 48}
                self.files[NEW / f"train-{key}.json"] = train
                doc = deepcopy(self.files[OLD / f"draw-full-{seed}.json"])
                doc.update(key=key, weights_sha256=train["weights_sha256"])
                self.files[NEW / f"draw-{key}.json"] = doc
                if arm == "center":
                    for row in doc["records"][50:]:
                        row["siblings"] = [row["siblings"][0 if row["id"] < 62 else -1]] * 4
                # One new pair repeated in both arms and across seeds.
                doc["records"][0]["siblings"] = [{"source": "new", "digest": _sha("new"), "truncated": False}] * 4
            self.files[NEW / f"verify-{seed}/000.json"] = {
                **self.files[OLD / f"verify-{seed}/000.json"],
                "outcomes": {_sha("new"): {"all_pass": True, "n_pass": 3, "n_tests": 3, "triton_launches": 3}},
            }

        def read_bytes(path):
            return json.dumps(self.files[path]).encode()

        def glob(folder, pattern):
            return [p for p in self.files if p.parent == folder and p.match(pattern)]

        self.enterContext(patch.object(Path, "read_bytes", read_bytes))
        self.enterContext(patch.object(Path, "glob", glob))

    def summarize(self):
        study = report.Evaluation(NEW, OLD)
        for seed in report.SEEDS:
            self.files.setdefault(NEW / f"plan-{seed}.json", study.plan(seed)[1])
        return report.build_report(NEW, report.SEEDS, OLD)

    def test_union_multiplicity_and_family_interval(self):
        result = self.summarize()
        json.dumps(result, allow_nan=False)
        self.assertEqual((result["cache_pairs"], result["distinct_new_pairs"]), (132, 1))
        for stats in result["evaluation"].values():
            self.assertEqual((stats["sessions"], stats["fresh_pairs"], stats["reused_pairs"]), (1, 1, 130))
        external = result["panels"]["external"]
        self.assertEqual(external["totals"]["center"]["correct"], 3 * (4 + 17 * 2))
        self.assertEqual(external["totals"]["warm"]["draws"], 72)
        self.assertEqual(external["totals"]["uniform"]["draws"], 216)
        self.assertEqual(len(external["differences"]), 15)
        target = result["panels"]["target"]
        self.assertEqual(target["no_loss_interval"], "family_ci95")
        self.assertEqual(len(target["family_counts"]), 4)
        self.assertEqual(target["totals"]["center"]["correct"], 144)
        self.assertTrue(target["center_matches_or_exceeds_full"])
        self.assertFalse(target["center_lower_bound_nonnegative"])
        for name in ("center_vs_full", "center_vs_uniform"):
            diff = target["differences"][name]
            self.assertEqual(diff["per_seed"], {"841": 0.25, "842": 0.25, "843": 0.25})
            self.assertGreaterEqual(diff["ci95"][0], 0)
            self.assertLess(diff["family_ci95"][0], 0)
        self.assertEqual(target["differences"]["center_vs_proxy"]["delta"], 0.5)

    def test_cache_requires_same_case_and_source(self):
        with patch.object(report, "_engine_sha", return_value=_sha("changed")), self.assertRaisesRegex(
            ValueError, "Changed verifier"
        ):
            report.Evaluation(NEW, OLD)
        # The same digest in case 1 may not consume a grade recorded only for case 0.
        doc = self.files[NEW / "draw-center-841.json"]
        doc["records"][1]["siblings"] = doc["records"][0]["siblings"]
        fresh, _ = report.Evaluation(NEW, OLD).plan(841)
        self.assertEqual(fresh, {0: {_sha("new"): "new"}, 1: {_sha("new"): "new"}})

    def test_checkpoint_and_prompt_identity(self):
        train = self.files[NEW / "train-center-841.json"]
        draw = self.files[NEW / "draw-center-841.json"]
        for entry, key, value in (
            (train, "weights_sha256", _sha("wrong")), (train["snapshots"]["24"], "sha256", _sha("wrong")),
            (train["result"], "checkpoint", report.prior.checkpoint("center", 841)),
            (train["trace"][0]["groups"][0], "case", "changed"), (train["manifest"], "selection", {}),
            (draw, "weights_sha256", _sha("wrong")), (draw["records"][0], "prompt_sha256", _sha("wrong")),
        ):
            with self.subTest(key=key), patch.dict(entry, {key: value}), self.assertRaises(ValueError):
                report.Evaluation(NEW, OLD).plan(841)

    def test_mixed_grades_and_missing_recovery(self):
        grade = self.files[NEW / "verify-842/000.json"]
        verdict = grade["outcomes"][_sha("new")]
        verdict.update(all_pass=False, n_pass=1, test_errors=["CUDA error"])
        with self.assertRaisesRegex(ValueError, "fault recovery"):
            self.summarize()
        grade["faulted_batch"] = deepcopy(grade["outcomes"])
        with self.assertRaisesRegex(ValueError, "Changed GPU grade"):
            self.summarize()
        verdict.update(all_pass=True, n_pass=3, test_errors=[])
        self.assertEqual(self.summarize()["evaluation"]["842"]["sessions"], 2)

    def test_archived_grade_conflict_and_stale_provenance(self):
        doc = self.files[OLD / "verify-843/000.json"]
        with (
            patch.dict(doc["outcomes"][_sha("False")], all_pass=True, n_pass=3),
            self.assertRaisesRegex(ValueError, "Changed GPU grade"),
        ):
            report.Evaluation(NEW, OLD)
        self.summarize()
        doc["call"] = "changed provenance"
        with self.assertRaisesRegex(ValueError, "verification plan"):
            self.summarize()

    def test_all_cached_no_new_session(self):
        for arm in report.ARMS:
            doc = self.files[NEW / f"draw-{arm}-841.json"]
            doc["records"][0]["siblings"] = doc["records"][1]["siblings"]
        del self.files[NEW / "verify-841/000.json"]
        result = self.summarize()
        self.assertEqual(result["evaluation"]["841"]["sessions"], 0)
        self.assertEqual(result["evaluation"]["841"]["fresh_pairs"], 0)
