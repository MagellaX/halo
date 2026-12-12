"""Offline negative controls for paired regression scoring."""

from __future__ import annotations

from unittest import TestCase

from .analyze_regression import discordance, pair, regrade


class PairedRegressionTests(TestCase):
    def test_pair_accounting(self):
        left = {str(i): {"passed": x, "truncated": i == 0} for i, x in enumerate((False, True, True, False))}
        right = {str(i): {"passed": x, "truncated": i == 1} for i, x in enumerate((True, False, True, False))}
        result = pair(left, right, list(left), independent=True)
        self.assertEqual(result["delta"], 0)
        self.assertEqual(result["both_pass"], 1)
        self.assertEqual(result["both_fail"], 1)
        self.assertEqual(result["gained_ids"], ["0"])
        self.assertEqual(result["lost_ids"], ["1"])
        self.assertEqual(result["gains_from_truncation"], 1)
        self.assertEqual(result["losses_to_truncation"], 1)
        self.assertEqual(result["mcnemar_exact_descriptive_p"], 1)
        self.assertIsNone(pair(left, right, list(left), independent=False)["mcnemar_exact_descriptive_p"])
        self.assertIsNone(discordance(0, 0))
        self.assertAlmostEqual(discordance(0, 5), 1 / 16)

    def test_regrade_and_corruption(self):
        case = {"id": "knowledge-00001", "kind": "subject", "domain": "knowledge", "target": "A"}
        row = {**case, "passed": True, "truncated": False, "output": "A",
               "generated_tokens": 1, "prompt_sha256": "e" * 64}
        self.assertEqual(regrade([row], [case]), {row["id"]: row})
        for change in ({"id": "x"}, {"kind": "other"}, {"output": "B"}, {"truncated": True},
                       {"passed": False}, {"generated_tokens": 16}, {"prompt_sha256": "e"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                regrade([{**row, **change}], [case])
        with self.assertRaises(ValueError):
            regrade([], [case])
        with self.assertRaises(ValueError):
            regrade([row, row], [case, case])
