"""Regression tests for the finite-panel audit comparison."""

import unittest
from unittest.mock import patch

from . import gap_transfer_report as report


class TransferTest(unittest.TestCase):
    def test_one_bad_prompt(self):
        draws = {i: [{"digest": str(j), "source": "tl.sum(x, 0)" if not i and not j else "pass"} for j in range(8)]
                 for i in range(4)}
        q = {str(j): {"passed": True} for j in range(8)}
        cpus = {i: {k: {"outcomes": q, "elapsed": 1} for k in report.ARMS} for i in draws}
        gpus = {i: {"outcomes": {str(j): {"all_pass": bool(i or j)} for j in range(8)}, "elapsed": 4} for i in draws}
        plan = {k: {"check": [0]} for k in report.ARMS}
        with patch.object(report.study, "FAMILIES", [report.study.FAMILIES[0]]):
            result = report.summarize(draws, plan, cpus, gpus)["prefix"]
        self.assertEqual(result["arms"]["cheap"]["fp"], 1)
        self.assertEqual(result["arms"]["audit"]["errors"], 0)
        self.assertEqual(result["arms"]["reject"]["fn"], 0)
        self.assertFalse(result["criterion"])  # simple rejection was equally effective
        self.assertEqual(result["uniform"]["same_count_errors"], 0.75)
        self.assertEqual(result["uniform"]["uniform_count_tail"], 0.25)
        self.assertEqual(result["verifier_s"]["audit_total"], 8)
        self.assertEqual(result["arms"]["audit"]["forced_choice"], 1)

    def test_all_invalid_no_duplicates_dropped(self):
        row = report.breakdown([(7, ["same"] * 8, [True] * 8, [False] * 8)])
        self.assertEqual((row["errors"], row["distinct_errors"], row["bad_prompts"]), (8, 1, 1))
        self.assertEqual(row["forced_choice"], 0)
