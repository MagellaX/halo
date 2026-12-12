"""Synthetic tests for the frozen code selector, without executing candidate code."""

import json
import unittest

from . import gap_panel as panel
from .gap_ranker import FAST_REWARD, KINDS, MASKS, analyze


def fixture():
    rows = []
    for i in range(panel.COUNT):
        item = panel.case(i)
        for kind in KINDS:
            rows.append({
                "name": f"{i}/{kind}", "family": item["family"], "kind": kind,
                "metadata": {k: item[k] for k in ("id", "rows", "cols", "split")},
                "programs": ["x = tl.sum(z)", "x = tl.load(p)", "x = tl.exp(x)", "syntax error!"],
                "cpu_rewards": [0.25] * 4, "gpu_rewards": [1, 0, 0, 0], "cpu_s": 1, "gpu_s": 12,
                "repeats": {"retest1": [1, 0, 0, 0], "retest2": [0.5, 0, 0, 0]},
            })
    return rows


class RankerTest(unittest.TestCase):
    def test_signal_mask_and_deployment_cost(self):
        rows = fixture()
        result = analyze(rows)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result, analyze(reversed(rows)))
        training, overall = result["training"], result["overall"]
        self.assertEqual((training["n"], overall["test_groups"]), (192, 96))
        self.assertEqual(training["q"], 0.375)
        expected = training["expected_s"]
        self.assertEqual((expected["audit"], expected["random"]), (864, 864))
        self.assertEqual((expected["cpu"], expected["proxy"]), (96, 288))
        self.assertEqual(set(result["by_family"]), panel.HELD)
        arms = overall["arms"]
        self.assertEqual(arms["audit"]["retest_means"], [1, 0.5])
        self.assertEqual(arms["cpu"]["mean_reward"], 0.1875)
        self.assertEqual(arms["cpu"], arms["proxy"])
        self.assertEqual(arms["full_static"], arms["random"])
        self.assertEqual(overall["paired"]["audit_vs_cpu"]["wins"], MASKS * 96)
        for seed in result["seeds"]:
            self.assertEqual(seed["audit_groups"] % 2, 0)
            self.assertEqual(seed["random_groups"] % 2, 0)
            self.assertLessEqual(seed["audit_groups"], seed["random_groups"])
            self.assertEqual(seed["audit_s"], 288 + 12 * seed["audit_groups"])
            self.assertEqual(seed["random_s"], 12 * seed["random_groups"])

    def test_independent_test_grades_only(self):
        rows = fixture()
        result = analyze(rows)
        for row in rows:
            if row["metadata"]["split"] == "test":
                del row["gpu_rewards"]
            else:
                del row["repeats"]
        self.assertEqual(result, analyze(rows))
        for row in rows:
            if row["metadata"]["split"] == "test":
                row["repeats"] = {"retest1": [0, 1, 0, 0], "retest2": [0, 1, 0, 0]}
        after = analyze(rows)
        self.assertEqual(after["training"], result["training"])
        self.assertEqual(after["overall"]["arms"]["audit"]["mean_reward"], 0)

    def test_static_only_cannot_see_cpu(self):
        rows = fixture()
        for row in rows:
            row.update(programs=[f"z = tl.sum(a{i})" for i in range(4)], cpu_rewards=[0.25, 0, 0, 0], cpu_s=8)
        result = analyze(rows)
        self.assertEqual(result["training"]["q"], 1)
        arms = result["overall"]["arms"]
        self.assertEqual(arms["random"], arms["uniform"])
        self.assertEqual(arms["full_static"], arms["uniform"])
        self.assertEqual(arms["proxy"]["mean_reward"], 0.75)
        self.assertEqual(arms["cpu"], arms["audit"])

    def test_zeros_are_retained_and_threshold_is_strict(self):
        rows = fixture()
        for row in rows:
            row.update(cpu_rewards=[0] * 4, repeats={"retest1": [FAST_REWARD] * 4, "retest2": [0] * 4})
        report = analyze(rows)
        self.assertEqual(report["overall"]["test_groups"], 96)
        for arm in report["overall"]["arms"].values():
            self.assertAlmostEqual(arm["mean_reward"], FAST_REWARD / 2)
            self.assertEqual(arm["fast_rate"], 0)

    def test_bad_source_and_split(self):
        rows = fixture()
        for override in ({"metadata": {**rows[0]["metadata"], "split": "test"}}, {"kind": "draw1"},
                         {"sources": ["wrong"] * 4}, {"cpu_s": 0}, {"programs": [""]}):
            with self.assertRaises(ValueError):
                analyze([{**rows[0], **override}, *rows[1:]])
