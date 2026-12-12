"""Synthetic fixed-label fixtures for the held-out launch policy."""

import json
import unittest

from . import gap_panel as panel
from .gap_policy import FAST_REWARD, MASKS, analyze


def fixture():
    groups = []
    for i in range(panel.COUNT):
        item = panel.case(i)
        # The best action changes with shape, while every CPU label is equal.
        best = 0 if item["cols"] < 512 else 3
        values = [0.25] * 4
        values[best] = 1.0
        groups.append({
            "name": item["name"], "family": item["family"], "cpu_rewards": [0.25] * 4, "gpu_rewards": values,
            "metadata": {k: item[k] for k in ("id", "rows", "cols", "split")}, "cpu_s": 1, "gpu_s": 8,
        })
    return groups


class GapPolicyTest(unittest.TestCase):
    def test_learned_shape_rule_and_cost(self):
        groups = fixture()
        report = analyze(groups)
        self.assertEqual(report, analyze(reversed(groups)))
        json.dumps(report, allow_nan=False)
        training, overall = report["training"], report["overall"]
        self.assertEqual((training["n"], overall["test_groups"]), (96, 48))
        self.assertEqual(set(report["by_family"]), panel.HELD)
        self.assertEqual(training["q"], 0.375)
        self.assertEqual(training["audit_expected_s"], training["random_expected_s"])
        self.assertEqual(training["fixed_warps"], 1)
        arms = overall["arms"]
        self.assertEqual(arms["proxy"], arms["default"])
        self.assertEqual(arms["proxy"]["action_counts_by_warps"]["4"], 48 * MASKS)
        self.assertEqual(arms["fixed"]["mean_reward"], 0.625)
        self.assertEqual(arms["oracle"]["mean_reward"], 1.0)
        self.assertGreater(arms["full"]["fast_rate"], 0.9)
        self.assertGreater(arms["audit"]["mean_reward"], arms["fixed"]["mean_reward"])
        for record in report["seeds"]:
            self.assertLessEqual(record["audit_groups"], record["random_groups"])
            self.assertEqual(record["audit_s"], 96 + 8 * record["audit_groups"])
            self.assertEqual(record["random_s"], 8 * record["random_groups"])
            self.assertEqual(record["delta_vs_default"]["proxy"], 0)
        for paired in overall["paired"].values():
            self.assertEqual(paired["wins"] + paired["losses"] + paired["ties"], 48 * MASKS)

    def test_heldout_labels_and_costs_cannot_change_decisions(self):
        groups = fixture()
        before = analyze(groups)
        for g in groups:
            if g["metadata"]["split"] == "test":
                g.update(gpu_rewards=[0.25, 1, 0, 0.25], cpu_rewards=[0, 0.25, 0, 0], cpu_s=1e4)
        after = analyze(groups)
        self.assertEqual(before["training"], after["training"])
        for a, b in zip(before["seeds"], after["seeds"], strict=True):
            for key, choices in a["warps"].items():
                if key != "oracle":
                    self.assertEqual(choices, b["warps"][key])
            self.assertNotEqual(a["warps"]["oracle"], b["warps"]["oracle"])

    def test_exact_proxy_and_strict_threshold(self):
        groups = fixture()
        for g in groups:
            g.update(cpu_s=7, cpu_rewards=g["gpu_rewards"])
            if g["metadata"]["split"] == "test":
                g["gpu_rewards"] = [FAST_REWARD] * 4
        report = analyze(groups)
        self.assertEqual(report["training"]["q"], 1)
        for record in report["seeds"]:
            for arm in ("proxy", "audit", "random"):
                self.assertEqual(record["warps"][arm], record["warps"]["full"])
            self.assertEqual(record["random_groups"], 96)
        self.assertEqual(report["overall"]["arms"]["oracle"]["fast_rate"], 0)

    def test_reject_incomplete_or_contaminated_split(self):
        rows = fixture()
        for invalid in (rows[:-1], rows[1:] + rows[-1:]):
            with self.assertRaises(ValueError):
                analyze(invalid)
        for change in ({"family": "other"}, {"gpu_rewards": [0] * 3}, {"cpu_s": float("nan")},
                       {"metadata": {**rows[0]["metadata"], "split": "test"}}):
            with self.assertRaises(ValueError):
                analyze([{**rows[0], **change}, *rows[1:]])
