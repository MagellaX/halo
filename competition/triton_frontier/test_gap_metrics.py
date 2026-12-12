"""Small deterministic fixtures for paired verifier replay."""

import json
import unittest

from .gap_metrics import analyze


def fixture(name, **fields):
    return {"name": name, "family": "f", "cpu_rewards": [0.25] * 4, "gpu_rewards": [0.5, 0.5, 0, 0],
            "cpu_s": 1.0, "gpu_s": 8.0, "sources": ["a", "b", "c", "d"], **fields}


class GapMetricsTest(unittest.TestCase):
    def test_missed_signal_and_matched_cost(self):
        result = analyze([fixture("tie")])
        json.dumps(result, allow_nan=False)
        s = result["overall"]
        energy = (0.25 / ((1 / 12) ** 0.5 + 1e-4)) ** 2
        self.assertAlmostEqual(s["proxy_mse"], energy)
        self.assertEqual((s["missed_groups"], s["false_pass"], s["pairs"]["cpu_tie"]), (1, 2, 4))
        q = s["audit"]["0.25"]
        self.assertAlmostEqual(q["expected_mse"], 3 * energy)
        self.assertEqual(q["expected_s"], q["random_expected_s"])
        self.assertEqual(q["random_probability"], 0.375)
        self.assertAlmostEqual(q["random_expected_mse"], 5 * energy / 3)
        self.assertEqual(q["expected_reranked_winner_reward"], 0.3125)
        self.assertFalse(q["beats_random"])
        self.assertEqual(s["audit"]["0.5"]["expected_mse"], s["proxy_mse"])
        self.assertFalse(s["audit"]["0.5"]["beats_proxy"])

    def test_identity_and_flat_groups(self):
        rows = [
            fixture("skip", sources=["x"] * 4, gpu_s=0, cpu_s=0, family="repeated"),
            fixture("spurious", cpu_rewards=[0, 0.25, 0, 0.25], gpu_rewards=[0] * 4),
            fixture("flat", gpu_rewards=[0.75] * 4),
            fixture("swap", cpu_rewards=[0, 0, 0.25, 0.25]),
        ]
        result = analyze(rows)
        s = result["overall"]
        self.assertEqual([s[k + "_groups"] for k in ("identical", "eligible", "gpu_flat", "both_flat", "spurious")],
                         [1, 3, 2, 1, 1])
        self.assertEqual((s["pairs"]["reversed"], s["pairs"]["gpu_tie"], s["false_fail"]), (4, 4, 2))
        self.assertEqual(sum(s["pairs"].values()), 18)
        self.assertIsNone(result["by_family"]["repeated"]["proxy_mse"])
        self.assertEqual(s["gpu_s"], 24)
        self.assertEqual(result, analyze(reversed(rows)))

    def test_realized_selection_and_cost_cap(self):
        rows = [fixture(str(i), cpu_s=7) for i in range(20)]
        report = analyze(rows)
        q = report["overall"]["audit"]["0.25"]
        n = q["audited_groups"]
        self.assertTrue(0 < n < len(rows))
        self.assertEqual(q["realized_s"], 7 * len(rows) + 8 * n)
        self.assertAlmostEqual(q["realized_mse"], report["overall"]["proxy_mse"] * (1 + 8 * n / len(rows)))
        self.assertEqual((q["random_probability"], q["random_realized_mse"]), (1, 0))
        self.assertLess(q["random_expected_s"], q["expected_s"])

    def test_near_tie_floor_and_source_identity(self):
        row = fixture("floor", cpu_s=0, gpu_rewards=[0.5, 0.5, 0.501, 0.501], sources=["a", "a", "b", "b"])
        result = analyze([row])
        self.assertAlmostEqual(result["overall"]["proxy_mse"], (0.0005 / 0.0101) ** 2)
        for invalid in ([], [row, row], [fixture("bad", sources=["a", "b", "a", "b"])],
                        [fixture("bad", gpu_s=0)], [fixture("bad", cpu_s=float("nan"))],
                        [fixture("bad", cpu_rewards=[0] * 3)], [fixture("bad", gpu_rewards=[float("nan")] * 4)]):
            with self.assertRaises(ValueError):
                analyze(invalid)

    def test_proxy_keeps_all_information(self):
        s = analyze([fixture("same", cpu_rewards=[0.5, 0.5, 0, 0])])["overall"]
        self.assertEqual(s["proxy_mse"], 0)
        self.assertTrue(s["audit"]["0.25"]["beats_random"])
        self.assertEqual(s["audit"]["0.5"]["realized_mse"], 0)
