"""Regression tests for reporting the contribution of audits."""

import unittest

from .gap_decisions import direct
from .gap_followup import opportunity
from .gap_repair import repair, softmax


class TestFollowup(unittest.TestCase):
    def test_repeat_loss(self):
        rows = [{"metadata": {"id": i, "split": "test"}, "family": "example", "name": str(i),
                 "cpu_rewards": [0.25, 0.25, 0, 0], "gpu_rewards": [1, 0.5, 0, 0],
                 "sources": list("abcd"), "cpu_s": 1, "gpu_s": 4,
                 "repeats": {"retest1": [0.25, 1, 0, 0], "retest2": [0.25, 1, 0, 0]}} for i in range(4)]
        d = direct(rows)["arms"]
        self.assertLess(d["targeted"]["independent_reward"], d["cpu_only"]["independent_reward"])
        self.assertEqual(d["targeted"]["seconds"], d["gpu_only_matched"]["seconds"])
        self.assertEqual(opportunity(rows)["all"]["targeted"], d["targeted"]["independent_reward"])

    def test_edits_idempotent(self):
        body = "def f():\n    valid = col < COLS\n    z = x + 0.51 * residual\n"
        center = body + "    z = z - tl.sum(z, 0) / COLS\n    m = tl.rsqrt(z)\n"
        prob = body + "    m = tl.sum(tl.exp(z - tl.max(z, 0)), 0)\n"
        for edit, source in ((repair, center), (softmax, prob)):
            self.assertIn("tl.where(valid,", edit(source))
            self.assertIsNone(edit(edit(source)))
        self.assertIsNone(repair(prob))
        self.assertIsNone(softmax(center))
