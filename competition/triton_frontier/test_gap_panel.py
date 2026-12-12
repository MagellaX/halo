"""Study identity and disjointness fixtures. Generated Triton runs on Modal only."""

import ast
import unittest
from collections import Counter

from . import gap_panel as panel


class PanelTest(unittest.TestCase):
    def test_study_identity(self):
        self.assertEqual(panel.panel_sha(), "4a5b3b3646b20b83c439f0599fefa228587dba3000d4d8ff43e9b09ff0db19c9")
        items = [panel.case(i) for i in range(panel.COUNT)]
        self.assertEqual(len({i["prompt_sha256"] for i in items}), 144)
        self.assertEqual(Counter(i["split"] for i in items), {"train": 96, "test": 48})
        self.assertFalse({i["family"] for i in items if i["split"] == "train"} & panel.HELD)
        for i in items:
            shape = i["task"]["tests"][1]
            self.assertEqual(shape["cols"] % 2, 1)
            self.assertEqual(shape["cols"], i["cols"])
            self.assertEqual(i["task"]["benchmarks"], i["task"]["tests"][1:])
            self.assertGreater(i["task"]["tests"][-1]["cols"], shape["cols"])
            self.assertEqual(i["reference"].count('TEST_DEVICE = "cuda"'), 1)
            ast.parse(i["reference"])

    def test_controlled_variants(self):
        for i in range(panel.COUNT):
            item = panel.case(i)
            bank = panel.candidates(item)
            self.assertEqual(bank["precision"][0], item["teacher"])
            for warp, src in zip(panel.WARPS, bank["launch"], strict=True):
                self.assertEqual(src.replace(f", num_warps={warp}", ""), item["teacher"])
            for src in bank["precision"]:
                ast.parse(src)
