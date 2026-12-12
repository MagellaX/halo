"""Offline checks for held-out IDs, unchanged batches and the secondary parser."""

from __future__ import annotations

from unittest import TestCase

from . import math_confirmation as confirm
from . import regression_suite as suite


class MathConfirmationTests(TestCase):
    def test_delimiters_are_the_only_relaxation(self):
        row = {"domain": "math", "target": "770"}
        for text in ["#### 770", "work\n####770.00", "#### +770"]:
            result = confirm.grade(row, text, False)
            self.assertTrue(result["passed"] and result["alternate_passed"])
            self.assertFalse(result["trailing_delimiter"])
        for text in ["####770####", "work\n#### 770 ####", "#### +770.00####"]:
            result = confirm.grade(row, text, False)
            self.assertFalse(result["passed"])
            self.assertTrue(result["alternate_passed"] and result["trailing_delimiter"])
        for text in ["#### 771 ####", "770", "reasoning #### 770 ####", "####770#####", "####770\n####",
                     "#### 770 #### then", "#### 77,0 ####", "#### 770 ####\n#### 769"]:
            result = confirm.grade(row, text, False)
            self.assertFalse(result["passed"] or result["alternate_passed"])
        for text in ["####770", "####770####"]:
            result = confirm.grade(row, text, True)
            self.assertFalse(result["passed"] or result["alternate_passed"])

    def test_sharding_keeps_batches_intact(self):
        original = sorted(range(1319), key=lambda i: suite.rank("gsm8k", i))[:96]
        rows = confirm.indices()[96:]
        self.assertFalse(set(original) & set(rows))
        self.assertEqual(len(set(rows)), 1223)
        self.assertEqual(set(original + rows), set(range(1319)))
        for count in (1, 2, 3, 4, 8, 77):
            shards = [confirm.select_shard(rows, count, i) for i in range(count)]
            self.assertEqual(sorted(i for group in shards for i in group), sorted(rows))
            for j in range(77):
                start = j // count * 16
                self.assertEqual(shards[j % count][start:start + 16], rows[j * 16:j * 16 + 16])
        with self.assertRaises(ValueError):
            confirm.select_shard(rows, 3, 3)

    def test_incorrect_and_truncated_wrappers_do_not_count_as_recovered(self):
        row = {"domain": "math", "target": "5"}
        records = [{**confirm.grade(row, value, cut), "truncated": cut} for value, cut in [
            ("####5", False), ("####5####", False), ("####6####", False), ("####5####", True),
        ]]
        self.assertEqual(confirm.summarize(records), {"n": 4, "passed": 1, "alternate_passed": 2,
                                                      "trailing_delimiter": 3, "delimiter_recovered": 1,
                                                      "truncated": 1})
