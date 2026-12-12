"""Offline grading and provenance checks, with no model or network access."""

from __future__ import annotations

from unittest import TestCase

from .regression_suite import SIZES, canonical, checked_rows, grade, instructions, summarize, tool_panel, tools_for


class RegressionTests(TestCase):
    def test_math_requires_a_final_value(self):
        row = {"domain": "math", "target": "1200"}
        self.assertTrue(grade(row, "A calculation.\n#### 1,200.00"))
        self.assertFalse(grade(row, "1200 is an intermediate value.\n#### 1100"))
        self.assertFalse(grade(row, "#### 12,00"))
        self.assertFalse(grade(row, "#### 1200\nextra words"))
        self.assertFalse(grade(row, "1200"))
        self.assertFalse(grade({"domain": "knowledge", "target": "C"}, "C or B"))

    def test_generated_probes(self):
        tasks = instructions() + tool_panel()
        self.assertEqual(len(tasks), SIZES["instruction"] + SIZES["tools"])
        self.assertEqual(len({row["prompt"] for row in tasks}), len(tasks))
        for row in tasks:
            target = row["target"]
            output = target if isinstance(target, str) else canonical(target)
            if row["domain"] == "tools" and isinstance(target, dict):
                idx = int(row["id"].split("-")[1])
                schemas = {s["function"]["name"]: s["function"]["parameters"] for s in tools_for(idx)}
                self.assertEqual(set(schemas[target["name"]]["required"]), set(target["arguments"]))
                output = "<tool_call>" + output + "</tool_call>"
            self.assertTrue(grade(row, output))
            self.assertFalse(grade(row, output + "\nextra commentary"))

    def test_tool_syntax_and_types(self):
        row = {"domain": "tools", "target": {"name": "search", "arguments": {"limit": 1}}}
        call = '<tool_call>{"arguments":{"limit":1},"name":"search"}</tool_call>'
        self.assertTrue(grade(row, call))
        self.assertFalse(grade(row, call + call))
        self.assertFalse(grade(row, call.replace("1", "true")))
        self.assertFalse(grade(row, call.replace("1", '2,"limit":1')))
        self.assertFalse(grade(row, call.replace("1", '1,"description":"x"')))

    def test_incomplete_panel_and_measurements_fail(self):
        with self.assertRaises(ValueError):
            checked_rows(b'{"domain":"math"}')
        with self.assertRaises(ValueError):
            summarize([])
