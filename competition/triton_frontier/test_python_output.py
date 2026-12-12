"""Check the data-only CRUXEval grader without executing model output."""

import unittest

from .python_output import grade, panel


class OutputTests(unittest.TestCase):
    def test_parse_only(self):
        self.assertTrue(grade({"output": "['x', 3]"}, ' [ "x", 3 ] ', False)["passed"])
        for response in ("3*2", "6, 'a'", "f(3)", "6.0", "print(6)", "Answer: 6", "True", "6 " * 5000):
            self.assertFalse(grade({"output": "6"}, response, False)["passed"])
        self.assertFalse(grade({"output": "6"}, "6", True)["passed"])

    def test_nested_types_and_keys(self):
        self.assertTrue(grade({"output": "{1:-2, 2:None}"}, "{2:None,1:-2}", False)["passed"])
        self.assertFalse(grade({"output": "{'a': [True]}"}, "{'a':[1]}", False)["passed"])
        self.assertFalse(grade({"output": "(1, 2)"}, "[1, 2]", False)["passed"])

    def test_refuse_other_data(self):
        with self.assertRaises(ValueError):
            panel(b'{"id":"sample_0"}')
