"""Fixture-only checks for the sibling-task GPU replay accounting."""

import unittest

from .countertest import PANEL_SHA, numeric, request_digest, summarize


class Countertest(unittest.TestCase):
    def setUp(self):
        self.v = {"n_tests": 3, "n_pass": 3, "error": None, "test_errors": [], "all_pass": True,
                  "triton_launches": 3, "gate": "triton-v2-cudagraph", "benchmark_baseline": "eager"}
        self.requests = {"pair_01_control": {"x": "a"}}
        self.call = {"target": "pair_01_control", "panel_sha256": PANEL_SHA, "device": "NVIDIA H200",
                     "call_id": "a", "elapsed_s": 1.0, "outcomes": {"x": self.v}}
        self.archive = {"calls": [self.call], "request_sha256": request_digest(self.requests),
                        "panel_sha256": PANEL_SHA}
        self.draw = {"run": "audit-731", "family": "test", "side": "changed", "target": "pair_01_control",
                     "own_pass": False, "peer_pass": True, "same_source": False, "numeric": True, "digest": "x"}

    def test_unique_replays_keep_all_draws(self):
        rows = [self.draw, {**self.draw, "run": "audit-732", "same_source": True},
                {**self.draw, "numeric": False}, {**self.draw, "numeric": False, "own_pass": True}]
        report = summarize(self.requests, rows, self.archive)
        self.assertEqual(report["unique_task_source_checks"], 1)
        self.assertEqual(report["by_policy"]["audit"]["changed"], {
            "draws": 4, "failed": 3, "numeric_failure": 2, "other_task_passed": 2,
            "same_source_as_peer": 1, "other_task_passed_and_peer_correct": 2,
        })

    def test_require_clean_numerical_miss(self):
        miss = {**self.v, "n_pass": 0, "all_pass": False}
        self.assertTrue(numeric(miss))
        self.assertFalse(numeric(self.v))
        for invalid in ({"triton_launches": 2}, {"error": "bad"}, {"test_errors": ["bad"]}, {"n_tests": 2}):
            self.assertFalse(numeric({**miss, **invalid}))

    def test_reject_missing_or_invalid_checks(self):
        for bad in ({"calls": []}, {"calls": [self.call] * 2}, {"request_sha256": "wrong"},
                    {"calls": [{**self.call, "target": "pair_00_control"}]}):
            with self.assertRaises(ValueError):
                summarize(self.requests, [self.draw], {**self.archive, **bad})
        self.v["n_pass"] = 2
        with self.assertRaises(ValueError):
            summarize(self.requests, [self.draw], self.archive)
