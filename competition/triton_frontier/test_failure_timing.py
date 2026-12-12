"""Fixed-record tests for the diagnostic counters."""
import unittest

import numpy as np

from competition.audited_group_math import audit_corrected_advantage, group_advantage

from .failure_signal import errors
from .failure_timing import overlap_ns, union_ns


class TestDiagnostics(unittest.TestCase):
    def test_intervals_count_wall_time_once(self):
        spans = [(7, 11), (3, 7), (4, 5), (15, 21)]
        self.assertEqual(union_ns(spans), 14)
        self.assertEqual(overlap_ns((6, 18), spans), 8)
        self.assertEqual(overlap_ns((11, 15), spans), 0)
        self.assertEqual(overlap_ns(None, spans), 0)
        with self.assertRaises(ValueError):
            union_ns([(3, 2)])

    def test_uniformly_incorrect_labels_can_still_leave_no_preference(self):
        stats = errors([1] * 4, [0] * 4, np.zeros(4), 0.25)
        self.assertTrue(all(x == 0 for x in stats.values()))

    def test_exact_coin_expectation(self):
        for chance in (0.1, 0.25, 0.5):
            q, y = [1] * 4, [0, 0, 1, 0]
            cheap, truth = group_advantage(q, 0.01), group_advantage(y, 0.01)
            used = audit_corrected_advantage(cheap, truth, True, chance)
            np.testing.assert_allclose((1 - chance) * cheap + chance * used, truth)
            checked = errors(q, y, used, chance)
            unchecked = errors(q, y, cheap, chance)
            self.assertAlmostEqual(checked["coin_expected_error"],
                                   chance * checked["used_error"] + (1 - chance) * unchecked["used_error"])
