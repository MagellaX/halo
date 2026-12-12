"""Offline checks for replay provenance, audit coins and group preference changes."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from competition.audited_group_math import audit_corrected_advantage, group_advantage
from competition.triton_frontier import allocation_signal as signal
from competition.triton_frontier import modal_allocation_replay as replay
from competition.triton_frontier.coverage_report import DEVICE, _read, _sha


def _fixture(arm):
    # The coin for this group is 0.610, between the two allocations.
    case = signal.training.case(32)
    audited, p = (True, 0.8) if arm == "center" else (False, 0.4)
    sources = ["tl.rsqrt(tl.sum(x))", "other"] * 2
    hashes = list(map(_sha, sources))
    q, y = [True] * 4, [False, True] * 2
    outcomes = {
        h: {"all_pass": passed, "n_tests": 3, "n_pass": 3 if passed else 2, "triton_launches": 3}
        for h, passed in zip(hashes, y, strict=True)
    }
    full = [
        {"reward": passed, "verdict": outcomes[h], "verifier_s": 0.25} for h, passed in zip(hashes, y, strict=True)
    ]
    group = {
        "arm": arm,
        "case": case["name"],
        "step": 1,
        "group": 0,
        "reward_objective": "coverage",
        "sources": sources,
        "source_hashes": hashes,
        "unique_sources": 2,
        "degenerate": False,
        "audit_probability": p,
        "audited": audited,
        "full_sessions": int(audited),
        "full_calls": 2 * int(audited),
        "full_batch_s": float(audited),
        "full": full if audited else [],
        "proxy": {
            "results": [{"passed": True, "error": None, "interpreted_launches": 1}] * 4,
            "test": {**signal.training.probe(case)[0], "rows": 4},
            "session_ok": True,
        },
        "corrected_advantage": audit_corrected_advantage(
            group_advantage(q, 0.01), group_advantage(y, 0.01), audited, p
        ).tolist(),
    }
    return group, outcomes


class TestAllocationSignal(unittest.TestCase):
    def test_preference_and_realized_error(self):
        for arm in ("center", "uniform"):
            g, outcomes = _fixture(arm)
            signal._validate_assignment(g, 841)
            _, _, counts = signal._measure(32, g, outcomes)
            self.assertEqual(counts["false_accepts"], 2)
            self.assertEqual((counts["caught"], counts["missed"]), (1, 0) if arm == "center" else (0, 1))
            ratio = 0.25**2 if arm == "center" else 1
            self.assertAlmostEqual(counts["used_error"], ratio * counts["proxy_error"])
            with patch.dict(g, audited=not g["audited"]), self.assertRaises(ValueError):
                signal._validate_assignment(g, 841)
        g, outcomes = _fixture("center")
        with patch.dict(g, corrected_advantage=[0.0] * 4), self.assertRaisesRegex(ValueError, "advantage"):
            signal._measure(32, g, outcomes)
        with patch.dict(g["full"][0], reward=True), self.assertRaisesRegex(ValueError, "GPU labels"):
            signal._measure(32, g, outcomes)

    def test_constant_labels_and_identical_programs(self):
        g, outcomes = _fixture("uniform")
        for verdict in outcomes.values():
            verdict.update(all_pass=False, n_pass=2)
        _, _, counts = signal._measure(32, g, outcomes)
        self.assertEqual((counts["false_accepts"], counts["different_advantages"]), (4, 0))
        g.update(
            sources=["x"] * 4,
            source_hashes=[_sha("x")] * 4,
            degenerate=True,
            unique_sources=1,
            audit_probability=0.0,
            proxy=None,
        )
        for arm in ("center", "uniform"):
            g["arm"] = arm
            signal._validate_assignment(g, 841)
            with patch.dict(g, audit_probability=0.1), self.assertRaises(ValueError):
                signal._validate_assignment(g, 841)

    def test_partial_cache_resume_and_origin_validation(self):
        g, outcomes = _fixture("center")
        groups = [(32, g), (32, _fixture("uniform")[0])]
        old, new = outcomes
        fresh = {
            "id": 32,
            "panel": signal.PANEL,
            "device": DEVICE,
            "outcomes": {new: outcomes[new]},
            "call": "test",
            "verifier_s": 1.0,
        }
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(signal, "ROOT", Path(temp)),
            patch.object(replay, "ROOT", Path(temp)),
            patch.object(signal, "entries", return_value=groups),
            patch.object(replay, "entries", return_value=groups),
            patch.object(replay.verifier, "_cache", return_value={old: (842, outcomes[old])}),
            patch.object(replay.verifier, "replay") as gpu,
            redirect_stdout(io.StringIO()),
        ):
            gpu.map.return_value = [fresh]
            replay.run_seed(841, "test")
            replay.run_seed(841, "test")
            gpu.map.assert_called_once_with([(32, {new: "other"})], order_outputs=False)
            report = signal.diagnose([841])
            self.assertEqual(report["replay"]["841"]["reused_from"], {"failure-v1/replay-842": 1})
            self.assertEqual(report["stats"]["center-center_triple"]["caught"], 1)
            self.assertEqual(report["stats"]["uniform-center_triple"]["missed"], 1)
            self.assertEqual(signal.cached_labels(843, 32)[new], ("allocation-v1/replay-841", outcomes[new]))
            path = signal.record_path(841, 32)
            record = _read(path)
            record["reused_from"][old] = "failure-v1/replay-841"
            path.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid reused"):
                signal.diagnose([841])
