"""Verify the coverage estimator and trace accounting without starting a model or a verifier."""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import rl_trainer as rl
from .analyze_rl_trace import analyze


class CoverageTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.trace = self.root / "trace.jsonl"
        shape = {"rows": 256, "cols": 173, "seed": 8}
        self.spec = {"tests": [shape]}
        self.task = {"tests": [{**shape, "cols": c} for c in (64, 173, 261)], "benchmarks": []}
        for name, text in {
            "task.py": "types", "task.yml": json.dumps(self.task), "reference.py": "truth",
            "stress.yml": json.dumps(self.spec), "stress_reference.py": "stress",
        }.items():
            (self.root / name).write_text(text, encoding="utf-8")
        self.sources = ["tl.sum(x, 0)", "y", "tl.sum(x, 0)", "z"]
        self.probe = {
            "session_ok": True, "wall_s": 0.5, "test": {**shape, "rows": 4},
            "results": [{"passed": flag, "error": None, "interpreted_launches": 1} for flag in (True, False, False)],
        }
        self.truth = [{"all_pass": n == 3, "n_tests": 3, "n_pass": n, "triton_launches": 3} for n in (1, 3, 3)]
        self.truth[-1]["triton_launches"] = 0

    def grade(self, arm, audit=False, objective="coverage"):
        trainer = object.__new__(rl.TritonFrontierTrainer)
        trainer.arm, trainer.reward_objective, trainer.sandbox = arm, objective, object()
        trainer.args, trainer.state = SimpleNamespace(seed=31), SimpleNamespace(global_step=0)
        trainer.async_config = SimpleNamespace(train_on_sampled_tokens=True)
        siblings = []
        for source in self.sources:
            info = {"case_dir": str(self.root), "context": {"case": "example", "split": "train"},
                    "kernel_source": source, "kernel_source_sha256": hashlib.sha256(source.encode()).hexdigest()}
            trajectory = SimpleNamespace(info=info, messages=[SimpleNamespace(role="assistant", token_ids=[1])])
            siblings.append(SimpleNamespace(counts_toward_baseline=True, trajectory=trajectory))
        with (
            patch.dict(os.environ, HALO_TRITON_TRACE=str(self.trace)),
            patch.object(rl.DistributedAsyncEnvironmentalGRPOTrainer, "_build_training_tensors",
                         return_value={"advantages": rl.torch.zeros(4)}),
            patch.object(rl, "run_triton_verifier_many", return_value=(self.truth, 2.0)) as gpu,
            patch.object(rl, "run_interpreter_proxy", return_value=self.probe) as cpu,
            patch.object(rl, "audit_coin", return_value=audit) as coin,
        ):
            batch = trainer._build_training_tensors(siblings, "cpu", "train", 0, None)
        self.gpu, self.cpu, self.coin = gpu, cpu, coin
        self.rewards = [s.total_reward for s in siblings]
        group = json.loads(self.trace.read_text(encoding="utf-8").splitlines()[-1])["groups"][0]
        np.testing.assert_allclose(batch["advantages"].tolist(), group["corrected_advantage"], atol=1e-6)
        return group

    def test_full_deduplicates_and_charges_one_session(self):
        row = self.grade("full")
        self.cpu.assert_not_called()
        self.gpu.assert_called_once()
        self.assertEqual(self.gpu.call_args.kwargs["submissions"], ["tl.sum(x, 0)", "y", "z"])
        self.assertEqual(self.gpu.call_args.kwargs["reference_src"], "truth")
        self.assertEqual(self.rewards, [0, 1, 0, 0])
        self.assertEqual((row["full_calls"], row["full_sessions"], row["full_batch_s"]), (3, 1, 2))
        self.assertEqual(sum(item["verifier_s"] for item in row["full"]), 2)
        self.assertEqual(analyze(self.trace)["summed_verifier_s"], 2)

    def test_proxy_uses_stress_and_restores_multiplicity(self):
        row = self.grade("proxy")
        self.gpu.assert_not_called()
        self.coin.assert_not_called()
        self.cpu.assert_called_once()
        params = self.cpu.call_args.kwargs
        self.assertEqual(params["submissions"], ["tl.sum(x, 0)", "y", "z"])
        self.assertEqual((params["reference_src"], json.loads(params["task_yml"])), ("stress", self.spec))
        self.assertEqual(self.rewards, [1, 0, 1, 0])
        np.testing.assert_allclose(row["corrected_advantage"], rl.group_advantage(self.rewards))
        self.assertEqual(analyze(self.trace)["summed_verifier_s"], 0.5)

    def test_high_risk_corrects_normalized_group(self):
        row = self.grade("audit", audit=True)
        self.coin.assert_called_once_with(31, 0, 0, "example", 0.60)
        proxy = rl.group_advantage([1, 0, 1, 0])
        truth = rl.group_advantage([0, 1, 0, 0])
        np.testing.assert_allclose(row["corrected_advantage"], proxy + (truth - proxy) / 0.60)
        self.assertEqual(analyze(self.trace)["summed_verifier_s"], 2.5)

    def test_failed_risky_candidate_does_not_raise_probability(self):
        self.probe["results"][0]["passed"] = False
        self.probe["results"][1]["passed"] = True
        row = self.grade("audit")
        self.coin.assert_called_once_with(31, 0, 0, "example", 0.10)
        self.gpu.assert_not_called()
        np.testing.assert_allclose(row["corrected_advantage"], rl.group_advantage([0, 1, 0, 0]))

    def test_masked_centering(self):
        masked = "x = tl.where(mask, x, 0.)\nmean = tl.sum(x, 0) / N\n"
        self.assertTrue(rl._coverage_risk(masked + "a = (x - mean) * tl.rsqrt(v)"))
        self.assertTrue(rl._coverage_risk(masked + "a = (x - tl.sum(x, 0) / N) * tl.rsqrt(v)"))
        self.assertFalse(rl._coverage_risk(masked + "a = x * tl.rsqrt(v)"))
        self.assertFalse(rl._coverage_risk(masked + "a = x - mean"))

    def test_identical_group_needs_no_session(self):
        self.sources = ["x"] * 4
        row = self.grade("audit")
        self.cpu.assert_not_called()
        self.gpu.assert_not_called()
        self.coin.assert_not_called()
        self.assertEqual(row["corrected_advantage"], [0] * 4)
        self.assertEqual(row["full_sessions"], 0)

    def test_incomplete_sessions_are_not_training_labels(self):
        self.probe["session_ok"] = False
        with self.assertRaisesRegex(RuntimeError, "stress probe"):
            self.grade("proxy")
        self.truth[0]["n_tests"] = 0
        with self.assertRaisesRegex(RuntimeError, "GPU verdict"):
            self.grade("full")
        self.truth[0].update(n_tests=3, test_errors=["CUDA out of memory"])
        with self.assertRaisesRegex(RuntimeError, "infrastructure"):
            self.grade("full")
        self.assertFalse(self.trace.exists())

    def test_previous_proxy_keeps_original_scale_and_unbatched_draw_count(self):
        self.probe["results"].insert(2, self.probe["results"][0])
        row = self.grade("proxy", objective="compiled2")
        self.assertEqual(self.rewards, [0.25, 0, 0.25, 0])
        self.assertEqual(self.cpu.call_args.kwargs["submissions"], self.sources)
        self.assertEqual(self.cpu.call_args.kwargs["reference_src"], "truth")
        self.assertNotIn("full_batch_s", row)
