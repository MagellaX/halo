"""Deterministic synthetic archives for the paired coverage report."""

import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from . import coverage_report as report


def _verdict(passed):
    return {"all_pass": passed, "n_pass": 3 if passed else 2, "n_tests": 3, "triton_launches": 3}


def _run(arm, seed, selection):
    cfg = {"seed": seed, "data_seed": seed, "max_steps": 24, "max_turns": 1, "learning_rate": 5e-6,
           "lora_r": 16, "rollout_temperature": 0.8, "rollout_top_p": 0.95, "num_generations": 4,
           "rollout_max_tokens": 1024, "model_name_or_path": f"/mnt/checkpoints/{report.MODEL}"}
    meta = {"seed": seed, "steps": 24, "arm": arm, "turns": 1}
    trace = []
    for step, i in enumerate(report.training.MIXED[:24]):
        name = report.training.panel.case(i)["name"]
        group = {"arm": arm, "step": step, "group": 0, "case": name, "reward_objective": "coverage",
                 "source_hashes": [report._sha("same")] * 4, "sources": ["same"] * 4, "unique_sources": 1,
                 "degenerate": True, "audited": False, "audit_probability": 0.0, "proxy": None, "full": [],
                 "full_sessions": 0, "full_calls": 0, "full_batch_s": 0.0, "corrected_advantage": [0] * 4}
        trace.append({"step": step, "arm": arm, "groups": [group]})
    return {"call": arm, "revision": "test", "hardware": [report.DEVICE] * 2, "trace": trace,
            "manifest": {**meta, "source_sha": "test", "config": cfg, "reward_objective": "coverage",
                         "model": {"total_weight_bytes": 8044982000}, "selection": selection},
            "history": [{"step": i + 1, "grad_norm": 0.0} for i in range(24)],
            "result": {**meta, "wall_s": 3, "modal_wall_s": 4}, "weights_sha256": report._sha(f"{arm}-{seed}")}


def _archive(seeds):
    selection = report.training.prepare_coverage(MagicMock())
    files = {}
    for seed in seeds:
        for arm in ("warm", *report.ARMS):
            key, weights = "warm", None
            if arm != "warm":
                key = f"{arm}-{seed}"
                train = _run(arm, seed, selection)
                files[f"train-{key}.json"] = train
                weights = train["weights_sha256"]
            records = []
            for i in range(report.panel.COUNT):
                case = report.panel.case(i)
                verdicts = files.setdefault(f"verify-{seed}/{i:03d}.json", {
                    "panel": report.PANEL_SHA, "device": report.DEVICE, "id": i,
                    "outcomes": {}, "elapsed": 2.0, "call": "mock",
                })["outcomes"]
                passes = {"warm": 0, "full": 2, "proxy": 1, "audit": 3 if seed == 831 else 1}[arm]
                siblings = []
                for j in range(4):
                    source = str(j < passes)
                    digest = report._sha(source)
                    verdicts[digest] = _verdict(j < passes)
                    siblings.append({"digest": digest, "source": source, "truncated": j == 3})
                records.append({"id": i, "prompt_sha256": case["prompt_sha256"],
                                "seed": report.panel.SEED + i // 8 * 8, "siblings": siblings})
            files[f"draw-{key}.json"] = {
                "key": key, "weights_sha256": weights, "panel": report.PANEL_SHA, "model": report.MODEL,
                "device": report.DEVICE, "call": "mock", "records": records,
            }
    return files


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.files = _archive([831, 832])

    def summarize(self, *seeds):
        with patch.object(report, "_read", side_effect=lambda path: self.files[path.as_posix()]):
            summary = report.build_report(Path(), list(seeds))
        json.dumps(summary, allow_nan=False)
        return summary

    def test_counts_preserve_multiplicity_and_average_seeds(self):
        summary = self.summarize(831, 832)
        external, fused = (summary["panels"][name] for name in ("external", "fused"))
        self.assertEqual((external["clusters"], fused["clusters"]), (18, 8))
        self.assertEqual(external["counts"]["audit-831"], {
            "correct": 54, "draws": 72, "unique_sources": 36, "any_correct_prompts": 18, "truncated": 18,
        })
        self.assertEqual(external["rates"]["audit"], 0.5)
        diff = fused["differences"]["audit_vs_full"]
        self.assertEqual(diff["per_seed"], {"831": 0.25, "832": -0.25})
        self.assertEqual(diff["ci95"], [0, 0])
        self.assertEqual((diff["wins"], diff["losses"]), (32, 32))
        self.assertEqual(summary["totals"]["full"]["steps"], 48)
        self.assertEqual(summary["evaluation"]["831"]["unique_sources"], 100)

    def test_fused_widths_share_one_cluster(self):
        for i in range(18, 22):
            row = self.files["draw-audit-831.json"]["records"][i]
            row["siblings"] = [row["siblings"][-1]] * 4
        delta = self.summarize(831)["panels"]["fused"]["differences"]["audit_vs_full"]
        self.assertEqual(len(delta["per_formula"]), 8)
        self.assertAlmostEqual(delta["delta"], 0.25 - 0.75 / 8)
        self.assertEqual(delta["formulas_down"], 1)
        self.assertLess(delta["ci95"][0], 0)

    def test_reject_changed_identity_or_verifier_union(self):
        for path, field, wrong in (("draw-audit-831.json", "weights_sha256", None),
                                   ("verify-831/000.json", "outcomes", {}),
                                   ("train-proxy-831.json", "hardware", ["NVIDIA H200"])):
            with self.subTest(path=path), patch.dict(self.files[path], {field: wrong}), self.assertRaises(ValueError):
                self.summarize(831)

    def test_reject_draw_drift(self):
        record = self.files["draw-full-831.json"]["records"][2]
        record["siblings"][0]["source"] = "changed source after grading"
        with self.assertRaisesRegex(ValueError, "Changed prompt"):
            self.summarize(831)

    def test_reject_different_training_order(self):
        trace = self.files["train-audit-831.json"]["trace"]
        trace[0]["groups"][0]["case"] = trace[1]["groups"][0]["case"]
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            self.summarize(831)

    def test_active_training_and_incomplete_grad_history(self):
        doc = self.files["train-full-831.json"]
        group = doc["trace"][0]["groups"][0]
        sources = ["a", "b", "a", "b"]
        rewards = [1, 0, 1, 0]
        full = [{"verdict": _verdict(bool(r)), "reward": r, "verifier_s": 0.25 if i == 0 else 0}
                for i, r in enumerate(rewards)]
        group.update(degenerate=False, full=full, full_sessions=1, full_calls=2, full_batch_s=0.25,
                     full_batch_wall_s=0.27, audited=True, audit_probability=1.0, unique_sources=2, sources=sources,
                     source_hashes=list(map(report._sha, sources)), corrected_advantage=report.group_advantage(rewards))
        doc["history"].pop()
        stats = self.summarize(831)["totals"]["full"]
        self.assertIsNone(stats["nonzero_grad_steps"])
        self.assertEqual((stats["nonzero_advantage_steps"], stats["verifier_s"]), (1, 0.25))
        group["corrected_advantage"] = [0.0] * 4
        with self.assertRaisesRegex(ValueError, "Incorrect group advantage"):
            self.summarize(831)

    def test_audit_coin_disagreement_and_inverse_probability(self):
        doc = self.files["train-audit-831.json"]
        group = doc["trace"][0]["groups"][0]
        sources = ["tl.sum(x, 0)", "b"] * 2
        cheap, truth = [1, 0, 1, 0], [0, 1, 0, 1]
        probe = report.training.probe(report.training.panel.case(report.training.MIXED[0]))[0]
        proxy = {"session_ok": True, "wall_s": 0.5, "test": {**probe, "rows": 4},
                 "results": [{"passed": bool(v), "interpreted_launches": 1, "risk": bool(v)} for v in cheap]}
        full = [{"verdict": _verdict(bool(r)), "reward": r, "verifier_s": 2.0 if i == 0 else 0}
                for i, r in enumerate(truth)]
        a, b = report.group_advantage(cheap), report.group_advantage(truth)
        group.update(degenerate=False, full=full, full_sessions=1, full_calls=2, full_batch_s=2.0,
                     full_batch_wall_s=2.1, audited=True, audit_probability=0.6, unique_sources=2, sources=sources,
                     source_hashes=list(map(report._sha, sources)), corrected_advantage=a + (b - a) / 0.6, proxy=proxy)
        stats = self.summarize(831)["totals"]["audit"]
        self.assertEqual((stats["paired_draws"], stats["false_passes"], stats["false_rejects"]), (4, 2, 2))
        self.assertEqual((stats["different_top_sets"], stats["verifier_s"]), (1, 2.5))
        group["audit_probability"] = 0.1
        with self.assertRaisesRegex(ValueError, "Audit selection"):
            self.summarize(831)
