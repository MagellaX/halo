"""Offline integrity checks for archived JSON, generators and arithmetic only."""

from __future__ import annotations

import ast
import itertools
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from .audit_break_even import ROOT, SEEDS, compare, observations, stress
from .contrast_panel import build_contrast_panel, score_pairs
from .panel import _sha
from .release.build_evidence import overlap, space_directory


class EvidenceTest(TestCase):
    def test_budget_and_stress(self):
        groups = []
        for seed in SEEDS:
            _, obs = observations(ROOT / f"frontier-rl-modal-compiled2-audit-s{seed}-60/trace.jsonl", seed)
            groups.extend(obs)
        result = compare(groups)
        self.assertEqual(result["groups"], 38)
        self.assertAlmostEqual(result["audit_expected_seconds"], result["random_only_expected_seconds"])
        self.assertAlmostEqual(result["corrected_mse"], 0.03955285818634055)
        self.assertEqual(result["label_sensitivity"]["fewest_flips_to_lose_edge"], 9)
        self.assertTrue(all(math.isclose(g["flip_costs"][0], g["residual_energy"]) for g in groups))
        # Independent exhaustive check over two groups, including repeated sources.
        small = sorted(groups, key=lambda g: g["calls"])[:2]
        worst = stress(small, 100, 0.25)["worst_corrected_mse_at_most_k_flips"]
        a, b = (g["flip_costs"] for g in small)
        for k, value in worst.items():
            expected = max(a[i] + b[j] for i, j in itertools.product(range(len(a)), range(len(b))) if i + j <= k)
            self.assertAlmostEqual(value, 3 * expected / 2)
        expensive = compare([{**g, "proxy_s": g["full_s"]} for g in groups])
        self.assertEqual(expensive["random_only_mse"], 0.0)
        self.assertIsNone(expensive["corrected_over_random"])

    def test_static_archive(self):
        with TemporaryDirectory() as temp:
            html = (space_directory(Path(temp)) / "index.html").read_text(encoding="utf-8")
        payload = html.split('id="evidence">', 1)[1].split("</script>", 1)[0]
        self.assertNotIn("<", payload)
        data = json.loads(payload)
        self.assertEqual(data["report"]["successes"], [0, 22, 37])
        self.assertEqual(data["report"]["overlap"]["fresh"]["same_numeric_template"], 16)
        self.assertEqual(data["report"]["overlap"]["novel"]["same_numeric_template"], 0)
        self.assertEqual(len(data["draws"]), 48)
        followup = data["followup"]
        self.assertEqual(followup["math"]["merged"]["passed"], 952)
        self.assertEqual(followup["format"]["merged"]["passed"], 56)
        self.assertEqual(followup["example"]["merged"]["passed"], 1125)
        self.assertEqual(followup["python"]["merged"]["passed"], 262)

    def test_recompute_transfer_and_diagnostic(self):
        from . import countertest as replay  # noqa: PLC0415
        from .analyze_contrast import analyze  # noqa: PLC0415

        result = analyze(ROOT)
        self.assertEqual(result, json.loads((ROOT / "contrast-638973155-comparison.json").read_bytes()))
        counts = result["pooled_counts"]
        self.assertEqual([counts[k]["both_correct"] for k in ("full", "audit", "proxy")], [61, 58, 67])
        self.assertEqual(result["runs"]["merged"]["pairs_by_joint_successes"], [3, 7, 5, 1])
        req, draws = replay.plan(ROOT)
        archive = json.loads(replay.ARCHIVE.read_bytes())
        invalid = json.loads((ROOT / "countertest-638973155-invalid-attempt.json").read_bytes())
        self.assertEqual(invalid["request_sha256"], archive["request_sha256"])
        report = replay.summarize(req, draws, archive)
        self.assertEqual(report, json.loads((ROOT / "countertest-638973155-comparison.json").read_bytes()))
        outcomes = replay.index(req, archive)
        self.assertEqual((len(draws), len(outcomes), sum(outcomes.values())), (1152, 83, 14))
        matches = [r for r in draws if r["numeric"] and outcomes[r["target"], r["digest"]]]
        self.assertEqual(len(matches), 65)
        self.assertTrue(all(r["family"] == "swiglu_residual" and r["side"] == "changed" for r in matches))

    def test_contrast_generator(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            cases = build_contrast_panel(root / "a", 527)
            self.assertEqual(cases, build_contrast_panel(root / "b", 527))
            self.assertNotEqual(cases, build_contrast_panel(root / "c", 528))
            self.assertEqual((root / "a/panel.sha256").read_text().strip(),
                             "f47bfd3fbc583c7af0010c7f70dce7317a565ab3fab5822fbc59944e77eecf19")
            prompts = []
            for i, c in enumerate(cases):
                work = root / "a" / c["case"]
                for name in ("teacher", "reference"):
                    code = (work / f"{name}.py").read_text(encoding="utf-8")
                    ast.parse(code)
                    self.assertEqual(_sha(code), c[name + "_sha256"])
                prompts.append((work / "prompt.txt").read_text(encoding="utf-8"))
                self.assertEqual(c["draw_index"], i // 2)
                if i % 2:
                    self.assertEqual(c["tests"], cases[i - 1]["tests"])
                    self.assertEqual(prompts[i].split("def ref_kernel")[0], prompts[i - 1].split("def ref_kernel")[0])
                    self.assertNotEqual(c["teacher_sha256"], cases[i - 1]["teacher_sha256"])
            training = []
            for name in ("curriculum_sft", "frontier_sft", "selected_rl_prompts"):
                for line in (ROOT / "release-data-compiled2" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    training.append(row["prompt"] if "prompt" in row else row["messages"][1]["content"])
            self.assertEqual(overlap(training, prompts[::2])["same_numeric_template"], 16)
            self.assertEqual(overlap(training, prompts[1::2])["same_numeric_template"], 0)

    def test_pair_denominator_and_seed_validation(self):
        # Invented records for unit-testing the counter only. No checkpoint is scored here.
        with TemporaryDirectory() as temp:
            cases = build_contrast_panel(Path(temp) / "panel", 17)
            path = Path(temp) / "mock.jsonl"
            rows = []
            for c in cases:
                for seed in SEEDS:
                    passed = c["variant"] == "control" or seed == 731
                    rows.append({
                        **c, "seed": seed, "draw_seed": seed + 1000 * c["draw_index"],
                        "source": "fixture", "source_sha256": _sha("fixture"), "turns": 1,
                        "verdict": {"gate": "triton-v2-cudagraph", "benchmark_baseline": "compiled",
                                    "all_pass": passed, "n_tests": 3, "n_pass": 3 if passed else 0,
                                    "geom_speedup": 1.1 if passed else None, "triton_launches": 3},
                    })
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            result = score_pairs(cases, path)["total"]
            self.assertEqual((result["draw_pairs"], result["both_fast"]), (48, 16))
            rows[0]["draw_seed"] += 1000
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            with self.assertRaises(ValueError):
                score_pairs(cases, path)
