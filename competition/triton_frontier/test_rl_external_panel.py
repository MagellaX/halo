"""Offline contract and provenance checks for the external correctness panel."""

import ast
import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path

from . import rl_external_panel as panel
from .release.build_evidence import overlap, reference

ROOT = Path(__file__).resolve().parent
PANEL_SHA = "ed2e79db9c6b83a87cf96a4cf1ce06ef41d5fa8be467678d83a75fb876f8bc43"
# SHA-256 of the concatenated source hexdigests in problem order, checked against
# the original UTF-8 files at the pinned revision before adapting the formulas.
SOURCE_SHA = "2dd0ce0f7aacab3cc38cc15fdd6bb87fa0ce7561160ee4ee08e3a06781de39fa"


def _read_rows(path):
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]


class ExternalPanelTest(unittest.TestCase):
    def setUp(self):
        self.items = [panel.case(i) for i in range(panel.COUNT)]

    def test_provenance(self):
        manifest = json.loads((ROOT / "external_kernelbench_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["upstream_commit"], panel.UPSTREAM_COMMIT)
        ids = [item["problem_id"] for item in self.items]
        self.assertEqual(ids, [*range(19, 31), 32, 37, 38, 39, 94, 96])
        files = {row["problem_id"]: row for row in manifest["cases"]}
        hashes = "".join(files[i]["source_sha256"] for i in ids)
        self.assertEqual(hashlib.sha256(hashes.encode()).hexdigest(), SOURCE_SHA)
        outcomes = _read_rows(ROOT / "results/external-kbv1-audit/verdicts.jsonl")
        failed = {row["problem_id"] for row in outcomes if row["status"] == "baseline_error"}
        self.assertTrue(set(ids) <= failed)

    def test_training_overlap(self):
        data = ROOT / "results/release-data-compiled2"
        sft = _read_rows(data / "curriculum_sft.jsonl") + _read_rows(data / "frontier_sft.jsonl")
        prompts = [row["messages"][1]["content"] for row in sft]
        prompts.extend(row["prompt"] for row in _read_rows(data / "selected_rl_prompts.jsonl"))
        self.assertEqual(len(prompts), 337)
        self.assertEqual(
            overlap(prompts, [item["prompt"] for item in self.items]),
            {"cases": 18, "same_prompt": 0, "same_reference_ast": 0, "same_numeric_template": 0},
        )

    def test_prompt_and_reference_agree(self):
        self.assertEqual(panel.panel_sha(), PANEL_SHA)
        self.assertEqual(len({item["prompt_sha256"] for item in self.items}), 18)
        self.assertEqual(
            Counter(item["family"] for item in self.items),
            {"pointwise": 11, "row_reduction": 4, "global_normalization": 1, "loss": 2},
        )
        for i, item in enumerate(self.items):
            self.assertEqual(i, item["id"])
            self.assertEqual(item["prompt_sha256"], hashlib.sha256(item["prompt"].encode()).hexdigest())
            self.assertEqual(item["reference"].count('TEST_DEVICE = "cuda"'), 1)
            ast.parse(item["task_py"])
            functions = [node for node in ast.parse(item["reference"]).body if isinstance(node, ast.FunctionDef)]
            generator, oracle = functions
            self.assertEqual(generator.name, "generate_input")
            self.assertEqual(ast.dump(oracle), ast.dump(ast.parse(reference(item["prompt"])).body[0]))
            self.assertEqual(len(oracle.body[0].targets[0].elts), 2 if item["family"] == "loss" else 1)
            for test in item["task"]["tests"]:
                self.assertEqual(set(test), {arg.arg for arg in generator.args.args})

    def test_test_inputs_are_bounded(self):
        seeds = set()
        for item in self.items:
            task = item["task"]
            self.assertEqual(task["device"], "cuda")
            self.assertEqual(task["benchmarks"], [])
            self.assertEqual([test["std"] for test in task["tests"]], [0, 1, 5])
            shape = (item["rows"], item["cols"])
            if item["problem_id"] == 37:
                shape = (2, 4, *shape)
                self.assertIn("shape = (2, 4, rows, cols)", item["reference"])
            self.assertIn(str(shape), item["prompt"])
            for index, test in enumerate(task["tests"]):
                self.assertNotIn(test["seed"], seeds)
                seeds.add(test["seed"])
                self.assertEqual(test["cols"] % 2, int(index > 0))
                elements = test["rows"] * test["cols"] * (8 if len(shape) == 4 else 1)
                self.assertLess(elements, 1_000_000)
        for invalid in (-1, panel.COUNT):
            with self.assertRaises(ValueError):
                panel.case(invalid)
