"""Check case identity, input selection and training exports without running any model or kernel."""

import ast
import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path

from . import coverage_data, failure_data, gap_transfer


class FailureDataTest(unittest.TestCase):
    def test_historical_misses_are_training_only(self):
        for i, width in enumerate((3073, 5271)):
            item = failure_data.case(i)
            original = gap_transfer.case(58 + i)
            self.assertEqual(item["split"], "train")
            for key in ("prompt", "prompt_sha256", "reference", "task", "task_py", "rows", "cols"):
                self.assertEqual(item[key], original[key])
            self.assertEqual(failure_data.probe(item), coverage_data.probe(original))
            self.assertEqual(failure_data.probe(item)[0]["cols"], width)

    def test_separate_fusions_widths_and_inputs(self):
        self.assertEqual((failure_data.COUNT, failure_data.EVAL_COUNT), (48, 16))
        self.assertEqual(failure_data.panel_sha(), "ab0e26f5ddfb0202ecb24a1a9ceebab68b8ccef67914c6f7b83d3494b626bbc9")
        self.assertEqual(
            failure_data.eval_panel_sha(), "7511c9c7aa69a8819e15178660bc52431303e33c90f8f3fed05c6cce49cf8396"
        )
        train = [failure_data.case(i) for i in range(48)]
        test = [failure_data.eval_case(i) for i in range(16)]
        for key in ("name", "prompt", "prompt_sha256", "reference", "coefficient_id"):
            self.assertEqual(len({item[key] for item in train + test}), 64)
        for key in ("seed", "cols"):
            values = [{s[key] for item in items for s in item["task"]["tests"]} for items in (train, test)]
            self.assertTrue(values[0].isdisjoint(values[1]))
        # Changing only a coefficient or shape must not count as a new formula.
        forms = [
            {re.sub(r"0\.\d+ \* residual", "a * residual", r["reference"]) for r in group} for group in (train, test)
        ]
        self.assertEqual((len(forms[0]), len(forms[1])), (6, 4))
        self.assertTrue(forms[0].isdisjoint(forms[1]))
        for fn, count in ((failure_data.case, 48), (failure_data.eval_case, 16)):
            for bad_id in (-1, count):
                with self.assertRaises(ValueError):
                    fn(bad_id)

    def test_probe_uses_the_actual_coefficient_and_frozen_rule(self):
        for generator, count, split in ((failure_data.case, 48, "train"), (failure_data.eval_case, 16, "test")):
            for i in range(count):
                item = generator(i)
                self.assertEqual((item["id"], item["split"]), (i, split))
                ref = item["reference"]
                spec, stress = failure_data.probe(item)
                ast.parse(ref)
                ast.parse(stress)
                self.assertIn(ref[ref.index("def ref_kernel") :], item["prompt"])
                self.assertEqual(hashlib.sha256(item["prompt"].encode()).hexdigest(), item["prompt_sha256"])
                a = re.search(r"(0\.\d+) \* residual", ref)[1]
                self.assertIn(coverage_data.PICK.format(a=a), stress)
                self.assertIn(f"    rows = {spec['rows']}\n    stride =", stress)
                tests = item["task"]["tests"]
                self.assertEqual(len(tests), 3)
                self.assertEqual((tests[1]["rows"], tests[1]["cols"]), (item["rows"], item["cols"]))
                self.assertEqual(item["task"]["benchmarks"], [])
                widths = [t["cols"] for t in tests]
                risks = [(2 ** (n - 1).bit_length() - n) / (n * n) for n in widths]
                self.assertEqual(spec, tests[risks.index(max(risks))])

    def test_export_contains_only_training_cases(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            selection = failure_data.prepare_coverage(root)
            data = (root / "train.jsonl").read_bytes()
            rows = [json.loads(line) for line in data.splitlines()]
            self.assertEqual(selection["dataset_sha256"], hashlib.sha256(data).hexdigest())
            self.assertEqual(selection["panel_sha256"], failure_data.panel_sha())
            self.assertEqual((len(rows), selection["selected"], len(selection["task_hashes"])), (48, 48, 48))
            self.assertIsNone(selection["mixed_correctness"])
            self.assertEqual({p.name for p in (root / "panel").iterdir()}, set(selection["task_hashes"]))
            for i, row in enumerate(rows):
                item = failure_data.case(i)
                name = item["name"]
                self.assertEqual(
                    row, {"case": name, "prompt": item["prompt"], "family": item["family"], "split": "train"}
                )
                spec, stress = failure_data.probe(item)
                payload = {p.name: p.read_bytes().decode() for p in (root / "panel" / name).iterdir()}
                self.assertEqual(payload["stress_reference.py"], stress)
                self.assertEqual(payload["reference.py"], item["reference"])
                self.assertEqual(payload["task.py"], item["task_py"])
                self.assertEqual(payload["prompt.txt"], item["prompt"])
                self.assertEqual(json.loads(payload["stress.yml"]), {**item["task"], "tests": [spec]})
                self.assertEqual(json.loads(payload["task.yml"]), item["task"])
                self.assertEqual(
                    selection["task_hashes"][name],
                    hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(),
                )
