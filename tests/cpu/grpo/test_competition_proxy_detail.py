"""Optional interpreter diagnostics preserve the existing proxy contract."""

from __future__ import annotations

import ast
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from competition.triton_frontier.proxy_feedback import format_proxy_feedback

SOURCE = Path(__file__).resolve().parents[3] / "competition/triton_gate/interpreter_proxy.py"


def _program() -> str:
    module = ast.parse(SOURCE.read_text(encoding="utf-8"))
    assignment = next(node for node in module.body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "_PROGRAM"
                              for target in node.targets))
    return ast.literal_eval(assignment.value)


def _diagnostic_function():
    program = ast.parse(_program())
    functions = [node for node in program.body if isinstance(node, ast.FunctionDef)
                 and node.name in {"_json_number", "_coordinate", "_diagnostics"}]
    namespace = {"torch": torch, "math": math}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "proxy diagnostics", "exec"), namespace)
    return namespace["_diagnostics"]


def _proxy_function():
    module = ast.parse(SOURCE.read_text(encoding="utf-8"))
    function = next(node for node in module.body if isinstance(node, ast.FunctionDef)
                    and node.name == "run_interpreter_proxy")
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    namespace = {"json": json, "time": time, "_PROGRAM": _program()}
    body = ast.fix_missing_locations(ast.Module(body=[future, function], type_ignores=[]))
    exec(compile(body, "proxy entrypoint", "exec"), namespace)
    return namespace["run_interpreter_proxy"]


def test_numeric_diagnostics_identify_first_and_worst_mismatch():
    expected = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    actual = torch.tensor([[1.0, 2.5], [3.0, 7.0]])
    detail = _diagnostic_function()(expected, actual)
    assert detail == {"kind": "values", "first_fail_index": [0, 1],
                      "worst_fail_index": [1, 1], "expected": 4.0, "actual": 7.0,
                      "max_abs_error": 3.0, "max_relative_error": 0.75}


def test_diagnostics_report_shape_dtype_and_nonfinite_values():
    diagnose = _diagnostic_function()
    expected = torch.ones(2, 3)
    assert diagnose(expected, torch.ones(2, 4)) == {
        "kind": "shape", "expected_shape": [2, 3], "actual_shape": [2, 4]}
    assert diagnose(expected, torch.ones(2, 3, dtype=torch.float64)) == {
        "kind": "dtype", "expected_dtype": "torch.float32", "actual_dtype": "torch.float64"}
    nonfinite = diagnose(torch.tensor([1.0]), torch.tensor([float("nan")]))
    assert nonfinite["worst_fail_index"] == [0]
    assert nonfinite["actual"] == "nan"
    assert nonfinite["max_abs_error"] == "inf"


def test_default_payload_and_feedback_are_unchanged():
    captured = {}

    class Session:
        def run(self, program, *, stdin, timeout, language, files):
            captured.update({"stdin": stdin, "program": program})
            row = {"passed": False, "error": None, "interpreted_launches": 1,
                   "mode": "triton-interpreter-v2"}
            verdict = {"test": {"rows": 4, "cols": 79}, "results": [row]}
            return SimpleNamespace(ok=True, stdout="INTERPRETER_VERDICT " + json.dumps(verdict),
                                   stderr="")

        def close(self):
            pass

    class Sandbox:
        def open_session(self):
            return Session()

    run = _proxy_function()
    probe = run(Sandbox(), submissions=["source"], task_py="task", task_yml="task-yml",
                reference_src="reference", timeout=30)
    assert captured["stdin"] == json.dumps({"task_yml": "task-yml",
                                             "reference_src": "reference", "count": 1})
    assert "diagnostics" not in probe["results"][0]
    assert format_proxy_feedback(probe) == (
        "The CPU test failed on shape {'rows': 4, 'cols': 79}: "
        "The output differed from the reference. Revise the kernel. "
        "Reply with the complete Python file defining `custom_kernel(data)`.")

    run(Sandbox(), submissions=["source"], task_py="task", task_yml="task-yml",
        reference_src="reference", timeout=30, detailed=True, probe_seed=42)
    assert json.loads(captured["stdin"]) == {"task_yml": "task-yml",
                                             "reference_src": "reference", "count": 1,
                                             "detailed": True, "probe_seed": 42}
    assert captured["program"].index('torch.manual_seed(payload["probe_seed"])') < (
        captured["program"].index("data = reference.generate_input(**test)"))


def test_detailed_feedback_is_bounded_and_exposes_no_reference_source():
    probe = {"session_ok": True, "test": {"rows": 4, "cols": 79}, "results": [{
        "passed": False, "error": None, "diagnostics": {
            "kind": "values", "first_fail_index": [0, 1], "worst_fail_index": [1, 2],
            "expected": 0.5, "actual": 0.8, "max_abs_error": 0.3,
            "max_relative_error": 0.6}}]}
    feedback = format_proxy_feedback(probe, detailed=True)
    assert "at index [1, 2], expected 0.5, got 0.8" in feedback
    assert "max absolute error 0.3, max relative error 0.6" in feedback
    assert "reference source" not in feedback
    assert "at index" not in format_proxy_feedback(probe)
