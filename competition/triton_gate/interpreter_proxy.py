"""Batched one-test Triton interpreter proxy on CPU.

The interpreter runs Triton source through NumPy, without GPU compilation. Its
verdict is a cheap correctness signal only: full CUDA verification remains the
label, and this path cannot estimate kernel speed. Prefer an irregular test
width when available: a power-of-two-only probe misses masked reduction bugs.
Keep that width from the actual task tests; inventing a smaller irregular width
can reject kernels that are valid on every tested shape.
Triton's documented limits
include bfloat16 arithmetic and indirect pointer loads; this panel uses float32
and direct loads. See https://triton-lang.org/main/programming-guide/chapter-3/debugging.html.
"""

from __future__ import annotations

import json
import time
from typing import Any

from halo.environments.sandbox.base import SandboxExecutor

_PROGRAM = r'''import ast
import importlib.util
import json
import math
import os
import sys
import types

# Must be set before importing Triton or loading candidate modules.
os.environ["TRITON_INTERPRET"] = "1"

import torch
import triton
import triton.runtime.interpreter
import yaml
from torch.utils._python_dispatch import TorchDispatchMode
from triton.runtime.interpreter import InterpretedFunction

payload = json.loads(sys.stdin.read())
task = yaml.safe_load(payload["task_yml"])
reference_src = payload["reference_src"]
marker = 'TEST_DEVICE = "cuda"'
if reference_src.count(marker) != 1:
    raise ValueError("reference device marker must occur exactly once")
reference = types.ModuleType("reference")
exec(compile(reference_src.replace(marker, 'TEST_DEVICE = "cpu"'),
             "reference.py", "exec"), reference.__dict__)

class _ReferenceBlocked:
    def __getattr__(self, name):
        raise RuntimeError("candidate cannot import reference")

sys.modules["reference"] = _ReferenceBlocked()

_IMPORTS = {"torch", "triton", "triton.language"}
_DENIED = {"exec", "eval", "open", "compile", "__import__", "getattr", "setattr",
           "delattr", "globals", "locals", "vars", "dir", "input", "__builtins__",
           "__loader__", "__spec__", "sys", "os", "inspect", "reference", "payload"}
_CALLS = {"torch.empty", "torch.empty_like", "triton.cdiv",
          "triton.next_power_of_2", "int", "len", "min", "max", "tuple", "range"}
_METADATA = {"numel", "size", "stride", "dim"}
_ALLOC = {"aten::empty", "aten::empty_like", "aten::empty_strided"}

def _call_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _call_name(node.value)
        return parent + "." + node.attr if parent else None
    return None

def validate_source(source):
    tree = ast.parse(source)
    kernels = set()
    wrapper = None
    for node in tree.body:
        if isinstance(node, ast.Import):
            if any(alias.name not in _IMPORTS for alias in node.names):
                raise ValueError("only canonical torch/triton imports are allowed")
            if any(alias.name in {"torch", "triton"} and alias.asname for alias in node.names):
                raise ValueError("torch/triton aliases are forbidden")
            if any(alias.name == "triton.language" and alias.asname != "tl" for alias in node.names):
                raise ValueError("import triton.language as tl is required")
        elif isinstance(node, ast.FunctionDef):
            if node.name == "custom_kernel" and not node.decorator_list and wrapper is None:
                wrapper = node
            elif len(node.decorator_list) == 1 and _call_name(node.decorator_list[0]) == "triton.jit":
                kernels.add(node.name)
            else:
                raise ValueError("only custom_kernel and @triton.jit functions are allowed")
        else:
            raise ValueError("top level may contain only imports and functions")
    if wrapper is None or not kernels:
        raise ValueError("custom_kernel and a Triton JIT kernel are required")
    wrapper_nodes = set(ast.walk(wrapper))
    launched = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in _DENIED:
            raise ValueError("dynamic Python access is forbidden")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError("dunder access is forbidden")
        if isinstance(node, (ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef,
                             ast.AsyncFunctionDef, ast.Lambda, ast.With, ast.AsyncWith,
                             ast.Try, ast.Raise, ast.Delete)):
            raise ValueError("unsupported Python construct")
        if isinstance(node, (ast.Import, ast.FunctionDef)) and node not in tree.body:
            raise ValueError("nested imports/functions are forbidden")
        if isinstance(node, ast.Name) and node.id == "torch" and node not in wrapper_nodes:
            raise ValueError("torch in a JIT kernel is forbidden")
    for node in ast.walk(wrapper):
        if not isinstance(node, ast.Call):
            continue
        launch = isinstance(node.func, ast.Subscript) and isinstance(node.func.value, ast.Name)
        if launch and node.func.value.id in kernels:
            launched = True
            continue
        if _call_name(node.func) in _CALLS:
            continue
        if isinstance(node.func, ast.Attribute) and node.func.attr in _METADATA:
            continue
        raise ValueError("wrapper may allocate, read metadata, and launch Triton only")
    if not launched:
        raise ValueError("custom_kernel must launch a Triton kernel")

class _AllocationOnly(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func._schema.name not in _ALLOC:
            raise RuntimeError("PyTorch tensor math forbidden: " + func._schema.name)
        return func(*args, **(kwargs or {}))

def _run(module, data):
    launches = []
    original = InterpretedFunction.run
    def counted(self, *args, **kwargs):
        tensors = (*args, *kwargs.values())
        launches.append({arg.data_ptr() for arg in tensors if isinstance(arg, torch.Tensor)})
        # Interpreter internals copy and restore tensor storage. The source gate
        # forbids torch inside JIT functions; allow these trusted internals.
        with torch._C._DisableTorchDispatch():
            return original(self, *args, **kwargs)
    InterpretedFunction.run = counted
    try:
        with _AllocationOnly():
            out = module.custom_kernel(data)
    finally:
        InterpretedFunction.run = original
    def output_tensors(value):
        if isinstance(value, torch.Tensor):
            return [value]
        if isinstance(value, (list, tuple)) and value:
            return [tensor for item in value for tensor in output_tensors(item)]
        raise ValueError("candidate must return CPU tensors in interpreter mode")
    outputs = output_tensors(out)
    if any(tensor.device.type != "cpu" for tensor in outputs):
        raise ValueError("candidate returned a non-CPU tensor in interpreter mode")
    if not launches or any(not any(tensor.data_ptr() in pointers for pointers in launches)
                           for tensor in outputs):
        raise ValueError("a returned tensor was not passed to a Triton interpreter launch")
    return out, len(launches)

def _json_number(value):
    number = float(value)
    return number if math.isfinite(number) else str(number)

def _coordinate(flat_index, shape):
    coordinate = []
    for width in reversed(shape):
        coordinate.append(flat_index % width)
        flat_index //= width
    return list(reversed(coordinate))

def _diagnostics(expected, actual):
    if actual.shape != expected.shape:
        return {"kind": "shape", "expected_shape": list(expected.shape),
                "actual_shape": list(actual.shape)}
    if actual.dtype != expected.dtype:
        return {"kind": "dtype", "expected_dtype": str(expected.dtype),
                "actual_dtype": str(actual.dtype)}
    failing = ~torch.isclose(actual, expected, atol=1e-3, rtol=1e-3)
    expected_values = expected.to(torch.float64)
    actual_values = actual.to(torch.float64)
    absolute = torch.nan_to_num((actual_values - expected_values).abs(),
                                nan=float("inf"), posinf=float("inf"))
    absolute = torch.where(failing, absolute, torch.zeros_like(absolute))
    relative = torch.where(
        failing,
        torch.nan_to_num(absolute / expected_values.abs().clamp_min(1e-12),
                         nan=float("inf"), posinf=float("inf")),
        torch.zeros_like(absolute),
    )
    first = int(torch.nonzero(failing.reshape(-1), as_tuple=False)[0, 0].item())
    worst = int(absolute.reshape(-1).argmax().item())
    return {"kind": "values", "first_fail_index": _coordinate(first, expected.shape),
            "worst_fail_index": _coordinate(worst, expected.shape),
            "expected": _json_number(expected.reshape(-1)[worst].item()),
            "actual": _json_number(actual.reshape(-1)[worst].item()),
            "max_abs_error": _json_number(absolute.max().item()),
            "max_relative_error": _json_number(relative.max().item())}

tests = task["tests"]
test = dict(next((item for item in tests if "cols" in item
                  and int(item["cols"]) & (int(item["cols"]) - 1)), tests[0]))
if "rows" in test:
    test["rows"] = min(int(test["rows"]), 4)

def _same_output(actual, expected):
    if isinstance(expected, (list, tuple)):
        return (isinstance(actual, (list, tuple)) and len(actual) == len(expected)
                and all(_same_output(a, e) for a, e in zip(actual, expected)))
    return (isinstance(actual, torch.Tensor) and isinstance(expected, torch.Tensor)
            and actual.shape == expected.shape and actual.dtype == expected.dtype
            and bool(torch.allclose(actual, expected, atol=1e-3, rtol=1e-3)))

results = []
for index in range(payload["count"]):
    row = {"passed": False, "error": None, "interpreted_launches": 0,
           "mode": "triton-interpreter-v2"}
    try:
        filename = f"candidate_{index}.py"
        source = open(filename, encoding="utf-8").read()
        validate_source(source)
        spec = importlib.util.spec_from_file_location(f"candidate_{index}", filename)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # Regenerate each time; a bad candidate must not contaminate siblings.
        if "probe_seed" in payload:
            torch.manual_seed(payload["probe_seed"])
        data = reference.generate_input(**test)
        expected = reference.ref_kernel(data)
        actual, row["interpreted_launches"] = _run(module, data)
        row["passed"] = _same_output(actual, expected)
        if (payload.get("detailed") and not row["passed"]
                and isinstance(actual, torch.Tensor) and isinstance(expected, torch.Tensor)):
            row["diagnostics"] = _diagnostics(expected, actual)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    results.append(row)
print("INTERPRETER_VERDICT " + json.dumps({"test": test, "results": results}), flush=True)
'''


def run_interpreter_proxy(
    sandbox: SandboxExecutor,
    *,
    submissions: list[str],
    task_py: str,
    task_yml: str,
    reference_src: str,
    timeout: float,
    detailed: bool = False,
    probe_seed: int | None = None,
) -> dict[str, Any]:
    """Check one tiny CPU test for each group member in one sandbox session.

    A failed session gives unknown results with ``session_ok=False``. Callers
    must not silently convert that to a negative full-verifier label. Detailed
    mode adds bounded mismatch diagnostics; a probe seed replays the same
    generated input for every candidate in the session.
    """
    if not submissions:
        raise ValueError("at least one submission is required")
    if probe_seed is not None and (isinstance(probe_seed, bool) or not isinstance(probe_seed, int)
                                   or not 0 <= probe_seed < 2**63):
        raise ValueError("probe_seed must be an integer in [0, 2**63)")
    marker = 'TEST_DEVICE = "cuda"'
    if marker not in reference_src:
        # The frozen DRTriton adapter has fixed-shape seed/scale inputs. Make
        # only its two tensor transfers device-selectable for CPU interpretation.
        transfer = 'value.to("cuda")'
        if (reference_src.count(transfer) != 2 or reference_src.count('"cuda"') != 2
                or reference_src.count("def generate_input(seed: int, scale: float):") != 1):
            raise ValueError("CPU proxy needs an explicit reference device marker")
        reference_src = marker + "\n" + reference_src.replace(transfer, "value.to(TEST_DEVICE)")
    files = {"task.py": task_py}
    files.update({f"candidate_{index}.py": source for index, source in enumerate(submissions)})
    payload = {"task_yml": task_yml, "reference_src": reference_src,
               "count": len(submissions)}
    if detailed:
        payload["detailed"] = True
    if probe_seed is not None:
        payload["probe_seed"] = probe_seed
    started = time.perf_counter()
    session = sandbox.open_session()
    try:
        result = session.run(
            _PROGRAM,
            stdin=json.dumps(payload),
            timeout=timeout,
            language="python",
            files=files,
        )
    finally:
        session.close()
    elapsed = time.perf_counter() - started
    marker = "INTERPRETER_VERDICT "
    lines = [line for line in result.stdout.splitlines() if line.startswith(marker)]
    if not result.ok or len(lines) != 1:
        error = result.stderr[-1000:] or "interpreter session failed or timed out"
        return {"session_ok": False, "wall_s": elapsed,
                "results": [{"passed": None, "error": error, "interpreted_launches": 0}
                            for _ in submissions]}
    payload = json.loads(lines[0][len(marker):])
    rows = payload["results"]
    if len(rows) != len(submissions):
        raise ValueError("interpreter verdict count differs from candidate count")
    return {"session_ok": True, "wall_s": elapsed, "test": payload["test"], "results": rows}
