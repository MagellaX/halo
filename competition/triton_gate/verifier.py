"""GPU-only Triton candidate gate and one-test group proxy.

This is an experimental verifier for a narrow kernel-writing panel. It does not
replace the archived PyTorch verifier or claim to be a secure Python sandbox.
"""

from __future__ import annotations

import json
import time
from typing import Any

from competition.kernel_eval.upstream.kernels import run_kernel_verifier
from halo.environments.sandbox.base import SandboxExecutor


class CompiledReferenceError(RuntimeError):
    """The compiled baseline failed before any candidate was scored."""


_PROGRAM = r'''import ast
import importlib.util
import json
import math
import os
import sys
import time
import types
from pathlib import Path

import torch
import triton
import triton.testing
import yaml
from torch.utils._python_dispatch import TorchDispatchMode
from triton.runtime.jit import JITFunction

# Halo's sandbox deliberately strips inherited environment variables. Triton's
# first CUDA launch compiles a driver helper with gcc, and the image ships the
# CUDA header in the NVIDIA Python wheel rather than gcc's default search path.
for search_root in sys.path:
    if search_root and Path(search_root).is_absolute():
        header_dir = Path(search_root) / "nvidia" / "cu13" / "include"
        if (header_dir / "cuda.h").is_file():
            os.environ["CPATH"] = str(header_dir)
            break
ptxas = Path("/usr/local/cuda/bin/ptxas")
if ptxas.is_file():
    os.environ["TRITON_PTXAS_PATH"] = str(ptxas)

payload = json.loads(sys.stdin.read())
task = yaml.safe_load(payload["task_yml"])
reference = types.ModuleType("reference")
exec(compile(payload["reference_src"], "reference.py", "exec"), reference.__dict__)
sys.modules["reference"] = reference
timed_reference = (torch.compile(reference.ref_kernel, fullgraph=True, mode="default")
                   if payload["benchmark_baseline"] == "compiled" else reference.ref_kernel)

class _ReferenceBlocked:
    def __getattr__(self, name):
        raise RuntimeError("candidate cannot import the reference")

_IMPORTS = {"torch", "triton", "triton.language"}
_DENIED_NAMES = {"exec", "eval", "open", "compile", "__import__", "getattr",
                 "setattr", "delattr", "globals", "locals", "vars", "dir", "input",
                 "__builtins__", "__loader__", "__spec__", "sys", "os", "inspect",
                 "reference", "payload"}
_WRAPPER_CALLS = {"torch.empty", "torch.empty_like", "triton.cdiv",
                  "triton.next_power_of_2", "int", "len", "min", "max",
                  "tuple", "range"}
_METADATA_CALLS = {"numel", "size", "stride", "dim"}
_ALLOC_OPS = {"aten::empty", "aten::empty_like", "aten::empty_strided"}

def _call_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _call_name(node.value)
        return parent + "." + node.attr if parent else None
    return None

def validate_source(source):
    """Constrain the Python wrapper; every compute kernel must be Triton JIT."""
    tree = ast.parse(source)
    kernels = set()
    wrapper = None
    for node in tree.body:
        if isinstance(node, ast.Import):
            if any(alias.name not in _IMPORTS for alias in node.names):
                raise ValueError("only torch/triton imports are allowed")
            if any(alias.name in {"torch", "triton"} and alias.asname for alias in node.names):
                raise ValueError("torch and triton must use their canonical names")
            if any(alias.name == "triton.language" and alias.asname != "tl" for alias in node.names):
                raise ValueError("import triton.language as tl is required")
        elif isinstance(node, ast.FunctionDef):
            if node.name == "custom_kernel":
                if wrapper is not None or node.decorator_list:
                    raise ValueError("one undecorated custom_kernel is required")
                wrapper = node
            elif len(node.decorator_list) == 1 and _call_name(node.decorator_list[0]) == "triton.jit":
                kernels.add(node.name)
            else:
                raise ValueError("all helper functions must be @triton.jit kernels")
        else:
            raise ValueError("top level may contain only imports and functions")
    if wrapper is None or not kernels:
        raise ValueError("custom_kernel and at least one @triton.jit kernel are required")
    wrapper_nodes = set(ast.walk(wrapper))
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in _DENIED_NAMES:
            raise ValueError("dynamic Python access is forbidden")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError("dunder attribute access is forbidden")
        if isinstance(node, (ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef,
                             ast.AsyncFunctionDef, ast.Lambda, ast.With, ast.AsyncWith,
                             ast.Try, ast.Raise, ast.Delete)):
            raise ValueError("unsupported Python construct in candidate")
        if isinstance(node, ast.Import) and node not in tree.body:
            raise ValueError("imports must be at the top level")
        if isinstance(node, ast.FunctionDef) and node not in tree.body:
            raise ValueError("nested Python functions are forbidden")
    for node in ast.walk(wrapper):
        if isinstance(node, ast.Call):
            call = _call_name(node.func)
            launch = isinstance(node.func, ast.Subscript) and isinstance(node.func.value, ast.Name)
            if launch and node.func.value.id in kernels:
                continue
            if call in _WRAPPER_CALLS:
                continue
            if isinstance(node.func, ast.Attribute) and node.func.attr in _METADATA_CALLS:
                continue
            raise ValueError("custom_kernel may allocate, read metadata, and launch Triton only")
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "torch" and node not in wrapper_nodes:
            # A JIT body must never use torch. Top-level imports are not ast.Name nodes.
            raise ValueError("torch computation inside Triton JIT is forbidden")

class _AllocationOnly(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func._schema.name not in _ALLOC_OPS:
            raise RuntimeError("PyTorch tensor computation inside custom_kernel is forbidden: "
                               + func._schema.name)
        return func(*args, **(kwargs or {}))

def _tensors(value):
    if isinstance(value, torch.Tensor):
        return (value,)
    if isinstance(value, (tuple, list)):
        return tuple(item for item in value if isinstance(item, torch.Tensor))
    return ()

def _same(ref, out):
    refs = _tensors(ref)
    outs = _tensors(out)
    if not refs or len(refs) != len(outs):
        return False
    return all(o.is_cuda and o.shape == r.shape and o.dtype == r.dtype
               and torch.allclose(o, r, atol=1e-3, rtol=1e-3) for o, r in zip(outs, refs))

def _call(module, data):
    launches = []
    original_run = JITFunction.run
    def counted_run(self, *args, **kwargs):
        tensor_args = (*args, *kwargs.values())
        launches.append({arg.data_ptr() for arg in tensor_args if isinstance(arg, torch.Tensor)})
        return original_run(self, *args, **kwargs)
    JITFunction.run = counted_run
    try:
        with _AllocationOnly():
            out = module.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        JITFunction.run = original_run
    output_ptrs = {tensor.data_ptr() for tensor in _tensors(out)}
    if not launches or not output_ptrs or not all(any(ptr in group for group in launches) for ptr in output_ptrs):
        raise RuntimeError("returned CUDA output was not passed to a Triton launch")
    return out, len(launches)

def _timed(fn, data):
    # CUDA graph replay removes Python dispatch and launch jitter from tiny
    # workloads. Triton returns milliseconds; callers use a ratio only.
    return triton.testing.do_bench_cudagraph(
        lambda: fn(data), rep=3, return_mode="median"
    )

if not torch.cuda.is_available():
    raise RuntimeError("Triton gate requires a cloud CUDA GPU")
torch.cuda.set_per_process_memory_fraction(0.85)
if payload["benchmark_baseline"] == "compiled":
    for bench in task.get("benchmarks", []):
        data = reference.generate_input(**bench)
        if not _same(reference.ref_kernel(data), timed_reference(data)):
            raise RuntimeError("Compiled reference changed the answer")
        _timed(timed_reference, data)
    print("TRITON_BASELINE_READY", flush=True)
# Dynamo imports the trusted reference module while tracing. Candidate code is
# loaded only after this point, when importing the reference is blocked again.
sys.modules["reference"] = _ReferenceBlocked()
results = []
tests = task["tests"] if payload["mode"] == "full" else task["tests"][:1]
for index in range(payload["count"]):
    verdict = {"all_pass": False, "n_pass": 0, "n_tests": len(tests),
               "triton_launches": 0, "geom_speedup": None, "error": None,
               "test_errors": [], "gate": "triton-v2-cudagraph",
               "benchmark_baseline": payload["benchmark_baseline"]}
    try:
        filename = f"candidate_{index}.py"
        source = open(filename, encoding="utf-8").read()
        validate_source(source)
        spec = importlib.util.spec_from_file_location(f"candidate_{index}", filename)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for test in tests:
            try:
                data = reference.generate_input(**test)
                expected = reference.ref_kernel(data)
                actual, count = _call(module, data)
                verdict["triton_launches"] += count
                verdict["n_pass"] += int(_same(expected, actual))
            except Exception as exc:
                if len(verdict["test_errors"]) < 3:
                    detail = getattr(exc, "stderr", None)
                    if isinstance(detail, bytes):
                        detail = detail.decode(errors="replace")
                    verdict["test_errors"].append(
                        f"{type(exc).__name__}: {exc}; stderr={str(detail)[-1200:]}"
                    )
        verdict["all_pass"] = verdict["n_pass"] == len(tests)
        if verdict["all_pass"]:
            speedups = []
            # The proxy reuses its already-compiled tiny test shape. Its speed
            # estimate is deliberately weak until rank agreement is measured.
            benches = task.get("benchmarks", []) if payload["mode"] == "full" else tests[:1]
            for bench in benches:
                data = reference.generate_input(**bench)
                ref_s = _timed(timed_reference, data)
                # The correctness pass already checked dispatch and launch
                # provenance. Time the submitted function itself, without the
                # instrumentation used to enforce that contract.
                candidate_s = _timed(module.custom_kernel, data)
                speedups.append(ref_s / max(candidate_s, 1e-12))
            if speedups:
                verdict["geom_speedup"] = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
    except Exception as exc:
        verdict["error"] = f"{type(exc).__name__}: {exc}"
    results.append(verdict)
print("TRITON_VERDICT " + json.dumps(results), flush=True)
'''


def _run(
    sandbox: SandboxExecutor,
    *,
    submissions: list[str],
    task_py: str,
    task_yml: str,
    reference_src: str,
    timeout: float,
    mode: str,
    benchmark_baseline: str = "eager",
) -> tuple[list[dict[str, Any]], float]:
    if not submissions:
        raise ValueError("at least one submission is required")
    if mode not in {"full", "proxy"}:
        raise ValueError("unsupported Triton verifier mode")
    if benchmark_baseline not in {"eager", "compiled"} or (mode == "proxy" and benchmark_baseline != "eager"):
        raise ValueError("unsupported Triton benchmark baseline")
    files = {"task.py": task_py}
    files.update({f"candidate_{index}.py": source for index, source in enumerate(submissions)})
    start = time.perf_counter()
    session = sandbox.open_session()
    try:
        result = session.run(
            _PROGRAM,
            stdin=json.dumps({"task_yml": task_yml, "reference_src": reference_src,
                              "count": len(submissions), "mode": mode,
                              "benchmark_baseline": benchmark_baseline}),
            timeout=timeout,
            language="python",
            files=files,
        )
    finally:
        session.close()
    elapsed = time.perf_counter() - start
    prefix = "TRITON_VERDICT "
    lines = [line for line in result.stdout.splitlines() if line.startswith(prefix)]
    if not result.ok or len(lines) != 1:
        error = result.stderr[-1000:] or "Triton verifier failed or timed out"
        if benchmark_baseline == "compiled" and "TRITON_BASELINE_READY" not in result.stdout:
            raise CompiledReferenceError(f"Compiled reference preflight failed: {error}")
        return ([{"all_pass": False, "n_pass": 0, "n_tests": 0, "triton_launches": 0,
                  "geom_speedup": None, "error": error, "gate": "triton-v2-cudagraph",
                  "benchmark_baseline": benchmark_baseline}
                 for _ in submissions], elapsed)
    verdicts = json.loads(lines[0][len(prefix):])
    if len(verdicts) != len(submissions):
        raise ValueError("Triton verifier returned the wrong number of candidates")
    if result.stderr:
        for verdict in verdicts:
            verdict["session_stderr"] = result.stderr[-1200:]
    return verdicts, elapsed


def run_triton_verifier(
    sandbox: SandboxExecutor,
    *,
    submission: str,
    task_py: str,
    task_yml: str,
    reference_src: str,
    timeout: float,
    oracle: bool = False,
    benchmark_baseline: str = "eager",
) -> tuple[dict[str, Any], float]:
    """Verify one candidate; oracle preflight keeps the old PyTorch path explicit."""
    if oracle:
        verdict, elapsed = run_kernel_verifier(
            sandbox, submission=submission, task_py=task_py, task_yml=task_yml,
            reference_src=reference_src, timeout=timeout,
        )
        return {**verdict, "gate": "oracle"}, elapsed
    verdicts, elapsed = _run(
        sandbox, submissions=[submission], task_py=task_py, task_yml=task_yml,
        reference_src=reference_src, timeout=timeout, mode="full",
        benchmark_baseline=benchmark_baseline,
    )
    return verdicts[0], elapsed


def run_triton_verifier_many(
    sandbox: SandboxExecutor,
    *,
    submissions: list[str],
    task_py: str,
    task_yml: str,
    reference_src: str,
    timeout: float,
    benchmark_baseline: str = "eager",
) -> tuple[list[dict[str, Any]], float]:
    """Score several candidates after compiling the reference only once."""
    return _run(
        sandbox, submissions=submissions, task_py=task_py, task_yml=task_yml,
        reference_src=reference_src, timeout=timeout, mode="full",
        benchmark_baseline=benchmark_baseline,
    )


def run_triton_proxy(
    sandbox: SandboxExecutor,
    *,
    submissions: list[str],
    task_py: str,
    task_yml: str,
    reference_src: str,
    timeout: float,
) -> tuple[list[dict[str, Any]], float]:
    """Batch candidates through one first-test GPU check; never treat it as truth."""
    return _run(
        sandbox, submissions=submissions, task_py=task_py, task_yml=task_yml,
        reference_src=reference_src, timeout=timeout, mode="proxy",
    )
