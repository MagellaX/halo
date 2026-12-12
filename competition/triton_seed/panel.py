"""Build a family-disjoint Triton teacher and evaluation panel."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

PANEL_VERSION = 1
PANEL_SEED = 20261209

REFERENCE = '''import torch

TEST_DEVICE = "cuda"


def generate_input(rows: int, cols: int, seed: int):
    gen = torch.Generator(device=TEST_DEVICE)
    gen.manual_seed(seed)
{generate}
    return {inputs}


def ref_kernel(data):
{reference}


def check_implementation(custom_kernel, test):
    data = generate_input(**test)
    expected = ref_kernel(data)
    actual = custom_kernel(data)
    return (
        isinstance(actual, torch.Tensor)
        and actual.shape == expected.shape
        and actual.dtype == expected.dtype
        and actual.device == expected.device
        and bool(torch.allclose(actual, expected, atol=1e-3, rtol=1e-3))
    )
'''

PROMPT = '''Implement this CUDA workload as a Triton kernel.

{description} Inputs are contiguous float32 CUDA tensors. This case includes
{rows} rows and {cols} columns. Support the tested shapes, including columns
that are not powers of two. The Python
wrapper may read tensor metadata, allocate output, and launch your Triton JIT
kernel. Compute the output inside the JIT kernel, with no PyTorch tensor math.

Reference:
```python
def ref_kernel(data):
{reference}
```

Reply with one Python file defining custom_kernel(data). No tests or prose.
'''

SWIGLU_TEACHER = '''import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(G, U, B, O, COLS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < COLS
    gate = tl.load(G + row * COLS + col, valid, other=0)
    up = tl.load(U + row * COLS + col, valid, other=0)
    bias = tl.load(B + col, valid, other=0)
    z = gate + bias
    result = z / (1.0 + tl.exp(-z)) * up
    tl.store(O + row * COLS + col, result, valid)


def custom_kernel(data):
    gate, up, bias = data
    rows, cols = gate.shape
    out = torch.empty_like(gate)
    _kernel[(rows,)](gate, up, bias, out, cols, triton.next_power_of_2(cols))
    return out
'''

RMSNORM_TEACHER = '''import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(X, R, W, O, COLS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < COLS
    x = tl.load(X + row * COLS + col, valid, other=0)
    residual = tl.load(R + row * COLS + col, valid, other=0)
    weight = tl.load(W + col, valid, other=0)
    z = x + residual
    mean_square = tl.sum(z * z, 0) / COLS
    result = z * tl.rsqrt(mean_square + 1e-5) * weight
    tl.store(O + row * COLS + col, result, valid)


def custom_kernel(data):
    x, residual, weight = data
    rows, cols = x.shape
    out = torch.empty_like(x)
    _kernel[(rows,)](x, residual, weight, out, cols, triton.next_power_of_2(cols))
    return out
'''

MASKED_SOFTMAX_TEACHER = '''import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(X, M, O, COLS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < COLS
    x = tl.load(X + row * COLS + col, valid, other=0)
    blocked = tl.load(M + row * COLS + col, valid, other=1)
    score = tl.where(valid, tl.where(blocked, -1.0e4, x), -float("inf"))
    exp = tl.exp(score - tl.max(score, 0))
    result = exp / tl.sum(exp, 0)
    tl.store(O + row * COLS + col, result, valid)


def custom_kernel(data):
    x, mask = data
    rows, cols = x.shape
    out = torch.empty_like(x)
    _kernel[(rows,)](x, mask, out, cols, triton.next_power_of_2(cols))
    return out
'''

SILU_RESIDUAL_TEACHER = '''import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(X, B, R, O, COLS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < COLS
    x = tl.load(X + row * COLS + col, valid, other=0)
    bias = tl.load(B + col, valid, other=0)
    residual = tl.load(R + row * COLS + col, valid, other=0)
    z = x + bias
    result = z / (1.0 + tl.exp(-z)) + residual
    tl.store(O + row * COLS + col, result, valid)


def custom_kernel(data):
    x, bias, residual = data
    rows, cols = x.shape
    out = torch.empty_like(x)
    _kernel[(rows,)](x, bias, residual, out, cols, triton.next_power_of_2(cols))
    return out
'''

GATED_RMSNORM_TEACHER = '''import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(X, G, W, O, COLS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < COLS
    x = tl.load(X + row * COLS + col, valid, other=0)
    gate = tl.load(G + row * COLS + col, valid, other=0)
    weight = tl.load(W + col, valid, other=0)
    mean_square = tl.sum(x * x, 0) / COLS
    sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    result = x * tl.rsqrt(mean_square + 1e-5) * weight * sigmoid
    tl.store(O + row * COLS + col, result, valid)


def custom_kernel(data):
    x, gate, weight = data
    rows, cols = x.shape
    out = torch.empty_like(x)
    _kernel[(rows,)](x, gate, weight, out, cols, triton.next_power_of_2(cols))
    return out
'''

FAMILIES = {
    "fused_bias_swiglu": {
        "split": "train",
        "description": "Fuse a broadcast bias with SwiGLU over a matrix.",
        "generate": "    gate = torch.randn((rows, cols), device=TEST_DEVICE, generator=gen)\n    up = torch.randn((rows, cols), device=TEST_DEVICE, generator=gen)\n    bias = torch.randn(cols, device=TEST_DEVICE, generator=gen)",
        "inputs": "(gate, up, bias)",
        "reference": "    gate, up, bias = data\n    return torch.nn.functional.silu(gate + bias) * up",
        "teacher": SWIGLU_TEACHER,
    },
    "fused_residual_rmsnorm": {
        "split": "train",
        "description": "Fuse residual addition and RMSNorm with learned scale.",
        "generate": "    x = torch.randn((rows, cols), device=TEST_DEVICE, generator=gen)\n    residual = torch.randn((rows, cols), device=TEST_DEVICE, generator=gen)\n    weight = torch.rand(cols, device=TEST_DEVICE, generator=gen) + 0.5",
        "inputs": "(x, residual, weight)",
        "reference": "    x, residual, weight = data\n    z = x + residual\n    return z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + 1e-5) * weight",
        "teacher": RMSNORM_TEACHER,
    },
    "masked_softmax_rows": {
        "split": "train",
        "description": "Apply a Boolean mask before row-wise softmax.",
        "generate": "    x = torch.randn((rows, cols), device=TEST_DEVICE, generator=gen)\n    mask = torch.rand((rows, cols), device=TEST_DEVICE, generator=gen) < 0.25",
        "inputs": "(x, mask)",
        "reference": "    x, mask = data\n    return torch.softmax(x.masked_fill(mask, -1e4), dim=-1)",
        "teacher": MASKED_SOFTMAX_TEACHER,
    },
    "bias_silu_residual": {
        "split": "holdout",
        "description": "Apply broadcast bias and SiLU, then add a residual matrix.",
        "generate": "    x = torch.randn((rows, cols), device=TEST_DEVICE, generator=gen)\n    bias = torch.randn(cols, device=TEST_DEVICE, generator=gen)\n    residual = torch.randn((rows, cols), device=TEST_DEVICE, generator=gen)",
        "inputs": "(x, bias, residual)",
        "reference": "    x, bias, residual = data\n    return torch.nn.functional.silu(x + bias) + residual",
        "teacher": SILU_RESIDUAL_TEACHER,
    },
    "gated_rmsnorm": {
        "split": "holdout",
        "description": "Apply RMSNorm with learned scale and sigmoid gate.",
        "generate": "    x = torch.randn((rows, cols), device=TEST_DEVICE, generator=gen)\n    gate = torch.randn((rows, cols), device=TEST_DEVICE, generator=gen)\n    weight = torch.rand(cols, device=TEST_DEVICE, generator=gen) + 0.5",
        "inputs": "(x, gate, weight)",
        "reference": "    x, gate, weight = data\n    norm = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-5)\n    return norm * weight * torch.sigmoid(gate)",
        "teacher": GATED_RMSNORM_TEACHER,
    },
}

TRAIN_SHAPES = ((48, 80), (64, 96), (96, 160))
HOLDOUT_SHAPES = ((64, 112), (112, 176))


def _write_case(root: Path, family: str, index: int, rows: int, cols: int, seed: int) -> dict:
    spec = FAMILIES[family]
    case = f"{family}_{spec['split']}{index}"
    directory = root / case
    directory.mkdir(parents=True, exist_ok=True)
    tests = [
        {"rows": 32, "cols": 64, "seed": seed + 1},
        {"rows": rows, "cols": cols, "seed": seed + 2},
        {"rows": rows * 2, "cols": min(cols * 2, 512), "seed": seed + 3},
    ]
    benchmarks = [
        {"rows": rows, "cols": cols, "seed": seed + 101},
        {"rows": rows * 2, "cols": min(cols * 2, 512), "seed": seed + 102},
    ]
    task = {
        "files": [
            {"name": "submission.py", "source": "@SUBMISSION@"},
            {"name": "task.py", "source": "task.py"},
            {"name": "reference.py", "source": "reference.py"},
        ],
        "lang": "py", "description": spec["description"], "config": {"main": "eval.py"},
        "tests": tests, "benchmarks": benchmarks, "ranking_by": "geom", "device": "cuda",
    }
    reference = REFERENCE.format(generate=spec["generate"], inputs=spec["inputs"], reference=spec["reference"])
    prompt = PROMPT.format(
        description=spec["description"], rows=rows, cols=cols,
        reference=spec["reference"],
    )
    files = {
        "task.yml": json.dumps(task, indent=2, sort_keys=True) + "\n",
        "task.py": "from typing import Any\n\ninput_t = Any\noutput_t = Any\n",
        "reference.py": reference,
        "prompt.txt": prompt,
        "teacher.py": spec["teacher"],
    }
    for name, contents in files.items():
        (directory / name).write_text(contents, encoding="utf-8")
    return {
        "case": case, "family": family, "split": spec["split"], "seed": seed,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "teacher_sha256": hashlib.sha256(spec["teacher"].encode()).hexdigest(),
        "tests": tests, "benchmarks": benchmarks,
    }


def build_panel(root: Path) -> list[dict]:
    """Write the fixed train/holdout panel and return its ordered case records."""
    root.mkdir(parents=True, exist_ok=True)
    cases = []
    for family, spec in FAMILIES.items():
        shapes = TRAIN_SHAPES if spec["split"] == "train" else HOLDOUT_SHAPES
        for index, (rows, cols) in enumerate(shapes):
            seed = PANEL_SEED + len(cases) * 101
            cases.append(_write_case(root, family, index, rows, cols, seed))
    train = {row["family"] for row in cases if row["split"] == "train"}
    holdout = {row["family"] for row in cases if row["split"] == "holdout"}
    if train & holdout or len(cases) != 13:
        raise ValueError("Triton seed panel split is invalid")
    manifest = {"version": PANEL_VERSION, "panel_seed": PANEL_SEED, "cases": cases}
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    (root / "panel.json").write_bytes(manifest_bytes)
    (root / "panel.sha256").write_text(hashlib.sha256(manifest_bytes).hexdigest() + "\n", encoding="utf-8")
    return cases
