"""Generate distinct pointwise and row-reduction Triton programs for Halo SFT."""

from __future__ import annotations

import hashlib
import json
from itertools import product
from pathlib import Path

SEED = 20261209
SHAPES = ((32, 64), (47, 79), (96, 160))
ACTIVATIONS = {
    "identity": ("z", "z"),
    "relu": ("torch.relu(z)", "tl.maximum(z, 0.0)"),
    "sigmoid": ("torch.sigmoid(z)", "1.0 / (1.0 + tl.exp(-z))"),
    "silu": ("torch.nn.functional.silu(z)", "z / (1.0 + tl.exp(-z))"),
    "tanh": ("torch.tanh(z)", "2.0 / (1.0 + tl.exp(-2.0 * z)) - 1.0"),
}
FUSIONS = {
    "add_y": ("a + y", "a + y"),
    "mul_y": ("a * y", "a * y"),
    "add_yb": ("a + y * b", "a + y * b"),
    "mul_y_add_b": ("a * y + b", "a * y + b"),
}
REDUCTIONS = {
    "center": ("z - z.mean(dim=-1, keepdim=True)", "z - tl.sum(z, 0) / COLS"),
    "rmsnorm": (
        "z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + 1e-5)",
        "z * tl.rsqrt(tl.sum(z * z, 0) / COLS + 1e-5)",
    ),
    "layernorm": (
        "(z - z.mean(dim=-1, keepdim=True)) * "
        "torch.rsqrt((z - z.mean(dim=-1, keepdim=True)).square().mean(dim=-1, keepdim=True) + 1e-5)",
        "centered * tl.rsqrt(tl.sum(tl.where(valid, centered * centered, 0.0), 0) / COLS + 1e-5)",
    ),
    "softmax": ("torch.softmax(z, dim=-1)", "tl.exp(z - tl.max(z, 0)) / tl.sum(tl.exp(z - tl.max(z, 0)), 0)"),
    "logsumexp": (
        "torch.logsumexp(z, dim=-1, keepdim=True).expand_as(z)",
        "tl.max(z, 0) + tl.log(tl.sum(tl.exp(z - tl.max(z, 0)), 0))",
    ),
    "max_center": ("z - z.amax(dim=-1, keepdim=True)", "z - tl.max(z, 0)"),
}

REFERENCE = '''import torch

TEST_DEVICE = "cuda"


def generate_input(rows: int, cols: int, seed: int):
    gen = torch.Generator(device=TEST_DEVICE)
    gen.manual_seed(seed)
    x = torch.randn((rows, cols), device=TEST_DEVICE, generator=gen)
    y = torch.randn((rows, cols), device=TEST_DEVICE, generator=gen)
    b = torch.randn(cols, device=TEST_DEVICE, generator=gen)
    return x, y, b


def ref_kernel(data):
    x, y, b = data
    z = x + {scale} * b
    a = {transform}
    return {fusion}
'''

TEACHER = '''import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(X, Y, B, O, COLS: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    {index}
    valid = {mask}
    x = tl.load(X + {offset}, valid, other=0.0)
    y = tl.load(Y + {offset}, valid, other=0.0)
    b = tl.load(B + {bias_offset}, valid, other=0.0)
    z = x + {scale} * b
    {prepare}
    a = {transform}
    value = {fusion}
    tl.store(O + {offset}, value, valid)


def custom_kernel(data):
    x, y, b = data
    rows, cols = x.shape
    out = torch.empty_like(x)
    _kernel[{grid}](x, y, b, out, cols, x.numel(), {block})
    return out
'''

PROMPT = '''Implement the following CUDA computation entirely in Triton. Inputs are
contiguous float32 tensors: x and y have shape ({rows}, {cols}), and b has
shape ({cols},). Support the tested shapes, including non-power-of-two columns.
The Python wrapper may inspect metadata, allocate output, and launch Triton,
but must not compute tensor values with PyTorch.

```python
def ref_kernel(data):
    x, y, b = data
    z = x + {scale} * b
    a = {transform}
    return {fusion}
```

Return one Python file defining custom_kernel(data), with no prose.
'''


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _program(kind: str, transform: str, fusion: str, scale: str) -> tuple[str, str, str]:
    if kind == "pointwise":
        ref_transform, triton_transform = ACTIVATIONS[transform]
        index = "offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)"
        mask, offset, bias_offset = "offset < N", "offset", "offset % COLS"
        prepare, grid, block = "", "(triton.cdiv(x.numel(), 256),)", "256"
    else:
        ref_transform, triton_transform = REDUCTIONS[transform]
        index = "row = tl.program_id(0)\n    col = tl.arange(0, BLOCK)"
        mask, offset, bias_offset = "col < COLS", "row * COLS + col", "col"
        # Invalid lanes must be excluded from max and log-sum-exp reductions.
        prepare = "z = tl.where(valid, z, -1.0e30)" if transform in {"softmax", "logsumexp", "max_center"} else "z = tl.where(valid, z, 0.0)"
        if transform == "layernorm":
            prepare += "\n    centered = z - tl.sum(z, 0) / COLS"
        grid, block = "(rows,)", "triton.next_power_of_2(cols)"
    ref_fusion, triton_fusion = FUSIONS[fusion]
    reference = REFERENCE.format(scale=scale, transform=ref_transform, fusion=ref_fusion)
    teacher = TEACHER.format(
        index=index, mask=mask, offset=offset, bias_offset=bias_offset,
        scale=scale, prepare=prepare, transform=triton_transform,
        fusion=triton_fusion, grid=grid, block=block,
    )
    prompt = PROMPT.format(rows=SHAPES[1][0], cols=SHAPES[1][1], scale=scale,
                           transform=ref_transform, fusion=ref_fusion)
    return reference, teacher, prompt


def build_panel(root: Path) -> list[dict]:
    """Write the frozen panel; each split is by program, never by shape."""
    root.mkdir(parents=True, exist_ok=False)
    cases = []
    specifications = [
        ("pointwise", activation, fusion, scale)
        for activation, fusion, scale in product(ACTIVATIONS, FUSIONS, ("0.5", "1.0", "1.5"))
    ] + [
        ("reduction", reduction, fusion, "1.0")
        for reduction, fusion in product(REDUCTIONS, FUSIONS)
    ]
    for index, (kind, transform, fusion, scale) in enumerate(specifications):
        # The original gated-residual held-out task is kept out of training.
        holdout = index % 4 == 0 or (transform, fusion, scale) == ("silu", "add_y", "1.0")
        split = "holdout" if holdout else "train"
        case = f"{kind}_{transform}_{fusion}_{scale.replace('.', 'p')}"
        directory = root / case
        directory.mkdir()
        reference, teacher, prompt = _program(kind, transform, fusion, scale)
        tests = [
            {"rows": rows, "cols": cols, "seed": SEED + index * 100 + i}
            for i, (rows, cols) in enumerate(SHAPES)
        ]
        task = {"tests": tests, "benchmarks": tests[1:], "device": "cuda"}
        files = {"reference.py": reference, "teacher.py": teacher,
                 "task.py": "from typing import Any\n\ninput_t = Any\noutput_t = Any\n",
                 "prompt.txt": prompt, "task.yml": json.dumps(task, sort_keys=True)}
        for name, content in files.items():
            (directory / name).write_text(content, encoding="utf-8")
        cases.append({"case": case, "family": f"{kind}_{transform}",
                      "kind": kind, "transform": transform,
                      "fusion": fusion, "scale": scale, "split": split,
                      "teacher_sha256": _sha(teacher), "prompt_sha256": _sha(prompt),
                      "reference_sha256": _sha(reference), "tests": tests})
    manifest = json.dumps({"seed": SEED, "cases": cases}, sort_keys=True, indent=2) + "\n"
    (root / "panel.json").write_text(manifest, encoding="utf-8")
    (root / "panel.sha256").write_text(_sha(manifest) + "\n", encoding="utf-8")
    return cases
