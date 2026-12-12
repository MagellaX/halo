"""Build a frozen, program-disjoint set of harder fused Triton workloads."""

from __future__ import annotations

import hashlib
import json
from itertools import product
from pathlib import Path

SEED = 20261209
SHAPES = ((32, 64), (47, 79), (96, 160))
FRESH_SHAPES = ((24, 48), (53, 97), (128, 192))
FRESH_SEED = 20261210
# Fixed within-family indices spread the holdout across nonzero residual,
# gating and scale choices. The earlier index % 4 split selected only r0p0.
HOLDOUT_LOCAL = {
    "swiglu_residual": {1, 6, 11},
    "residual_norm_gate": {1, 4, 7, 12, 17},
    "masked_softmax_fusion": {1, 6, 11},
    "residual_layernorm_gate": {1, 6, 11},
}

REFERENCE = '''import torch

TEST_DEVICE = "cuda"


def generate_input(rows: int, cols: int, seed: int):
    gen = torch.Generator(device=TEST_DEVICE)
    gen.manual_seed(seed)
{generate}
    return {inputs}


def ref_kernel(data):
{reference}
'''

TEACHER = '''import torch
import triton
import triton.language as tl


@triton.jit
def _kernel({params}, O, COLS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < COLS
{body}
    tl.store(O + row * COLS + col, value, valid)


def custom_kernel(data):
    {unpack} = data
    rows, cols = data[0].shape
    out = torch.empty_like(data[0])
    _kernel[(rows,)]({call}, out, cols, triton.next_power_of_2(cols))
    return out
'''

PROMPT = '''Implement this fused CUDA workload as one Triton kernel. Inputs are
contiguous float32 CUDA tensors except any Boolean mask. This case has shape
({rows}, {cols}); support all tested shapes including non-power-of-two columns.
The Python wrapper may inspect metadata, allocate output, and launch Triton,
but must not perform tensor math with PyTorch.

```python
def ref_kernel(data):
{reference}
```

Return one Python file defining custom_kernel(data), with no prose.
'''


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _f(value: float) -> str:
    return str(value).replace(".", "p")


def _specs(*, fresh: bool = False) -> list[dict]:
    specs = []
    swiglu_scales = (0.25, 1.25) if fresh else (0.5, 1.0, 1.5)
    swiglu_residuals = (0.25, 0.75) if fresh else (0.0, 0.5, 1.0, 1.5)
    for scale, residual in product(swiglu_scales, swiglu_residuals):
        specs.append({"family": "swiglu_residual", "name": f"swiglu_s{_f(scale)}_r{_f(residual)}",
                      "generate": "    gate = torch.randn((rows, cols), device=TEST_DEVICE, generator=gen)\n"
                                  "    up = torch.randn((rows, cols), device=TEST_DEVICE, generator=gen)\n"
                                  "    bias = torch.randn(cols, device=TEST_DEVICE, generator=gen)\n"
                                  "    residual = torch.randn((rows, cols), device=TEST_DEVICE, generator=gen)",
                      "inputs": "gate, up, bias, residual",
                      "reference": f"    gate, up, bias, residual = data\n    z = gate + {scale} * bias\n"
                                   f"    return torch.nn.functional.silu(z) * up + {residual} * residual",
                      "params": "G, U, B, R", "unpack": "gate, up, bias, residual",
                      "call": "gate, up, bias, residual",
                      "body": "    gate = tl.load(G + row * COLS + col, valid, other=0.0)\n"
                              "    up = tl.load(U + row * COLS + col, valid, other=0.0)\n"
                              "    bias = tl.load(B + col, valid, other=0.0)\n"
                              "    residual = tl.load(R + row * COLS + col, valid, other=0.0)\n"
                              f"    z = gate + {scale} * bias\n"
                              f"    value = z / (1.0 + tl.exp(-z)) * up + {residual} * residual"})
    norm_scales = (0.25, 0.75) if fresh else (0.0, 0.5, 1.0)
    norm_gates = ("identity", "silu") if fresh else ("identity", "sigmoid", "silu")
    norm_residuals = (0.25,) if fresh else (0.0, 0.5)
    for scale, gate_kind, residual_out in product(norm_scales, norm_gates, norm_residuals):
        torch_gate = {"identity": "gate", "sigmoid": "torch.sigmoid(gate)",
                      "silu": "torch.nn.functional.silu(gate)"}[gate_kind]
        tl_gate = {"identity": "gate", "sigmoid": "1.0 / (1.0 + tl.exp(-gate))",
                   "silu": "gate / (1.0 + tl.exp(-gate))"}[gate_kind]
        specs.append({"family": "residual_norm_gate", "name": f"norm_s{_f(scale)}_{gate_kind}_r{_f(residual_out)}",
                      "generate": "    x = torch.randn((rows, cols), device=TEST_DEVICE, generator=gen)\n"
                                  "    residual = torch.randn((rows, cols), device=TEST_DEVICE, generator=gen)\n"
                                  "    weight = torch.rand(cols, device=TEST_DEVICE, generator=gen) + 0.5\n"
                                  "    gate = torch.randn((rows, cols), device=TEST_DEVICE, generator=gen)",
                      "inputs": "x, residual, weight, gate",
                      "reference": f"    x, residual, weight, gate = data\n    z = x + {scale} * residual\n"
                                   "    norm = z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + 1e-5)\n"
                                   f"    return norm * weight * {torch_gate} + {residual_out} * residual",
                      "params": "X, R, W, G", "unpack": "x, residual, weight, gate",
                      "call": "x, residual, weight, gate",
                      "body": "    x = tl.load(X + row * COLS + col, valid, other=0.0)\n"
                              "    residual = tl.load(R + row * COLS + col, valid, other=0.0)\n"
                              "    weight = tl.load(W + col, valid, other=0.0)\n"
                              "    gate = tl.load(G + row * COLS + col, valid, other=0.0)\n"
                              f"    z = x + {scale} * residual\n"
                              "    mean_square = tl.sum(z * z, 0) / COLS\n"
                              f"    value = z * tl.rsqrt(mean_square + 1e-5) * weight * ({tl_gate}) + {residual_out} * residual"})
    softmax_biases = (0.25, 0.75) if fresh else (0.0, 0.5, 1.0)
    softmax_temperatures = (0.75, 1.25) if fresh else (0.5, 1.0)
    softmax_residuals = (0.25,) if fresh else (0.0, 0.5)
    for bias_scale, temperature, residual_out in product(softmax_biases, softmax_temperatures, softmax_residuals):
        specs.append({"family": "masked_softmax_fusion", "name": f"softmax_b{_f(bias_scale)}_t{_f(temperature)}_r{_f(residual_out)}",
                      "generate": "    x = torch.randn((rows, cols), device=TEST_DEVICE, generator=gen)\n"
                                  "    mask = torch.rand((rows, cols), device=TEST_DEVICE, generator=gen) < 0.25\n"
                                  "    bias = torch.randn(cols, device=TEST_DEVICE, generator=gen)\n"
                                  "    residual = torch.randn((rows, cols), device=TEST_DEVICE, generator=gen)",
                      "inputs": "x, mask, bias, residual",
                      "reference": f"    x, mask, bias, residual = data\n    score = (x + {bias_scale} * bias) * {temperature}\n"
                                   "    probs = torch.softmax(score.masked_fill(mask, -1e4), dim=-1)\n"
                                   f"    return probs * (1.0 + {residual_out} * residual)",
                      "params": "X, M, B, R", "unpack": "x, mask, bias, residual",
                      "call": "x, mask, bias, residual",
                      "body": "    x = tl.load(X + row * COLS + col, valid, other=0.0)\n"
                              "    blocked = tl.load(M + row * COLS + col, valid, other=1)\n"
                              "    bias = tl.load(B + col, valid, other=0.0)\n"
                              "    residual = tl.load(R + row * COLS + col, valid, other=0.0)\n"
                              f"    score = (x + {bias_scale} * bias) * {temperature}\n"
                              "    score = tl.where(blocked, -1.0e4, score)\n"
                              "    score = tl.where(valid, score, -1.0e30)\n"
                              "    e = tl.exp(score - tl.max(score, 0))\n"
                              f"    value = e / tl.sum(e, 0) * (1.0 + {residual_out} * residual)"})
    layernorm_scales = (0.25, 0.75) if fresh else (0.0, 0.5, 1.0)
    layernorm_residuals = (0.25,) if fresh else (0.0, 0.5)
    for scale, gate_kind, residual_out in product(layernorm_scales, ("identity", "sigmoid"), layernorm_residuals):
        torch_gate = "gate" if gate_kind == "identity" else "torch.sigmoid(gate)"
        tl_gate = "gate" if gate_kind == "identity" else "1.0 / (1.0 + tl.exp(-gate))"
        specs.append({"family": "residual_layernorm_gate", "name": f"layernorm_s{_f(scale)}_{gate_kind}_r{_f(residual_out)}",
                      "generate": "    x = torch.randn((rows, cols), device=TEST_DEVICE, generator=gen)\n"
                                  "    residual = torch.randn((rows, cols), device=TEST_DEVICE, generator=gen)\n"
                                  "    weight = torch.rand(cols, device=TEST_DEVICE, generator=gen) + 0.5\n"
                                  "    gate = torch.randn((rows, cols), device=TEST_DEVICE, generator=gen)",
                      "inputs": "x, residual, weight, gate",
                      "reference": f"    x, residual, weight, gate = data\n    z = x + {scale} * residual\n"
                                   "    centered = z - z.mean(dim=-1, keepdim=True)\n"
                                   "    norm = centered * torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + 1e-5)\n"
                                   f"    return norm * weight * {torch_gate} + {residual_out} * residual",
                      "params": "X, R, W, G", "unpack": "x, residual, weight, gate",
                      "call": "x, residual, weight, gate",
                      "body": "    x = tl.load(X + row * COLS + col, valid, other=0.0)\n"
                              "    residual = tl.load(R + row * COLS + col, valid, other=0.0)\n"
                              "    weight = tl.load(W + col, valid, other=0.0)\n"
                              "    gate = tl.load(G + row * COLS + col, valid, other=0.0)\n"
                              f"    z = tl.where(valid, x + {scale} * residual, 0.0)\n"
                              "    centered = tl.where(valid, z - tl.sum(z, 0) / COLS, 0.0)\n"
                              "    variance = tl.sum(centered * centered, 0) / COLS\n"
                              f"    value = centered * tl.rsqrt(variance + 1e-5) * weight * ({tl_gate}) + {residual_out} * residual"})
    return specs


def build_panel(root: Path, *, fresh: bool = False) -> list[dict]:
    """Write the frozen train/holdout panel or an untouched parameter-shift panel."""
    root.mkdir(parents=True, exist_ok=False)
    shapes = FRESH_SHAPES if fresh else SHAPES
    seed = FRESH_SEED if fresh else SEED
    cases = []
    family_seen: dict[str, int] = {}
    for index, spec in enumerate(_specs(fresh=fresh)):
        local_index = family_seen.get(spec["family"], 0)
        family_seen[spec["family"]] = local_index + 1
        case = spec["name"]
        directory = root / case
        directory.mkdir()
        reference = REFERENCE.format(generate=spec["generate"], inputs=spec["inputs"],
                                     reference=spec["reference"])
        teacher = TEACHER.format(params=spec["params"], body=spec["body"],
                                 unpack=spec["unpack"], call=spec["call"])
        prompt = PROMPT.format(rows=shapes[1][0], cols=shapes[1][1],
                               reference=spec["reference"])
        tests = [{"rows": rows, "cols": cols, "seed": seed + index * 100 + j}
                 for j, (rows, cols) in enumerate(shapes)]
        task = {"tests": tests, "benchmarks": tests[1:], "device": "cuda"}
        for name, contents in {"reference.py": reference, "teacher.py": teacher,
                               "prompt.txt": prompt, "task.py": "from typing import Any\n\ninput_t = Any\noutput_t = Any\n",
                               "task.yml": json.dumps(task, sort_keys=True)}.items():
            (directory / name).write_text(contents, encoding="utf-8")
        cases.append({"case": case, "family": spec["family"],
                      "split": "fresh" if fresh else (
                          "holdout" if local_index in HOLDOUT_LOCAL[spec["family"]] else "train"),
                      "tests": tests,
                      "teacher_sha256": _sha(teacher), "prompt_sha256": _sha(prompt),
                      "reference_sha256": _sha(reference)})
    if fresh and len(cases) != 16:
        raise RuntimeError("Fresh panel size changed")
    if not fresh and (len(cases) != 54 or sum(case["split"] == "train" for case in cases) != 40):
        raise RuntimeError("Frontier panel size changed")
    manifest = json.dumps({"seed": seed, "cases": cases}, sort_keys=True, indent=2) + "\n"
    (root / "panel.json").write_text(manifest, encoding="utf-8")
    (root / "panel.sha256").write_text(_sha(manifest) + "\n", encoding="utf-8")
    return cases
