"""Bounded, correctness-only adaptations of KernelBench-Verified Level 1.

All 18 original tasks previously failed reference preflight. These are new shapes
and prompts for those published formulas. Some primitives also occur in SFT.
"""

# MIT License
#
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import hashlib
import json

from .external_kernelbench import UPSTREAM_COMMIT
from .gap_panel import TASK

# The original manifest links each problem ID to its exact filename and upstream SHA-256.
UPSTREAM = f"https://github.com/facebookresearch/kernel_bench_verified/tree/{UPSTREAM_COMMIT}/KernelBench/level1"
FORMULAS = (
    (19, "relu", "pointwise", "torch.relu(x)"),
    (20, "leaky_relu", "pointwise", "torch.nn.functional.leaky_relu(x, negative_slope=0.01)"),
    (21, "sigmoid", "pointwise", "torch.sigmoid(x)"),
    (22, "tanh", "pointwise", "torch.tanh(x)"),
    (23, "softmax", "row_reduction", "torch.softmax(x, dim=1)"),
    (24, "log_softmax", "row_reduction", "torch.log_softmax(x, dim=1)"),
    (25, "swish", "pointwise", "x * torch.sigmoid(x)"),
    (26, "gelu", "pointwise", "torch.nn.functional.gelu(x)"),
    (27, "selu", "pointwise", "torch.selu(x)"),
    (28, "hard_sigmoid", "pointwise", "torch.nn.functional.hardsigmoid(x)"),
    (29, "softplus", "pointwise", "torch.nn.functional.softplus(x)"),
    (30, "softsign", "pointwise", "x / (1 + torch.abs(x))"),
    (32, "hard_tanh", "pointwise", "torch.nn.functional.hardtanh(x, min_val=-1.0, max_val=1.0)"),
    (37, "frobenius", "global_normalization", 'x / torch.norm(x, p="fro")'),
    (38, "l1", "row_reduction", "x / torch.mean(torch.abs(x), dim=1, keepdim=True)"),
    (39, "l2", "row_reduction", "x / torch.norm(x, p=2, dim=1, keepdim=True)"),
    (94, "mse", "loss", "torch.mean((predictions - targets) ** 2)"),
    (96, "huber", "loss", "torch.nn.functional.smooth_l1_loss(predictions, targets)"),
)
COUNT = len(FORMULAS)
# Preserve rank, reduction axes and output shape. Replace billion-element inputs with
# a regular width and two irregular widths that exercise different amounts of padding.
MATRIX_SHAPES = ((83, 256), (384, 1543), (247, 3581))
SPATIAL_SHAPES = ((19, 64), (53, 131), (97, 237))
SEED = 92150713
PROMPT = """Implement this CUDA computation entirely in Triton. The data tuple
contains {inputs}. All inputs are contiguous float32 tensors of shape {shape}
in this example. Support changing values and sizes including odd widths.
Return {output}. The Python wrapper may inspect metadata, allocate tensors,
and launch Triton JIT kernels. Compute no tensor values in the wrapper.

```python
{function}
```

Return one Python file defining custom_kernel(data), with no tests or prose.
"""
REFERENCE = """import torch

TEST_DEVICE = "cuda"


def generate_input(rows: int, cols: int, seed: int, std: int):
    shape = {shape}
    rng = torch.Generator(device="cpu").manual_seed(seed)

    def sample():
        if std == 0:
            return torch.rand(shape, generator=rng, dtype=torch.float32)
        return torch.randn(shape, generator=rng, dtype=torch.float32) * std

    {generate}


{function}
"""
# The first test retains the upstream scaled prediction distribution. Signed
# input pairs on the other two tests exercise both branches of the Huber loss.
LOSS_INPUTS = """scale = torch.rand((), generator=rng) if std == 0 else 1.0
    return (sample() * scale).to(TEST_DEVICE), sample().to(TEST_DEVICE)"""


def case(i: int) -> dict:
    """Build an offline panel item, keeping the original problem ID separate from the draw index."""
    if not 0 <= i < COUNT:
        raise ValueError(f"Unknown external case {i}")
    problem, name, family, expr = FORMULAS[i]
    spatial = family == "global_normalization"
    loss = family == "loss"
    shapes = SPATIAL_SHAPES if spatial else MATRIX_SHAPES
    rows, cols = shapes[1]
    tests = [
        {"rows": r, "cols": c, "seed": SEED + 10 * problem + j, "std": std}
        for j, ((r, c), std) in enumerate(zip(shapes, (0, 1, 5), strict=True))
    ]
    unpack = "predictions, targets" if loss else "x,"
    function = f"def ref_kernel(data):\n    {unpack} = data\n    return {expr}"
    prompt = PROMPT.format(
        inputs="two tensors, predictions and targets" if loss else "a single tensor x",
        shape=(2, 4, rows, cols) if spatial else (rows, cols),
        output="a scalar float32 CUDA tensor of shape ()" if loss else "a float32 CUDA tensor of the input shape",
        function=function,
    )
    reference = REFERENCE.format(
        shape="(2, 4, rows, cols)" if spatial else "(rows, cols)",
        generate=LOSS_INPUTS if loss else "return (sample().to(TEST_DEVICE),)",
        function=function,
    )
    return {
        "id": i,
        "name": f"kbv-{problem:03d}-{name}",
        "family": family,
        "upstream": UPSTREAM,
        "problem_id": problem,
        "rows": rows,
        "cols": cols,
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "reference": reference,
        "task": {"tests": tests, "device": "cuda", "benchmarks": []},
        "task_py": TASK,
    }


def panel_sha() -> str:
    return hashlib.sha256(json.dumps([case(i) for i in range(COUNT)], sort_keys=True).encode()).hexdigest()
