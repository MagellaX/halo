"""18 adapted external formulas and a distinct 32-prompt transfer test. No training examples."""

from __future__ import annotations

import json

from . import rl_external_panel as external
from .gap_panel import GENERATE, PROMPT, REFERENCE, TASK, _sha

FUSED = ("center_after_gate", "center_input_product", "rms_product", "rms_bias",
         "prob_weighted", "prob_gate_input", "sigmoid_residual", "silu_skip")
WIDTH = (93, 509, 1597, 3281)
COUNT = external.COUNT + len(FUSED) * len(WIDTH)
DRAWS = 4
SEED = 128419


def case(i):
    if not 0 <= i < COUNT:
        raise ValueError(i)
    if i < external.COUNT:
        return {**external.case(i), "split": "external"}
    f, j = divmod(i - external.COUNT, len(WIDTH))
    w, h = WIDTH[j], (192, 640, 320, 160)[j]
    expr = ("x + gate * weight", "x * residual + gate", "x * weight + gate",
            "x + weight + residual", "x * weight + residual", "x + gate * residual",
            "gate + x * weight", "x * weight + residual")[f]
    code = f"    x, residual, weight, gate = data\n    z = {expr}\n"
    if f < 2:
        code += "    z = z - z.mean(dim=-1, keepdim=True)\n"
    if f < 4:
        code += "    y = z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + 1e-5)\n"
    elif f < 6:
        code += "    y = torch.softmax(z, dim=-1)\n"
    elif f == 6:
        code += "    y = torch.sigmoid(z)\n"
    else:
        code += "    y = torch.nn.functional.silu(z)\n"
    code += "    return " + ("y * weight + residual", "y * weight + x", "y * residual + x", "y * gate + x",
                             "y * gate + x", "y * weight + residual", "y * residual + x", "y * gate + x")[f]
    prompt = ("The weight is a contiguous vector of shape (cols,). All other inputs have shape (rows, cols).\n"
              + PROMPT.format(rows=h, cols=w, reference=code))
    tests = [{"rows": r, "cols": c, "seed": SEED + 1000 + 7 * i + k}
             for k, (r, c) in enumerate(((41, 256), (h, w), (h + 9, w + 2 * (w // 5) + 4)))]
    return {"id": i, "name": f"{FUSED[f]}-{j}", "family": FUSED[f], "split": "fused", "rows": h,
            "cols": w, "prompt": prompt, "prompt_sha256": _sha(prompt), "task_py": TASK,
            "reference": REFERENCE.format(generate=GENERATE, inputs="x, residual, weight, gate", reference=code),
            "task": {"device": "cuda", "tests": tests, "benchmarks": []}}


def panel_sha():
    return _sha(json.dumps([case(i) for i in range(COUNT)], sort_keys=True))
