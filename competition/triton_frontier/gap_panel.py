"""Frozen formula and shape split for the verifier disagreement experiment."""

from __future__ import annotations

import json

from .panel import PROMPT, REFERENCE, TEACHER, _sha

SEED = 7934501
WIDTHS = (71, 109, 173, 233, 305, 451, 641, 957, 1211, 1859, 2569, 3967)
ROWS = (128, 4096, 256, 2048, 512, 128, 2048, 256, 1024, 512, 512, 256)
WARPS = (1, 2, 4, 8)
FAMILIES = ("silu_bias", "sigmoid_mix", "gate_skip",
            "rms_post", "rms_pre", "rms_blend",
            "center_post", "center_pre", "center_blend",
            "prob_residual", "prob_gate", "prob_blend")
COUNT = len(FAMILIES) * len(WIDTHS)
HELD = frozenset(FAMILIES[2::3])
TASK = "from typing import Any\ninput_t = Any\noutput_t = Any\n"
LOADS = """    x = tl.load(X + row * COLS + col, valid, other=0.0)
    residual = tl.load(R + row * COLS + col, valid, other=0.0)
    weight = tl.load(W + col, valid, other=0.0)
    gate = tl.load(G + row * COLS + col, valid, other=0.0)
"""
# Independent CPU streams with padded lengths make the first four rows a true prefix.
# Both verifiers receive the same float32 values for shared rows, including the weight.
GENERATE = """    stride = (cols + 15) // 16 * 16
    def matrix(offset):
        rng = torch.Generator(device="cpu").manual_seed(seed + offset)
        value = torch.randn((rows, stride), generator=rng)
        return value[:, :cols].contiguous().to(TEST_DEVICE)
    x, residual, gate = matrix(0), matrix(1), matrix(2)
    rng = torch.Generator(device="cpu").manual_seed(seed + 3)
    weight = (torch.rand(cols, generator=rng) + 0.5).to(TEST_DEVICE)"""


def formula(f, a, b):
    """PyTorch is the oracle. The independent Triton reduction must mask every padded lane."""
    ref = "    x, residual, weight, gate = data\n"
    body = LOADS
    z = f"x + {a} * residual"
    if f == 4 or f == 7:
        z = f"x * gate + {a} * residual"
    if f == 1:
        z = f"x + {a} * weight"
    ref += f"    z = {z}\n"
    body += f"    z = {z}\n"
    if f == 0:
        r = f"torch.nn.functional.silu(z) * weight + {b} * gate"
        t = f"z / (1.0 + tl.exp(-z)) * weight + {b} * gate"
    elif f == 1:
        r = f"torch.sigmoid(z) * gate + {b} * residual"
        t = f"gate / (1.0 + tl.exp(-z)) + {b} * residual"
    elif f == 2:
        r = f"(z * weight + {b} * residual) * torch.sigmoid(gate)"
        t = f"(z * weight + {b} * residual) / (1.0 + tl.exp(-gate))"
    elif f < 9:
        if f >= 6:
            ref += "    z = z - z.mean(dim=-1, keepdim=True)\n"
            body += "    z = tl.where(valid, z - tl.sum(z, 0) / COLS, 0.0)\n"
        ref += "    norm = z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + 1e-5)\n"
        body += "    norm = z * tl.rsqrt(tl.sum(z * z, 0) / COLS + 1e-5)\n"
        if f % 3 == 0:
            r = t = f"norm * weight + {b} * gate"
        elif f % 3 == 1:
            r = t = f"norm * weight + {b} * x"
        else:
            r = t = f"(norm + {b} * gate) * weight"
    else:
        ref += "    probs = torch.softmax(z, dim=-1)\n"
        body += ("    score = tl.where(valid, z, -1.0e30)\n"
                 "    exp = tl.exp(score - tl.max(score, 0))\n"
                 "    probs = exp / tl.sum(exp, 0)\n")
        r = t = (f"probs * weight + {b} * gate", f"probs * gate + {b} * weight",
                 f"(probs + {b} * gate) * weight")[f - 9]
    return ref + "    return " + r, body + "    value = " + t


def case(i):
    if not 0 <= i < COUNT:
        raise ValueError("Unrecognized case")
    f, j = divmod(i, len(WIDTHS))
    family = FAMILIES[f]
    a, b = (2 * i + 109) / 512, (2 * i + 181) / 512
    code, body = formula(f, a, b)
    w, rows = WIDTHS[j], ROWS[j]
    shapes = [(47, 64), (rows, w), (rows + 3, w + 2 * (w // 4) + 2)]
    tests = [{"rows": h, "cols": c, "seed": SEED + 11 * i + k} for k, (h, c) in enumerate(shapes)]
    task = {"tests": tests, "benchmarks": tests[1:], "device": "cuda"}
    prompt = ("The weight is a contiguous vector of shape (cols,). All other inputs have shape (rows, cols).\n"
              + PROMPT.format(rows=rows, cols=w, reference=code))
    reference = REFERENCE.format(generate=GENERATE, inputs="x, residual, weight, gate", reference=code)
    teacher = TEACHER.format(params="X, R, W, G", body=body, unpack="x, residual, weight, gate",
                             call="x, residual, weight, gate")
    return {"id": i, "name": f"{family}-{j:02d}", "family": family, "split": "test" if family in HELD else "train",
            "rows": rows, "cols": w, "prompt": prompt, "prompt_sha256": _sha(prompt), "reference": reference,
            "teacher": teacher, "task": task}


def panel_sha():
    return _sha(json.dumps([case(i) for i in range(COUNT)], sort_keys=True))


def candidates(item):
    """Separate controlled alternatives from sampled model outputs. No candidate sees probe labels."""
    base = item["teacher"]
    needle = "triton.next_power_of_2(cols))"
    configs = [base.replace(needle, f"triton.next_power_of_2(cols), num_warps={w})") for w in WARPS]
    # One correct source, two lower precision intermediates, and clipping an input tail.
    variants = [base]
    for expr in ("x.to(tl.float16).to(tl.float32)", "x.to(tl.bfloat16).to(tl.float32)",
                 "tl.minimum(4.0, tl.maximum(-4.0, x))"):
        variants.append(base.replace("    z = ", f"    x = {expr}\n    z = ", 1))
    if len(set(variants + configs)) != 8:
        raise ValueError("Degenerate implementation set")
    return {"launch": configs, "precision": variants}
