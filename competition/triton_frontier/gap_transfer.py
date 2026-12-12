"""Independent transfer for the locked four-row stress probe and masking risk screen."""

from __future__ import annotations

import json

from .gap_panel import GENERATE, PROMPT, REFERENCE, TASK, _sha

SEED = 97501321
SHARDS = 4
WIDTHS = (65, 127, 145, 255, 345, 513, 767, 1023, 1153, 2047, 3073, 4095)
ROWS = (512, 256, 2048, 1024, 256, 1024, 512, 128, 256, 512, 128, 256)
FAMILIES = ("center_bias", "center_triple", "center_mix", "prob_bias", "prob_triple", "prob_mix", "rms_mix", "silu_mix")
COUNT = len(FAMILIES) * len(WIDTHS)


def case(i):
    if not 0 <= i < COUNT:
        raise ValueError(i)
    f, j = divmod(i, len(WIDTHS))
    a, b = (2 * i + 109) / 512, (3 * i + 111) / 1024
    w, rows = WIDTHS[j], ROWS[j]
    z = (f"x + {a} * residual + {b} * weight", f"x + {a} * residual * gate", f"x * gate + {a} * residual")[f % 3]
    pre = f"    x, residual, weight, gate = data\n    z = {z}\n"
    if f < 3:
        pre += ("    centered = z - z.mean(dim=-1, keepdim=True)\n"
                "    y = centered * torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + 1e-5)\n")
    elif f < 6:
        pre += "    y = torch.softmax(z, dim=-1)\n"
    elif f == 6:
        pre += "    y = z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + 1e-5)\n"
    else:
        pre += "    y = torch.nn.functional.silu(z)\n"
    code = pre + ("    return y * weight + residual", "    return y * weight + x",
                  f"    return y * weight + {b} * residual")[f % 3]
    prompt = ("The weight is a contiguous vector of shape (cols,). All other inputs have shape (rows, cols).\n"
              + PROMPT.format(rows=rows, cols=w, reference=code))
    # Third shape crosses boundaries in both directions of the padding fraction.
    shapes = [(59, 128), (rows, w), (rows + 7, w + 2 * (w // 7) + 6)]
    tests = [{"rows": h, "cols": c, "seed": SEED + 17 * i + k} for k, (h, c) in enumerate(shapes)]
    return {"id": i, "name": f"{FAMILIES[f]}-{j:02d}", "family": FAMILIES[f], "rows": rows, "cols": w,
            "prompt": prompt, "prompt_sha256": _sha(prompt), "task": {"device": "cuda", "tests": tests,
            "benchmarks": []}, "reference": REFERENCE.format(generate=GENERATE,
                inputs="x, residual, weight, gate", reference=code), "task_py": TASK}


def panel_sha():
    return _sha(json.dumps([case(i) for i in range(COUNT)], sort_keys=True))
