"""Frozen out-of-family evaluation for prefix sums and log-sum-exp fusion."""

from __future__ import annotations

import hashlib
import json
from itertools import product
from pathlib import Path

from .panel import FRESH_SHAPES, PROMPT, REFERENCE, TEACHER

SEED = 20261211


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _specs() -> list[dict]:
    specs = []
    generate = ("    x = torch.randn((rows, cols), device=TEST_DEVICE, generator=gen)\n"
                "    bias = torch.randn(cols, device=TEST_DEVICE, generator=gen)\n"
                "    gate = torch.randn((rows, cols), device=TEST_DEVICE, generator=gen)\n"
                "    residual = torch.randn((rows, cols), device=TEST_DEVICE, generator=gen)")
    common = {"generate": generate, "inputs": "x, bias, gate, residual",
              "params": "X, B, G, R", "unpack": "x, bias, gate, residual",
              "call": "x, bias, gate, residual"}
    loads = ("    x = tl.load(X + row * COLS + col, valid, other=0.0)\n"
             "    bias = tl.load(B + col, valid, other=0.0)\n"
             "    gate = tl.load(G + row * COLS + col, valid, other=0.0)\n"
             "    residual = tl.load(R + row * COLS + col, valid, other=0.0)\n")
    for scale, residual_scale in product((0.25, 0.75), (0.25, 0.75)):
        suffix = f"s{str(scale).replace('.', 'p')}_r{str(residual_scale).replace('.', 'p')}"
        specs.append({**common, "family": "prefix_sum_gate", "name": f"prefix_{suffix}",
                      "reference": "    x, bias, gate, residual = data\n"
                                   f"    z = torch.cumsum(x + {scale} * bias, dim=-1)\n"
                                   f"    return z * torch.sigmoid(gate) + {residual_scale} * residual",
                      "body": loads + f"    z = tl.cumsum(tl.where(valid, x + {scale} * bias, 0.0), 0)\n"
                                      "    gated = z / (1.0 + tl.exp(-gate))\n"
                                      f"    value = gated + {residual_scale} * residual"})
        specs.append({**common, "family": "logsumexp_gate", "name": f"logsumexp_{suffix}",
                      "reference": "    x, bias, gate, residual = data\n"
                                   f"    score = x + {scale} * bias\n"
                                   "    lse = torch.logsumexp(score, dim=-1, keepdim=True)\n"
                                   f"    return (score - lse) * torch.sigmoid(gate) + {residual_scale} * residual",
                      "body": loads + f"    score = tl.where(valid, x + {scale} * bias, -1.0e30)\n"
                                      "    m = tl.max(score, 0)\n"
                                      "    lse = m + tl.log(tl.sum(tl.exp(score - m), 0))\n"
                                      "    gated = (score - lse) / (1.0 + tl.exp(-gate))\n"
                                      f"    value = gated + {residual_scale} * residual"})
    return specs


def build_novel_panel(root: Path) -> list[dict]:
    """Create eight deterministic cases with no operator family in training."""
    root.mkdir(parents=True, exist_ok=False)
    cases = []
    for index, spec in enumerate(_specs()):
        directory = root / spec["name"]
        directory.mkdir()
        reference = REFERENCE.format(generate=spec["generate"], inputs=spec["inputs"],
                                     reference=spec["reference"])
        teacher = TEACHER.format(params=spec["params"], body=spec["body"],
                                 unpack=spec["unpack"], call=spec["call"])
        prompt = PROMPT.format(rows=FRESH_SHAPES[1][0], cols=FRESH_SHAPES[1][1],
                               reference=spec["reference"])
        tests = [{"rows": rows, "cols": cols, "seed": SEED + index * 100 + j}
                 for j, (rows, cols) in enumerate(FRESH_SHAPES)]
        task = {"tests": tests, "benchmarks": tests[1:], "device": "cuda"}
        for name, contents in {"reference.py": reference, "teacher.py": teacher,
                               "prompt.txt": prompt,
                               "task.py": "from typing import Any\n\ninput_t = Any\noutput_t = Any\n",
                               "task.yml": json.dumps(task, sort_keys=True)}.items():
            (directory / name).write_text(contents, encoding="utf-8")
        cases.append({"case": spec["name"], "family": spec["family"], "split": "novel",
                      "tests": tests, "teacher_sha256": _sha(teacher),
                      "prompt_sha256": _sha(prompt), "reference_sha256": _sha(reference)})
    if len(cases) != 8:
        raise RuntimeError("Novel panel size changed")
    manifest = json.dumps({"seed": SEED, "cases": cases}, sort_keys=True, indent=2) + "\n"
    (root / "panel.json").write_text(manifest, encoding="utf-8")
    (root / "panel.sha256").write_text(_sha(manifest) + "\n", encoding="utf-8")
    return cases
