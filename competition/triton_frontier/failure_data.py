"""Training near two historical probe misses and a separate test of related fusions.

Transfer prompts 58 and 59 are now training data. No historical programs or
verdicts are used. Only those two prompts have observed misses in this panel.
"""

from __future__ import annotations

import json

from . import coverage_data, gap_transfer
from .gap_panel import GENERATE, PROMPT, REFERENCE, TASK, _sha

# The first two shapes come from the original gated softmax tasks. The other
# widths sample the interiors and edges of several power-of-two padding ranges.
SHAPES = ((128, 3073), (256, 4095), (256, 1535), (512, 2049), (192, 2689), (256, 3329), (192, 3585), (128, 4609))
EVAL_SHAPES = ((384, 1793), (224, 2815), (192, 3713), (160, 4353))

# (family, input to the reduction, output after the reduction)
TRAIN = (
    ("prob_triple", "x + {a} * residual * gate", "y * weight + x"),
    ("prob_gate_skip", "x + {a} * residual * gate", "y * weight + gate"),
    ("prob_scaled", "x + {a} * residual * weight", "y * gate + residual"),
    ("prob_product", "x * gate + {a} * residual", "y * weight + x"),
    ("center_triple", "x + {a} * residual * gate", "y * weight + x"),
    ("center_scaled", "x * weight + {a} * residual * gate", "y + residual"),
)
EVAL = (
    ("prob_gate_sum", "(x + {a} * residual) * gate", "y * weight + residual"),
    ("prob_scale_skip", "x * weight + {a} * residual", "(y + x) * gate"),
    ("center_scale_sum", "(x + {a} * residual) * weight", "y * gate + x"),
    ("center_products", "x * gate + {a} * residual * weight", "y + x * weight"),
)
COUNT = len(TRAIN) * len(SHAPES)
EVAL_COUNT = len(EVAL) * len(EVAL_SHAPES)
SEED = 13500107


def _case(i, *, train):
    formulas, shapes = (TRAIN, SHAPES) if train else (EVAL, EVAL_SHAPES)
    if not 0 <= i < len(formulas) * len(shapes):
        raise ValueError(i)
    f, j = divmod(i, len(shapes))
    family, expr, output = formulas[f]
    # Continue the original coefficient schedule across both panels. The frozen
    # probe uses this index to recover a, independently of the local case ID.
    k = 58 + (0 if train else COUNT) + i
    common = {
        "id": i,
        "coefficient_id": k,
        "split": "train" if train else "test",
        "name": f"failure-{family}-{j:02d}",
    }
    if train and i < 2:
        return {**gap_transfer.case(k), **common}
    rows, cols = shapes[j]
    z = expr.format(a=(2 * k + 109) / 512)
    code = f"    x, residual, weight, gate = data\n    z = {z}\n"
    if family.startswith("center_"):
        code += (
            "    centered = z - z.mean(dim=-1, keepdim=True)\n"
            "    y = centered * torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + 1e-5)\n"
        )
    else:
        code += "    y = torch.softmax(z, dim=-1)\n"
    code += f"    return {output}"
    prompt = (
        "The weight is a contiguous vector of shape (cols,). All other inputs have shape (rows, cols).\n"
        + PROMPT.format(rows=rows, cols=cols, reference=code)
    )
    tests = [(59, 128 if train else 256), (rows, cols), (rows + 7, cols + 2 * (cols // 7) + 6)]
    specs = [{"rows": h, "cols": w, "seed": SEED + 17 * k + t} for t, (h, w) in enumerate(tests)]
    return {
        **common,
        "family": family,
        "rows": rows,
        "cols": cols,
        "prompt": prompt,
        "prompt_sha256": _sha(prompt),
        "task_py": TASK,
        "reference": REFERENCE.format(generate=GENERATE, inputs="x, residual, weight, gate", reference=code),
        "task": {"device": "cuda", "tests": specs, "benchmarks": []},
    }


def case(i):
    return _case(i, train=True)


def eval_case(i):
    return _case(i, train=False)


def panel_sha():
    return _sha(json.dumps([case(i) for i in range(COUNT)], sort_keys=True))


def eval_panel_sha():
    return _sha(json.dumps([eval_case(i) for i in range(EVAL_COUNT)], sort_keys=True))


def probe(item):
    return coverage_data.probe({**item, "id": item["coefficient_id"]})


def prepare_coverage(root):
    rows, task_hashes = [], {}
    for i in range(COUNT):
        item = case(i)
        name = item["name"]
        if item["split"] != "train" or name in task_hashes:
            raise ValueError("Invalid training panel")
        spec, stress_ref = probe(item)
        out = root / "panel" / name
        out.mkdir(exist_ok=True, parents=True)
        payload = {
            "reference.py": item["reference"],
            "task.py": item["task_py"],
            "prompt.txt": item["prompt"],
            "stress_reference.py": stress_ref,
            "task.yml": json.dumps(item["task"]),
            "stress.yml": json.dumps({"device": "cuda", "tests": [spec], "benchmarks": []}),
        }
        for path, text in payload.items():
            (out / path).write_text(text, encoding="utf-8", newline="\n")
        task_hashes[name] = _sha(json.dumps(payload, sort_keys=True))
        rows.append({"case": name, "prompt": item["prompt"], "family": item["family"], "split": "train"})
    data = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    (root / "train.jsonl").write_bytes(data.encode())
    return {
        "selected": len(rows),
        "mixed_correctness": None,
        "reward_objective": "coverage",
        "task_hashes": task_hashes,
        "dataset_sha256": _sha(data),
        "panel_sha256": panel_sha(),
    }
