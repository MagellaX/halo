"""Frozen mixed training rows, prepared only from the original development split."""

from __future__ import annotations

import hashlib
import json

from . import gap_panel as panel

# Complete list of training prompts with 1..7 of eight passing in gap-v1, before online RL.
MIXED = (3, 6, 12, 14, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 48, 49, 50, 51, 52, 53,
         54, 55, 56, 57, 58, 59, 73, 75, 76, 77, 80, 83, 88, 89, 92, 94, 115, 119, 122, 128)
PANEL = "4a5b3b3646b20b83c439f0599fefa228587dba3000d4d8ff43e9b09ff0db19c9"

PICK = """
    a = {a}
    z = x + a * residual
    u = x * gate + a * residual
    selected = []
    for risk in [z.mean(1).abs(), u.mean(1).abs(), z.amax(1), x.abs().amax(1)]:
        if selected:
            risk[selected] = -float('inf')
        selected.append(int(risk.argmax()))
    return x[selected], residual[selected], weight, gate[selected]
"""


def probe(item):
    def risk(shape):
        n = shape["cols"]
        return ((1 << (n - 1).bit_length()) - n) / n**2

    spec = max(item["task"]["tests"], key=risk)
    a = (2 * item["id"] + 109) / 512
    ref = item["reference"].replace("    stride =", f"    rows = {spec['rows']}\n    stride =")
    marker = "    return x, residual, weight, gate"
    if ref.count(marker) != 1 or f"{a} * residual" not in ref and item["family"] != "sigmoid_mix":
        raise ValueError("Unexpected reference")
    return spec, ref.replace(marker, PICK.format(a=a))


def prepare_coverage(root):
    if panel.panel_sha() != PANEL or len(set(MIXED)) != 40:
        raise ValueError("Development panel mismatch")
    rows, task_hashes = [], {}
    for i in MIXED:
        item = panel.case(i)
        if item["split"] != "train":
            raise ValueError("Evaluation prompt in RL")
        name = item["name"]
        spec, stress_ref = probe(item)
        out = root / "panel" / name
        out.mkdir(exist_ok=True, parents=True)
        payload = {"reference.py": item["reference"], "task.py": panel.TASK, "prompt.txt": item["prompt"],
                   "stress_reference.py": stress_ref,
                   "task.yml": json.dumps({**item["task"], "benchmarks": []}),
                   "stress.yml": json.dumps({"device": "cuda", "tests": [spec], "benchmarks": []})}
        for path, text in payload.items():
            (out / path).write_text(text, encoding="utf-8")
        task_hashes[name] = panel._sha(json.dumps(payload, sort_keys=True))
        rows.append({"case": name, "prompt": item["prompt"], "family": item["family"], "split": "train"})
    data = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
    (root / "train.jsonl").write_bytes(data)
    return {"selected": len(rows), "mixed_correctness": len(rows), "reward_objective": "coverage",
            "task_hashes": task_hashes, "dataset_sha256": hashlib.sha256(data).hexdigest()}
