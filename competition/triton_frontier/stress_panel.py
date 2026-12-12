"""Frozen larger-shape transfer panel using unseen dimensions and seeds."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .panel import PROMPT, REFERENCE, TEACHER, _specs

SEED = 20261212
SHAPES = ((128, 512), (256, 2048), (512, 4096))


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def build_stress_panel(root: Path) -> list[dict]:
    """Write 16 parameter-shift cases at dimensions beyond training and fresh eval."""
    root.mkdir(parents=True, exist_ok=False)
    cases = []
    for index, spec in enumerate(_specs(fresh=True)):
        directory = root / spec["name"]
        directory.mkdir()
        reference = REFERENCE.format(generate=spec["generate"], inputs=spec["inputs"],
                                     reference=spec["reference"])
        teacher = TEACHER.format(params=spec["params"], body=spec["body"],
                                 unpack=spec["unpack"], call=spec["call"])
        prompt = PROMPT.format(rows=SHAPES[1][0], cols=SHAPES[1][1],
                               reference=spec["reference"])
        tests = [{"rows": rows, "cols": cols, "seed": SEED + index * 100 + j}
                 for j, (rows, cols) in enumerate(SHAPES)]
        task = {"tests": tests, "benchmarks": tests[1:], "device": "cuda"}
        for name, contents in {"reference.py": reference, "teacher.py": teacher,
                               "prompt.txt": prompt,
                               "task.py": "from typing import Any\n\ninput_t = Any\noutput_t = Any\n",
                               "task.yml": json.dumps(task, sort_keys=True)}.items():
            (directory / name).write_text(contents, encoding="utf-8")
        cases.append({"case": spec["name"], "family": spec["family"], "split": "stress",
                      "tests": tests, "teacher_sha256": _sha(teacher),
                      "prompt_sha256": _sha(prompt), "reference_sha256": _sha(reference)})
    if len(cases) != 16 or len({case["family"] for case in cases}) != 4:
        raise RuntimeError("Stress panel coverage changed")
    manifest = json.dumps({"seed": SEED, "cases": cases}, sort_keys=True, indent=2) + "\n"
    (root / "panel.json").write_text(manifest, encoding="utf-8")
    (root / "panel.sha256").write_text(_sha(manifest) + "\n", encoding="utf-8")
    return cases
