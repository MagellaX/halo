"""Paired semantic edits for an unseen, independently seeded one-turn evaluation."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from .analyze_fresh_eval import SEEDS, load_rows, outcomes
from .panel import PROMPT, REFERENCE, TEACHER, _sha, _specs

VARIANTS = ("control", "changed")


def _replace(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"Ambiguous contrast edit: {old}")
    return text.replace(old, new)


def _edit(spec: dict) -> tuple[str, str]:
    """Change one operation order. Match it in the independent teacher implementation."""
    ref, body = spec["reference"], spec["body"]
    family = spec["family"]
    if family == "swiglu_residual":
        return (
            _replace(ref, "silu(z) * up", "silu(z * up)"),
            _replace(body, "z / (1.0 + tl.exp(-z)) * up", "(z * up) / (1.0 + tl.exp(-(z * up)))"),
        )
    if family == "masked_softmax_fusion":
        # Apply modulation to the logits before masking. Keep the blocked sentinel fixed.
        term = " * (1.0 + 0.25 * residual)"
        ref = _replace(ref, "return probs" + term, "return probs")
        body = _replace(body, "tl.sum(e, 0)" + term, "tl.sum(e, 0)")
        return (
            _replace(ref, "\n    probs =", term + "\n    probs ="),
            _replace(body, "\n    score = tl.where(blocked", term + "\n    score = tl.where(blocked"),
        )
    if family not in {"residual_norm_gate", "residual_layernorm_gate"}:
        raise ValueError(f"Unknown contrast family: {family}")
    # Gate the skip term too, moving it from outside to inside the product.
    prefix = "norm * weight"
    teacher = ("z * tl.rsqrt(mean_square + 1e-5) * weight" if family == "residual_norm_gate"
               else "centered * tl.rsqrt(variance + 1e-5) * weight")
    skip = " + 0.25 * residual"
    return (
        _replace(_remove_tail(ref, skip), prefix, f"({prefix}{skip})"),
        _replace(_remove_tail(body, skip), teacher, f"({teacher}{skip})"),
    )


def _remove_tail(text: str, suffix: str) -> str:
    if not text.endswith(suffix):
        raise ValueError("Expected residual at the output")
    return text.removesuffix(suffix)


def build_contrast_panel(root: Path, seed: int) -> list[dict]:
    """Build 16 matched pairs. A judge supplies the seed after checkpoint selection."""
    if not 0 <= seed < 2**31:
        raise ValueError("A nonnegative 31-bit panel seed is required")
    root.mkdir(parents=True, exist_ok=False)
    cases = []
    for idx, spec in enumerate(_specs(fresh=True)):
        key = hashlib.sha256(f"semantic-v1/{seed}/{idx}".encode()).digest()
        # Nonzero odd multiples of 1/1024, never a training-grid coefficient.
        scale = (257 + 2 * (16 * (key[0] % 32) + idx)) / 1024
        offset = int.from_bytes(key[2:6], "big")
        shapes = [(31 + key[6] % 23, 64), (65 + key[7] % 48, 129 + 2 * (key[8] % 63)),
                  (128 + key[9] % 64, 513 + 2 * key[10])]
        tests = [{"rows": r, "cols": c, "seed": offset + i} for i, (r, c) in enumerate(shapes)]
        task = {"tests": tests, "benchmarks": tests[1:], "device": "cuda"}
        vector = "bias" if "bias" in spec["inputs"] else "weight"
        layout = (f"The {vector} input is a contiguous vector of shape (cols,). "
                  "All other inputs have shape (rows, cols).\n")
        pair = f"pair_{idx:02d}"
        changed = _edit(spec)
        for variant, (ref, body) in zip(VARIANTS, [(spec["reference"], spec["body"]), changed], strict=True):
            # Vary the skip coefficient, never the input scale or softmax temperature.
            old = "0.75" if spec["name"].endswith("r0p75") else "0.25"
            term = f"{old} * residual"
            # A normalization input can also use 0.25. The skip is the last occurrence.
            ref = _replace_last(ref, term, f"{scale} * residual")
            body = _replace_last(body, term, f"{scale} * residual")
            reference = REFERENCE.format(generate=spec["generate"], inputs=spec["inputs"], reference=ref)
            teacher = TEACHER.format(params=spec["params"], body=body, unpack=spec["unpack"], call=spec["call"])
            prompt = layout + PROMPT.format(rows=shapes[1][0], cols=shapes[1][1], reference=ref)
            case = f"{pair}_{variant}"
            directory = root / case
            directory.mkdir()
            files = {
                "prompt.txt": prompt, "reference.py": reference, "teacher.py": teacher,
                "task.py": "from typing import Any\n\ninput_t = Any\noutput_t = Any\n",
                "task.yml": json.dumps(task, sort_keys=True),
            }
            for filename, content in files.items():
                (directory / filename).write_text(content, encoding="utf-8", newline="\n")
            cases.append({
                "case": case, "family": spec["family"], "split": "contrast", "pair": pair,
                "variant": variant, "draw_index": idx, "tests": tests,
                "prompt_sha256": _sha(prompt), "reference_sha256": _sha(reference),
                "teacher_sha256": _sha(teacher), "task_sha256": _sha(files["task.yml"]),
            })
    if len(cases) != 32 or len({c["prompt_sha256"] for c in cases}) != 32:
        raise RuntimeError("Expected 32 unique prompts")
    manifest = json.dumps({"seed": seed, "cases": cases}, sort_keys=True, indent=2) + "\n"
    (root / "panel.json").write_text(manifest, encoding="utf-8", newline="\n")
    (root / "panel.sha256").write_text(_sha(manifest) + "\n", encoding="utf-8", newline="\n")
    return cases


def _replace_last(text: str, old: str, new: str) -> str:
    before, found, after = text.rpartition(old)
    if not found:
        raise ValueError("Missing skip coefficient")
    return before + new + after


def score_pairs(cases: list[dict], path: Path) -> dict:
    """Retain failed outputs. Neither a family nor a sampling seed is a new task."""
    rows = load_rows(path)
    if len(cases) != 32 or set(rows) != {(c["case"], seed) for c in cases for seed in SEEDS}:
        raise ValueError("Incomplete paired evaluation")
    counts = Counter()
    families = {}
    for idx in range(16):
        left, right = cases[2 * idx:2 * idx + 2]
        if (left["pair"] != right["pair"] or left["tests"] != right["tests"]
                or left["family"] != right["family"] or (left["variant"], right["variant"]) != VARIANTS):
            raise ValueError("Incorrectly matched pair")
        family = families.setdefault(left["family"], Counter())
        for seed in sorted(SEEDS):
            pair = []
            for c in (left, right):
                row = rows[c["case"], seed]
                v = row["verdict"]
                if (row["prompt_sha256"] != c["prompt_sha256"] or row["family"] != c["family"]
                        or _sha(row["source"]) != row["source_sha256"] or row["turns"] != 1
                        or row["draw_seed"] != seed + 1000 * idx or v["n_tests"] != 3
                        or v["gate"] != "triton-v2-cudagraph" or v["benchmark_baseline"] != "compiled"
                        or v["all_pass"] != (v["n_pass"] == 3)):
                    raise ValueError("Incompatible draw")
                if v["all_pass"] and (not v["triton_launches"] or not v["geom_speedup"]
                                      or not math.isfinite(v["geom_speedup"]) or v["geom_speedup"] <= 0):
                    raise ValueError("Missing GPU measurement")
                pair.append(outcomes(row))
            a, b = pair
            metrics = {"draw_pairs": 1, "control_correct": a[0], "changed_correct": b[0],
                       "both_correct": a[0] * b[0], "control_fast": a[1], "changed_fast": b[1],
                       "both_fast": a[1] * b[1],
                       "identical_code": int(rows[left["case"], seed]["source_sha256"] ==
                                             rows[right["case"], seed]["source_sha256"])}
            counts.update(metrics)
            family.update(metrics)
    return {"pairs": 16, "total": dict(counts), "by_family": families}
