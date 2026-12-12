"""Adapt bounded DRTriton SFT pairs for an independently verified Halo curriculum.

The MIT upstream data stays outside this repository. This program writes
candidate tasks only; a GPU verifier must accept every teacher before SFT.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

UPSTREAM = "siqi00/DRTriton-Data"
UPSTREAM_REPO = "https://github.com/Optimization-AI/DRTriton"
UPSTREAM_COMMIT = "0fa74a3a7a64b407db4e25789070fec165dafdf7"
MAX_INPUT_ELEMENTS = 262_144
MAX_TOTAL_INPUT_ELEMENTS = 524_288
QUOTAS = {0: 38, 1: 64, 2: 32}
SEEDS = (731, 732)


def strict_source_validator():
    """Load the source-only AST rules from the actual Halo GPU verifier."""
    path = Path(__file__).resolve().parents[1] / "triton_gate" / "verifier.py"
    module = ast.parse(path.read_text(encoding="utf-8"))
    script = next(node.value.value for node in module.body
                  if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id == "_PROGRAM"
                          for target in node.targets))
    parsed = ast.parse(script)
    names = {"_IMPORTS", "_DENIED_NAMES", "_WRAPPER_CALLS", "_METADATA_CALLS",
             "_call_name", "validate_source"}
    selected = [node for node in parsed.body if isinstance(node, ast.FunctionDef)
                and node.name in names or isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id in names
                        for target in node.targets)]
    namespace = {"ast": ast}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["validate_source"]


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def input_elements(source: str) -> tuple[int, int] | None:
    tree = ast.parse(source)
    fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
              and node.name == "get_inputs")
    sizes = []
    for call in (node for node in ast.walk(fn) if isinstance(node, ast.Call)):
        name = ast.unparse(call.func)
        if name not in {"torch.randn", "torch.rand", "torch.zeros", "torch.ones",
                        "torch.empty", "torch.randint"}:
            continue
        if not call.args:
            return None
        try:
            first = ast.literal_eval(call.args[0])
        except (ValueError, TypeError):
            return None
        dims = first if isinstance(first, (list, tuple)) else (first,)
        if not dims or any(not isinstance(dim, int) or dim < 1 for dim in dims):
            return None
        sizes.append(math.prod(dims))
    if not sizes or max(sizes) > MAX_INPUT_ELEMENTS or sum(sizes) > MAX_TOTAL_INPUT_ELEMENTS:
        return None
    return max(sizes), sum(sizes)


def op_signature(source: str) -> str:
    tree = ast.parse(source)
    fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
              and node.name == "fused_operator")
    names = sorted({ast.unparse(call.func) for call in ast.walk(fn)
                    if isinstance(call, ast.Call) and
                    ast.unparse(call.func).startswith(("torch.", "F."))})
    return "+".join(names)


def teacher_source(response: str) -> str | None:
    if "<triton_code>" not in response or "</triton_code>" not in response:
        return None
    code = response.split("<triton_code>", 1)[1].split("</triton_code>", 1)[0]
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    entry = [node for node in tree.body if isinstance(node, ast.FunctionDef)
             and node.name == "triton_fused_operator"]
    if len(entry) != 1 or entry[0].decorator_list or not any(
        isinstance(node, ast.FunctionDef) and node.decorator_list for node in tree.body
    ):
        return None
    if not all(isinstance(node, (ast.Import, ast.FunctionDef)) for node in tree.body):
        return None
    args = entry[0].args
    if args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg or args.defaults:
        return None
    names = [arg.arg for arg in args.args]
    if not names:
        return None
    entry[0].name = "custom_kernel"
    entry[0].args = ast.arguments(posonlyargs=[], args=[ast.arg(arg="data")],
                                  vararg=None, kwonlyargs=[], kw_defaults=[],
                                  kwarg=None, defaults=[])
    unpack = ast.Assign(targets=[ast.Tuple(elts=[ast.Name(id=name, ctx=ast.Store())
                                             for name in names], ctx=ast.Store())],
                        value=ast.Name(id="data", ctx=ast.Load()))
    entry[0].body.insert(0, unpack)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"


def reference_source(source: str) -> str:
    return source + '''

def generate_input(seed: int, scale: float):
    torch.manual_seed(seed)
    values = get_inputs()
    return tuple(value.to("cuda") * scale if isinstance(value, torch.Tensor)
                 and value.is_floating_point() else value.to("cuda")
                 if isinstance(value, torch.Tensor) else value for value in values)

def ref_kernel(data):
    return fused_operator(*data)
'''


def prepare(input_path: Path, output: Path, selection: str = "balanced") -> dict:
    if output.exists():
        raise FileExistsError(output)
    rows = pd.read_parquet(input_path)
    candidates: list[dict] = []
    skipped = Counter()
    validate_source = strict_source_validator()
    for index, row in rows.iterrows():
        source = row["reward_model"]["ground_truth"]
        try:
            size = input_elements(source)
            signature = op_signature(source)
            teacher = teacher_source(row["response"])
        except (SyntaxError, StopIteration, TypeError, ValueError):
            skipped["malformed"] += 1
            continue
        if size is None:
            skipped["size"] += 1
        elif not teacher:
            skipped["teacher_format"] += 1
        elif not signature:
            skipped["operator"] += 1
        else:
            try:
                validate_source(teacher)
            except (SyntaxError, ValueError):
                skipped["source_rules"] += 1
                continue
            candidates.append({"index": int(index), "difficulty": int(row["difficulty"]),
                               "source": source, "teacher": teacher,
                               "signature": signature, "max_elements": size[0],
                               "total_elements": size[1]})
    if selection not in {"balanced", "all-compatible"}:
        raise ValueError(selection)
    # Fix selection before verification. The balanced selection caps repeated
    # signatures; the larger selection retains every source-rule candidate.
    candidates.sort(key=lambda row: sha(f"halo-drtriton-v1:{row['index']}"))
    chosen: list[dict] = []
    levels = Counter()
    signatures = Counter()
    for row in candidates:
        level = row["difficulty"]
        if selection == "balanced" and (level not in QUOTAS or
                                        levels[level] >= QUOTAS[level] or
                                        signatures[(level, row["signature"])] >= 2):
            continue
        chosen.append(row)
        levels[level] += 1
        signatures[(level, row["signature"])] += 1
    if selection == "balanced" and any(levels[level] < quota for level, quota in QUOTAS.items()):
        raise RuntimeError(f"Insufficient bounded diversity: {dict(levels)}")
    output.mkdir(parents=True)
    manifest_rows = []
    for row in chosen:
        case = f"drt-sft-{row['index']:04d}"
        directory = output / case
        directory.mkdir()
        prompt = ("Implement this PyTorch workload in Triton. Return one Python file with "
                  "@triton.jit kernels and custom_kernel(data). The data tuple contains "
                  "the tensors returned by get_inputs(). The wrapper may inspect tensor "
                  "metadata, allocate output tensors and launch Triton; compute tensor "
                  "values only in Triton. Return the same output list as fused_operator. "
                  "Support changed input values.\n\n" + row["source"])
        reference = reference_source(row["source"])
        task = {"device": "cuda", "tests": [{"seed": seed, "scale": scale}
                  for seed in SEEDS for scale in (1.0, 0.25)],
                "benchmarks": [{"seed": SEEDS[0], "scale": 1.0}]}
        files = {"prompt.txt": prompt, "reference.py": reference,
                 "teacher.py": row["teacher"],
                 "task.py": "from typing import Any\ninput_t = Any\noutput_t = Any\n",
                 "task.yml": json.dumps(task, sort_keys=True)}
        for name, contents in files.items():
            (directory / name).write_text(contents, encoding="utf-8", newline="\r\n")
        manifest_rows.append({"case": case, "upstream_index": row["index"],
                              "difficulty": row["difficulty"], "operators": row["signature"],
                              "max_input_elements": row["max_elements"],
                              "total_input_elements": row["total_elements"],
                              "prompt_sha256": sha(prompt),
                              "teacher_sha256": sha(row["teacher"]),
                              "reference_sha256": sha(reference)})
    manifest = {"source": UPSTREAM, "upstream_repo": UPSTREAM_REPO,
                "upstream_commit": UPSTREAM_COMMIT,
                "upstream_parquet_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
                "selection": ("bounded input tensors, hash ordering, at most two per operator signature and difficulty"
                              if selection == "balanced" else
                              "all bounded source-rule-compatible rows, hash ordering"),
                "max_input_elements": MAX_INPUT_ELEMENTS,
                "max_total_input_elements": MAX_TOTAL_INPUT_ELEMENTS,
                "skipped": dict(skipped), "cases": manifest_rows}
    (output / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n",
                                          encoding="utf-8", newline="\r\n")
    return {"candidates": len(candidates), "selected": len(chosen),
            "by_difficulty": dict(levels), "unique_signatures": len(signatures),
            "skipped": dict(skipped)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--selection", choices=("balanced", "all-compatible"),
                        default="balanced")
    args = parser.parse_args()
    sys.stdout.write(json.dumps(prepare(args.input, args.output, args.selection), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
