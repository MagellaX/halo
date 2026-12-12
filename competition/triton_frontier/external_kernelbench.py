"""Adapt pinned, stateless KernelBench-Verified tasks to the Halo kernel interface.

This is an external transfer evaluation, not an official KernelBench score.
The upstream benchmark remains in its own checkout and is never vendored here.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path

UPSTREAM_COMMIT = "3fdf6fec7372a4d0cb682635f00e7bdcbc55d50e"
SCALES = (1.0, 3.0, 0.01, -1.0)
SEEDS = (731, 732)


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def eligible(source: str) -> bool:
    """Choose tasks without learned state or constructor inputs, using syntax only."""
    tree = ast.parse(source)
    model = next((node for node in tree.body if isinstance(node, ast.ClassDef)
                  and node.name == "Model"), None)
    get_init = next((node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name == "get_init_inputs"), None)
    if model is None or get_init is None:
        return False
    init = next((node for node in model.body if isinstance(node, ast.FunctionDef)
                 and node.name == "__init__"), None)
    if init is None:
        return False
    returns = [node.value for node in ast.walk(get_init) if isinstance(node, ast.Return)]
    if len(returns) != 1 or not isinstance(returns[0], (ast.List, ast.Tuple)) or returns[0].elts:
        return False
    calls = [ast.unparse(node.func) for node in ast.walk(init) if isinstance(node, ast.Call)]
    return not any(call.startswith(("nn.", "torch.", "F.")) for call in calls)


def selected(root: Path) -> list[tuple[int, Path, str]]:
    if not (root / "KernelBench/level1").is_dir():
        raise FileNotFoundError(root / "KernelBench/level1")
    rows = []
    for path in (root / "KernelBench/level1").glob("*.py"):
        source = path.read_text(encoding="utf-8")
        if eligible(source):
            rows.append((int(path.name.split("_", 1)[0]), path, source))
    rows.sort(key=lambda row: row[0])
    if len(rows) != 41:
        raise RuntimeError(f"Pinned upstream selection changed: expected 41, found {len(rows)}")
    return rows


def prompt_source(problem_id: int, source: str) -> str:
    if problem_id != 100:
        return source
    # Upstream requires input-blind generation for hinge loss. Retain its model
    # but omit the shape constants and get_inputs() used by the verifier.
    tree = ast.parse(source)
    nodes = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
             or isinstance(node, ast.ClassDef) and node.name == "Model"]
    return "\n\n".join(ast.get_source_segment(source, node) or "" for node in nodes)


def reference_source(source: str) -> str:
    return source + '''

torch.set_float32_matmul_precision("high")
_halo_reference_model = Model()


def generate_input(seed: int, scale: float):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    values = get_inputs()
    return tuple(
        value.to("cuda") * scale if isinstance(value, torch.Tensor)
        and value.is_floating_point() else value.to("cuda")
        if isinstance(value, torch.Tensor) else value for value in values
    )


def ref_kernel(data):
    return _halo_reference_model(*data)
'''


def build_case(problem_id: int, path: Path, source: str, destination: Path) -> dict:
    destination.mkdir(parents=True, exist_ok=False)
    reference = reference_source(source)
    prompt = (
        "Implement this PyTorch workload with Triton JIT kernels. Define "
        "custom_kernel(data), where data is the tuple of forward inputs from "
        "get_inputs(). Return the same result as Model.forward. Support input "
        "shapes and values at runtime. The Python wrapper may inspect tensor "
        "metadata, allocate output, and launch Triton, but cannot compute "
        "output values with PyTorch. Return one Python file, without tests or prose.\n\n"
        + prompt_source(problem_id, source)
    )
    task = {"device": "cuda",
            "tests": [{"seed": seed, "scale": scale} for seed in SEEDS for scale in SCALES],
            "benchmarks": [{"seed": SEEDS[0], "scale": 1.0}]}
    files = {"reference.py": reference, "prompt.txt": prompt,
             "task.py": "from typing import Any\n\ninput_t = Any\noutput_t = Any\n",
             "task.yml": json.dumps(task, sort_keys=True)}
    for name, content in files.items():
        (destination / name).write_text(content, encoding="utf-8")
    return {"problem_id": problem_id, "name": path.name,
            "source_sha256": digest(source), "prompt_sha256": digest(prompt),
            "reference_sha256": digest(reference)}


def prepare(root: Path, destination: Path) -> dict:
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    cases = [build_case(pid, path, source, destination / f"{pid:03d}")
             for pid, path, source in selected(root)]
    manifest = {"upstream": "https://github.com/facebookresearch/kernel_bench_verified",
                "upstream_commit": UPSTREAM_COMMIT, "level": 1,
                "selection": "empty get_init_inputs and no nn/torch/F calls in Model.__init__",
                "input_scales": list(SCALES), "input_seeds": list(SEEDS),
                "cases": cases}
    (destination / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = prepare(args.upstream, args.output)
    sys.stdout.write(json.dumps({"cases": len(result["cases"]),
                                 "upstream_commit": result["upstream_commit"]},
                                sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
