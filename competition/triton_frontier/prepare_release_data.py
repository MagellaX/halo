"""Reconstruct every training row for the audited kernel-RL checkpoint.

This only writes a reviewable local package. It does not upload data or run a GPU.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
import tempfile
from pathlib import Path

from competition.triton_curriculum.panel import (
    ACTIVATIONS,
    FUSIONS,
    REDUCTIONS,
)
from competition.triton_curriculum.panel import (
    PROMPT as CURRICULUM_PROMPT,
)
from competition.triton_curriculum.panel import (
    SHAPES as CURRICULUM_SHAPES,
)
from competition.triton_curriculum.panel import (
    build_panel as build_curriculum_panel,
)
from competition.triton_frontier.contrast_panel import build_contrast_panel
from competition.triton_frontier.novel_panel import build_novel_panel
from competition.triton_frontier.panel import (
    SHAPES as FRONTIER_SHAPES,
)
from competition.triton_frontier.panel import (
    build_panel as build_frontier_panel,
)
from competition.triton_frontier.release.fetch_inputs import (
    CONTRAST_FILE,
    DATA_FILES,
    RELEASE,
    read_manifest,
    verify_input,
)

ROOT = Path(__file__).resolve().parents[2]
CURRICULUM_SHA = "2a301a555c68943d4d98b49b5fbd2beb4298e24e870901a120334433c6d617d1"
FRONTIER_SHA = "7938f79473050fae0398d2bcbd2553c0ec156d823274ca2557df5e90d568c80b"
FRESH_SHA = "013dfc1bf33dd736aac2c9cacce9bf5a8f2a2650464f6a0ce78a11719960b1fb"
NOVEL_SHA = "d01a64a6b5ffd87a87b0fc410f4d9c6a2a59bf9fcd5c8402a5c1a9f23898697d"
RESULTS = RELEASE.parent
SELECTION = "frontier-rl-modal-compiled2-audit-s731-60/run_manifest.json"


def sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def system_prompt() -> str:
    """Read the literal used in the actual run without importing GPU dependencies."""
    tree = ast.parse((ROOT / "competition/triton_model_eval.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "SYSTEM_PROMPT" for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            if isinstance(value, str):
                return value
    raise RuntimeError("Training system prompt was not a literal")


def write_jsonl(path: Path, rows: list[dict]) -> str:
    data = "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(data, encoding="utf-8", newline="\n")
    return sha(data)


def _contrast_rows(directory: Path, manifest: dict) -> list[dict]:
    cases = build_contrast_panel(directory, manifest["panel_seed"])
    if (directory / "panel.sha256").read_text().strip() != manifest["panel_sha256"]:
        raise RuntimeError("Contrast panel changed")
    return [
        {**case, "files": {
            name: (directory / case["case"] / name).read_text(encoding="utf-8")
            for name in ("prompt.txt", "reference.py", "task.py", "task.yml")
        }}
        for case in cases
    ]


def prepare(output: Path, results: Path = RESULTS) -> dict:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    prompt_system = system_prompt()
    with tempfile.TemporaryDirectory() as temporary:
        temp = Path(temporary)
        curriculum_dir = temp / "curriculum"
        curriculum = build_curriculum_panel(curriculum_dir)
        if (curriculum_dir / "panel.sha256").read_text().strip() != CURRICULUM_SHA:
            raise RuntimeError("Curriculum panel changed")
        curriculum_rows = []
        for case in curriculum:
            if case["split"] != "train":
                continue
            transform = (ACTIVATIONS if case["kind"] == "pointwise" else REDUCTIONS)[case["transform"]][0]
            fusion = FUSIONS[case["fusion"]][0]
            teacher = (curriculum_dir / case["case"] / "teacher.py").read_text(encoding="utf-8")
            if sha(teacher) != case["teacher_sha256"]:
                raise RuntimeError("Curriculum teacher changed")
            for rows, cols in CURRICULUM_SHAPES:
                prompt = CURRICULUM_PROMPT.format(
                    rows=rows, cols=cols, scale=case["scale"], transform=transform, fusion=fusion
                )
                curriculum_rows.append({"messages": [
                    {"role": "system", "content": prompt_system},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": teacher},
                ]})

        frontier_dir = temp / "frontier"
        frontier = build_frontier_panel(frontier_dir)
        if (frontier_dir / "panel.sha256").read_text().strip() != FRONTIER_SHA:
            raise RuntimeError("Frontier panel changed")
        frontier_rows = []
        for case in frontier:
            if case["split"] != "train":
                continue
            directory = frontier_dir / case["case"]
            teacher = (directory / "teacher.py").read_text(encoding="utf-8")
            if sha(teacher) != case["teacher_sha256"]:
                raise RuntimeError("Frontier teacher changed")
            template = (directory / "prompt.txt").read_text(encoding="utf-8")
            for rows, cols in FRONTIER_SHAPES:
                prompt = template.replace("(47, 79)", f"({rows}, {cols})")
                frontier_rows.append({"messages": [
                    {"role": "system", "content": prompt_system},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": teacher},
                ]})

        selection = json.loads((results / SELECTION).read_text(encoding="utf-8"))["selection"]
        if (selection["panel_sha256"], selection["reward_objective"], selection["selected"]) != (
            FRONTIER_SHA, "compiled2", 31
        ):
            raise RuntimeError("Archived RL selection changed")
        by_name = {case["case"]: case for case in frontier if case["split"] == "train"}
        rl_rows = []
        for chosen in selection["cases"]:
            case = by_name[chosen["case"]]
            prompt = (frontier_dir / case["case"] / "prompt.txt").read_text(encoding="utf-8")
            if sha(prompt) != case["prompt_sha256"]:
                raise RuntimeError("RL prompt changed")
            rl_rows.append({**chosen, "prompt": prompt})

        eval_splits = []
        for label, build, expected_sha in (
            ("fresh_eval", lambda path: build_frontier_panel(path, fresh=True), FRESH_SHA),
            ("novel_eval", build_novel_panel, NOVEL_SHA),
        ):
            directory = temp / label
            cases = build(directory)
            if (directory / "panel.sha256").read_text().strip() != expected_sha:
                raise RuntimeError(f"{label} panel changed")
            rows = []
            for case in cases:
                case_dir = directory / case["case"]
                rows.append({
                    "case": case["case"], "family": case["family"],
                    "prompt": (case_dir / "prompt.txt").read_text(encoding="utf-8"),
                    "reference_py": (case_dir / "reference.py").read_text(encoding="utf-8"),
                    "task_py": (case_dir / "task.py").read_text(encoding="utf-8"),
                    "task_yml": (case_dir / "task.yml").read_text(encoding="utf-8"),
                })
            eval_splits.append((label + ".jsonl", rows))

        contrast_metadata = read_manifest(RELEASE, contrast=True)
        contrast = json.loads(contrast_metadata)
        contrast_rows = _contrast_rows(temp / "contrast", contrast)

    train_prompts = {row["messages"][1]["content"] for row in curriculum_rows + frontier_rows}
    train_prompts.update(row["prompt"] for row in rl_rows)
    eval_prompts = [row["prompt"] for _, rows in eval_splits for row in rows]
    eval_prompts.extend(row["files"]["prompt.txt"] for row in contrast_rows)
    if train_prompts.intersection(eval_prompts) or len(set(eval_prompts)) != len(eval_prompts):
        raise RuntimeError("Exact train/eval prompt overlap")

    if (len(curriculum_rows), len(frontier_rows), len(rl_rows)) != (186, 120, 31):
        raise RuntimeError("Training row counts changed")
    files = {}
    for name, rows in (
        ("curriculum_sft.jsonl", curriculum_rows),
        ("frontier_sft.jsonl", frontier_rows),
        ("selected_rl_prompts.jsonl", rl_rows),
        *eval_splits,
    ):
        files[name] = {"rows": len(rows), "sha256": write_jsonl(output / name, rows)}
    manifest = {
        "base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "base_revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
        "curriculum_panel_sha256": CURRICULUM_SHA,
        "frontier_panel_sha256": FRONTIER_SHA,
        "fresh_panel_sha256": FRESH_SHA,
        "novel_panel_sha256": NOVEL_SHA,
        "files": files,
        "notes": "SFT rows match the training messages; RL rows reconstruct the frozen selection. Evaluation rows are exact-prompt disjoint, but the fresh split shares four operator templates with training.",
    }
    metadata = read_manifest(RELEASE)
    if manifest != json.loads(metadata):
        raise RuntimeError("Regenerated rows or panel hashes differ from the public release")
    write_jsonl(output / CONTRAST_FILE, contrast_rows)
    verify_input(CONTRAST_FILE, (output / CONTRAST_FILE).read_bytes(), contrast["files"][CONTRAST_FILE])
    (output / "manifest.json").write_bytes(metadata)
    (output / "contrast-manifest.json").write_bytes(contrast_metadata)
    for name in ("README.md", "LICENSE"):
        path = RELEASE / name
        if path.is_symlink():
            raise RuntimeError(f"Unexpected release symlink at {path}")
        (output / name).write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    return manifest


def load_release_rows(results: Path = RESULTS) -> dict[str, list[dict]]:
    """Rebuild the public inputs offline and verify their order and contents against both manifests."""
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary) / "release"
        prepare(output, results)
        return {
            Path(name).stem: [json.loads(line) for line in (output / name).read_bytes().splitlines()]
            for name in DATA_FILES
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(prepare(args.output), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
