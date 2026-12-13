"""Assemble the static evidence viewer. Parse archived code as text only."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

from competition.triton_frontier.analyze_fresh_eval import SEEDS, load_rows, outcomes
from competition.triton_frontier.audit_break_even import compare, observations
from competition.triton_frontier.prepare_release_data import load_release_rows

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "results"
RUNS = (
    "public-qwen3-4b-instruct-2507-cdbee75",
    "fresh-modal-compiled2-base-s731-60",
    "public-frontier-rl-modal-compiled2-audit-s731-60-merged",
)


def reference(prompt: str) -> str:
    blocks = re.findall(r"\x60{3}python\n(.*?)\x60{3}", prompt, re.S)
    if len(blocks) != 1 or not blocks[0].startswith("def ref_kernel(data):"):
        raise ValueError("Missing or ambiguous reference")
    return blocks[0].strip()


def signature(code: str, *, mask_numbers: bool = False) -> str:
    """Exact Python structure, optionally ignoring all int/float constants."""
    tree = ast.parse(code)
    if mask_numbers:
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                node.value = 0
    return ast.dump(tree)


def overlap(training: list[str], evaluation: list[str]) -> dict:
    raw = set(training)
    refs = [reference(p) for p in training]
    exact = {signature(r) for r in refs}
    templates = {signature(r, mask_numbers=True) for r in refs}
    return {
        "cases": len(evaluation),
        "same_prompt": sum(p in raw for p in evaluation),
        "same_reference_ast": sum(signature(reference(p)) in exact for p in evaluation),
        "same_numeric_template": sum(
            signature(reference(p), mask_numbers=True) in templates for p in evaluation
        ),
    }


def training_prompts(rows: dict[str, list[dict]]) -> list[str]:
    prompts = [r["messages"][1]["content"] for name in ("curriculum_sft", "frontier_sft") for r in rows[name]]
    prompts.extend(r["prompt"] for r in rows["selected_rl_prompts"])
    return prompts


def evidence() -> dict:
    rows = load_release_rows(RESULTS)
    sft = rows["curriculum_sft"] + rows["frontier_sft"]
    training = training_prompts(rows)
    teachers = {signature(r["messages"][2]["content"], mask_numbers=True) for r in sft}
    panels = {k: rows[k + "_eval"] for k in ("fresh", "novel")}
    audit = {k: overlap(training, [r["prompt"] for r in items]) for k, items in panels.items()}
    cases = panels["fresh"]
    keys = [(c["case"], s) for c in cases for s in sorted(SEEDS)]
    arms = [load_rows(RESULTS / f"frontier-eval-{arm}" / "base.jsonl") for arm in RUNS]
    if len(keys) != 48 or any(set(arm) != set(keys) for arm in arms):
        raise ValueError("Expected complete, aligned coverage of 16 programs")
    draws = []
    for c in cases:
        for seed in sorted(SEEDS):
            models = []
            for arm in arms:
                r = arm[c["case"], seed]
                v = r["verdict"]
                if (r["family"] != c["family"] or r.get("turns", 1) != 1
                        or v["benchmark_baseline"] != "compiled" or v["n_tests"] != 3
                        or v["gate"] != "triton-v2-cudagraph"
                        or v["all_pass"] != (v["n_pass"] == 3)):
                    raise ValueError("Incompatible verdict or prompt")
                for field, text in (("source", r["source"]), ("prompt", c["prompt"])):
                    if hashlib.sha256(text.encode()).hexdigest() != r[field + "_sha256"]:
                        raise ValueError(f"{field} hash mismatch")
                try:
                    match = signature(r["source"], mask_numbers=True) in teachers
                except SyntaxError:
                    match = False
                models.append({
                    "source": r["source"], "hash": r["source_sha256"],
                    "passed": v["n_pass"], "speed": v["geom_speedup"],
                    "success": bool(outcomes(r)[1]), "template": match,
                    "error": v["error"] or next(iter(v["test_errors"]), ""),
                })
            draws.append({
                "case": c["case"], "family": c["family"], "seed": seed,
                "reference": reference(c["prompt"]), "prompt": c["prompt"],
                "models": models,
            })
    transitions = Counter((d["models"][1]["success"], d["models"][2]["success"]) for d in draws)
    if (transitions != {(True, True): 22, (False, True): 15, (False, False): 11}
            or any(d["models"][0]["success"] for d in draws)):
        raise ValueError("The recorded headline no longer describes these files")
    report = {
        "overlap": audit,
        "successes": [sum(d["models"][i]["success"] for d in draws) for i in range(3)],
        "by_family": {
            family: [sum(d["models"][i]["success"] for d in draws if d["family"] == family)
                     for i in range(3)] for family in sorted({d["family"] for d in draws})
        },
        "base_errors": dict(Counter(d["models"][0]["error"] for d in draws)),
        "final_successes_matching_sft_structure": sum(
            d["models"][2]["template"] and d["models"][2]["success"] for d in draws),
        "rows": len(draws),
    }
    sample = []
    for seed in sorted(SEEDS):
        trace = RESULTS / f"frontier-rl-modal-compiled2-audit-s{seed}-60" / "trace.jsonl"
        _, observed = observations(trace, seed)
        sample.extend(observed)
    replay = compare(sample)
    if (replay["groups"] != 38 or replay["proxy_disagreements_with_repeats"]
            or replay["label_sensitivity"]["fewest_flips_to_lose_edge"] != 9):
        raise ValueError("The replay no longer matches the recorded comparison")

    def read_report(name):
        return json.loads((RESULTS / name).read_bytes())

    followup = {
        "runs": read_report("contrast-638973155-comparison.json")["runs"],
        "screen": read_report("halo-regression-v1-comparison.json")["stages"],
        "math": read_report("halo-math-v1-comparison.json")["independent_remainder"]["by_stage"],
        "format": read_report("halo-format-v1-comparison.json")["by_stage"],
        "python": read_report("halo-python-v1-comparison.json")["stages"],
        "example": read_report("halo-example-v1-comparison.json")["by_stage"],
        "counter": read_report("countertest-638973155-comparison.json")["by_policy"],
    }
    return {"report": report, "draws": draws, "replay": replay, "followup": followup}


def space_directory(output: Path) -> Path:
    template = ROOT / "space"
    html = (template / "index.html").read_text(encoding="utf-8")
    marker = "<!--HALO_EVIDENCE-->"
    if html.count(marker) != 1:
        raise ValueError("Expected one evidence slot")
    payload = json.dumps(evidence(), allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    output.mkdir(parents=True, exist_ok=True)
    (output / "index.html").write_text(html.replace(marker, payload), encoding="utf-8", newline="\n")
    shutil.copyfile(template / "README.md", output / "README.md")
    return output


if __name__ == "__main__":
    sys.stdout.write(json.dumps(evidence()["report"], indent=2) + "\n")
