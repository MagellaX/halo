"""Compare a warm model and one adapter on frozen, strict GPU kernel tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from competition.kernel_eval.upstream.kernels import extract_kernel_source
from competition.triton_frontier.contrast_panel import build_contrast_panel, score_pairs
from competition.triton_frontier.novel_panel import build_novel_panel
from competition.triton_frontier.panel import build_panel
from competition.triton_frontier.proxy_feedback import format_proxy_feedback
from competition.triton_frontier.stress_panel import build_stress_panel
from competition.triton_gate.interpreter_proxy import run_interpreter_proxy
from competition.triton_gate.verifier import run_triton_verifier
from competition.triton_model_eval import MAX_NEW_TOKENS, SYSTEM_PROMPT
from competition.triton_sft.run import verify_teachers
from halo.environments.sandbox.factory import build_sandbox

ORIGINAL_SHA = "7938f79473050fae0398d2bcbd2553c0ec156d823274ca2557df5e90d568c80b"
FRESH_SHA = "013dfc1bf33dd736aac2c9cacce9bf5a8f2a2650464f6a0ce78a11719960b1fb"
NOVEL_SHA = "d01a64a6b5ffd87a87b0fc410f4d9c6a2a59bf9fcd5c8402a5c1a9f23898697d"
STRESS_SHA = "f00430590e8afc6fae7b7c5bbaebd3d2700bbf0523640a9fac03df175e69660b"
SEEDS = (731, 732, 733)


def emit(tag: str, payload: dict) -> None:
    sys.stdout.write(tag + " " + json.dumps(payload, sort_keys=True) + "\n")
    sys.stdout.flush()


def evaluate(label: str, model, tokenizer, cases: list[dict], panel_dir: Path,
             sandbox, output: Path, temperature: float, top_p: float,
             benchmark_baseline: str, turns: int = 1, resume: bool = False) -> dict:
    model.eval()
    counts = {str(seed): {"correct": 0, "fast_105": 0, "speedups": []} for seed in SEEDS}
    existing = []
    if resume and not output.is_file():
        raise FileNotFoundError(f"Cannot resume missing evaluation rows: {output}")
    if resume and output.is_file():
        existing = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()
                    if line.strip()]
        if len(existing) > len(cases) * len(SEEDS):
            raise ValueError("Resumed evaluation contains too many rows")
        for index, row in enumerate(existing):
            case = cases[index // len(SEEDS)]
            seed = SEEDS[index % len(SEEDS)]
            if (row["label"], row["case"], row["seed"], row["prompt_sha256"],
                row["turns"], row["verdict"].get("benchmark_baseline")) != (
                    label, case["case"], seed, case["prompt_sha256"], turns,
                    benchmark_baseline,
            ):
                raise ValueError(f"Resumed evaluation row {index} does not match the frozen panel")
            correct = bool(row["verdict"].get("all_pass"))
            speedup = row["verdict"].get("geom_speedup") if correct else None
            item = counts[str(seed)]
            item["correct"] += correct
            item["fast_105"] += correct and isinstance(speedup, (int, float)) and speedup > 1.05
            if isinstance(speedup, (int, float)):
                item["speedups"].append(speedup)
    with output.open("a" if resume else "w", encoding="utf-8") as stream:
        for case_index, case in enumerate(cases):
            directory = panel_dir / case["case"]
            prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
            for seed_index, seed in enumerate(SEEDS):
                if case_index * len(SEEDS) + seed_index < len(existing):
                    continue
                messages = [{"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": prompt}]
                revision_rows = []
                for turn in range(turns):
                    chat = tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True,
                    )
                    ids = tokenizer(chat, return_tensors="pt")["input_ids"].to(model.device)
                    draw_seed = seed + 1000 * case.get("draw_index", case_index) + 100000 * turn
                    torch.manual_seed(draw_seed)
                    torch.cuda.manual_seed_all(draw_seed)
                    with torch.inference_mode():
                        generated = model.generate(
                            input_ids=ids, do_sample=True, temperature=temperature, top_p=top_p,
                            max_new_tokens=1024 if turns > 1 else MAX_NEW_TOKENS,
                            pad_token_id=tokenizer.eos_token_id,
                        )
                    completion = tokenizer.decode(generated[0, ids.shape[1]:].tolist(),
                                                  skip_special_tokens=True)
                    source = extract_kernel_source(completion)
                    if turn + 1 < turns:
                        probe = run_interpreter_proxy(
                            sandbox, submissions=[source],
                            task_py=(directory / "task.py").read_text(encoding="utf-8"),
                            task_yml=(directory / "task.yml").read_text(encoding="utf-8"),
                            reference_src=(directory / "reference.py").read_text(encoding="utf-8"),
                            timeout=120.0,
                        )
                        feedback = format_proxy_feedback(probe)
                        revision_rows.append({"turn": turn + 1,
                                              "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                                              "source": source, "proxy": probe, "feedback": feedback})
                        messages.extend([{"role": "assistant", "content": completion},
                                         {"role": "user", "content": feedback}])
                verdict, verifier_s = run_triton_verifier(
                    sandbox, submission=source,
                    task_py=(directory / "task.py").read_text(encoding="utf-8"),
                    task_yml=(directory / "task.yml").read_text(encoding="utf-8"),
                    reference_src=(directory / "reference.py").read_text(encoding="utf-8"),
                    timeout=240.0 if benchmark_baseline == "compiled" else 120.0,
                    benchmark_baseline=benchmark_baseline,
                )
                if verdict.get("n_tests") == 0:
                    raise RuntimeError(f"Verifier ran no tests: {label}/{case['case']}/{seed}")
                correct = bool(verdict.get("all_pass"))
                speedup = verdict.get("geom_speedup") if correct else None
                fast = correct and isinstance(speedup, (int, float)) and speedup > 1.05
                item = counts[str(seed)]
                item["correct"] += correct
                item["fast_105"] += fast
                if isinstance(speedup, (int, float)):
                    item["speedups"].append(speedup)
                row = {"label": label, "case": case["case"], "family": case["family"],
                       "seed": seed, "prompt_sha256": case["prompt_sha256"],
                       "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                       "source": source, "verdict": verdict, "verifier_s": verifier_s,
                       "turns": turns, "revisions": revision_rows}
                if "draw_index" in case:
                    row["draw_seed"] = draw_seed
                stream.write(json.dumps(row, sort_keys=True) + "\n")
                stream.flush()
                emit("FRONTIER_EVAL_CASE", {"label": label, "case": case["case"],
                                            "seed": seed, "correct": correct, "fast_105": fast})
    return {"cases": len(cases), "seeds": list(SEEDS), "resumed_rows": len(existing),
            "per_seed": {seed: {"correct": item["correct"], "fast_105": item["fast_105"],
                                "median_correct_speedup": statistics.median(item["speedups"])
                                if item["speedups"] else None}
                         for seed, item in counts.items()}}


def verify_contrasts(panel: list[dict], panel_dir: Path, sandbox) -> None:
    """Require the other member's correct teacher to fail numerically on every shape."""
    with (panel_dir / "cross_checks.jsonl").open("x", encoding="utf-8") as log:
        for i, case in enumerate(panel):
            sibling = panel[i ^ 1]
            if sibling["pair"] != case["pair"] or sibling["tests"] != case["tests"]:
                raise RuntimeError("Mismatched contrast input distribution")
            directory = panel_dir / case["case"]
            verdict, elapsed = run_triton_verifier(
                sandbox,
                submission=(panel_dir / sibling["case"] / "teacher.py").read_text(encoding="utf-8"),
                task_py=(directory / "task.py").read_text(encoding="utf-8"),
                task_yml=(directory / "task.yml").read_text(encoding="utf-8"),
                reference_src=(directory / "reference.py").read_text(encoding="utf-8"),
                timeout=120.0,
            )
            log.write(json.dumps({"case": case["case"], "other_teacher": sibling["case"],
                                  "verdict": verdict, "verifier_s": elapsed}, sort_keys=True) + "\n")
            if (verdict.get("error") or verdict.get("test_errors") or verdict["n_tests"] != 3
                    or verdict["n_pass"] != 0 or verdict["triton_launches"] < 3):
                raise RuntimeError(f"Contrast is unverified or too weak: {case['case']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--trained-model", type=str,
                        help="Merged local checkpoint or public Hugging Face model ID")
    parser.add_argument("--skip-base", action="store_true",
                        help="Use an already archived base run on this same frozen panel")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panel", choices=("original", "fresh", "novel", "stress", "contrast"), default="fresh")
    parser.add_argument("--panel-seed", type=int)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--benchmark-baseline", choices=("eager", "compiled"), default="eager")
    parser.add_argument("--turns", type=int, default=1)
    parser.add_argument("--resume", action="store_true",
                        help="Continue a partially written base-only evaluation on the same frozen panel")
    args = parser.parse_args()
    if (args.panel == "contrast") != (args.panel_seed is not None):
        parser.error("Supply --panel-seed only and always for the contrast panel")
    if args.panel == "contrast" and (args.resume or args.turns != 1 or args.benchmark_baseline != "compiled"):
        parser.error("Contrasts require a fresh, single-turn run with the compiled baseline")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for strict Triton evaluation")
    if args.base.exists() and not (args.base / "config.json").is_file():
        raise RuntimeError("Local base model lacks config.json")
    if args.adapter is not None and args.trained_model is not None:
        parser.error("Use either --adapter or --trained-model")
    if args.adapter is not None and args.adapter.exists() and not (args.adapter / "adapter_config.json").is_file():
        raise RuntimeError("Complete adapter checkpoint required")
    if args.skip_base and args.adapter is None and args.trained_model is None:
        parser.error("--skip-base requires --adapter or --trained-model")
    if args.resume and (args.adapter is not None or args.trained_model is not None or args.skip_base):
        parser.error("--resume currently supports base-only evaluation")
    if not 0 < args.temperature <= 2 or not 0 < args.top_p <= 1:
        parser.error("sampling requires 0 < temperature <= 2 and 0 < top-p <= 1")
    if not 1 <= args.turns <= 8:
        parser.error("turns must be 1–8")
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=args.resume)
    panel_dir = args.output / "panel"
    panel = (json.loads((panel_dir / "panel.json").read_text(encoding="utf-8"))["cases"]
             if args.resume else
             build_contrast_panel(panel_dir, args.panel_seed) if args.panel == "contrast" else
             build_novel_panel(panel_dir) if args.panel == "novel" else
             build_stress_panel(panel_dir) if args.panel == "stress" else
             build_panel(panel_dir, fresh=args.panel == "fresh"))
    expected = {"original": ORIGINAL_SHA, "fresh": FRESH_SHA, "novel": NOVEL_SHA,
                "stress": STRESS_SHA}.get(args.panel)
    actual = (panel_dir / "panel.sha256").read_text().strip()
    if args.panel == "contrast":
        expected = hashlib.sha256((panel_dir / "panel.json").read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError(f"Panel hash mismatch: {actual}")
    cases = (panel if args.panel in {"fresh", "novel", "stress", "contrast"} else
             [case for case in panel if case["split"] == "holdout"])
    if not cases:
        raise RuntimeError("Evaluation panel selected no cases")
    sandbox = build_sandbox("local", memory_limit_mb=32768)
    if not args.resume:
        verify_teachers(panel, panel_dir, sandbox)
    if args.panel == "contrast":
        verify_contrasts(panel, panel_dir, sandbox)
    tokenizer = AutoTokenizer.from_pretrained(str(args.base))
    base = AutoModelForCausalLM.from_pretrained(
        str(args.base), torch_dtype=torch.bfloat16, device_map="auto"
    )
    results = {}
    if not args.skip_base:
        results["base"] = evaluate("base", base, tokenizer, cases, panel_dir, sandbox,
                                   args.output / "base.jsonl", args.temperature, args.top_p,
                                   args.benchmark_baseline, args.turns, args.resume)
    if args.adapter is not None:
        tuned = PeftModel.from_pretrained(base, str(args.adapter))
        results["adapter"] = evaluate("adapter", tuned, tokenizer, cases, panel_dir, sandbox,
                                      args.output / "adapter.jsonl", args.temperature, args.top_p,
                                      args.benchmark_baseline, args.turns)
    if args.trained_model is not None:
        tuned = AutoModelForCausalLM.from_pretrained(
            args.trained_model, torch_dtype=torch.bfloat16, device_map="auto"
        )
        results["trained"] = evaluate("trained", tuned, tokenizer, cases, panel_dir, sandbox,
                                      args.output / "trained.jsonl", args.temperature, args.top_p,
                                      args.benchmark_baseline, args.turns)
    summary = {"panel": args.panel, "panel_sha256": actual, "base": str(args.base),
               "turns": args.turns,
               "resume": args.resume,
               "adapter": str(args.adapter) if args.adapter is not None else None,
               "trained_model": args.trained_model,
               "base_skipped": args.skip_base,
               "temperature": args.temperature, "top_p": args.top_p,
               "benchmark_baseline": args.benchmark_baseline,
               "wall_s": time.perf_counter() - started, "results": results}
    if args.panel == "contrast":
        summary["panel_seed"] = args.panel_seed
        for label, result in results.items():
            result["contrast"] = score_pairs(cases, args.output / f"{label}.jsonl")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    emit("FRONTIER_EVAL_SUMMARY", summary)


if __name__ == "__main__":
    main()
