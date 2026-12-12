"""Score a pinned base model on the frozen Triton kernel panel."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from competition.kernel_eval.upstream.kernels import extract_kernel_source
from competition.triton_gate.verifier import run_triton_verifier
from competition.triton_seed.panel import build_panel
from halo.environments.sandbox.factory import build_sandbox

BASE = "Qwen/Qwen3-4B-Instruct-2507"
BASE_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
SYSTEM_PROMPT = (
    "You are a GPU kernel engineer. Return one Python file with a Triton JIT "
    "kernel and custom_kernel(data). The wrapper may read tensor metadata, "
    "allocate the output, and launch Triton. Compute no output with PyTorch. "
    "No tests, prose, or Markdown fences."
)
MAX_NEW_TOKENS = 2048


def emit(tag: str, payload: dict) -> None:
    sys.stdout.write(tag + " " + json.dumps(payload, sort_keys=True) + "\n")
    sys.stdout.flush()


def summarize(records: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in records:
        groups["all"].append(row)
        groups[row["split"]].append(row)
        groups[row["family"]].append(row)
    return {
        name: {
            "n": len(rows),
            "correct": sum(bool(row["verdict"].get("all_pass")) for row in rows),
            "launched_triton": sum(int(row["verdict"].get("triton_launches", 0) > 0) for row in rows),
            "hit_generation_limit": sum(row["hit_generation_limit"] for row in rows),
            "generated_tokens": sum(row["token_length"] for row in rows),
            "correct_and_faster_105": sum(
                bool(row["verdict"].get("all_pass")) and
                (row["verdict"].get("geom_speedup") or 0) > 1.05
                for row in rows
            ),
            "generation_s": sum(row["generation_s"] for row in rows),
            "verifier_s": sum(row["verifier_s"] for row in rows),
        }
        for name, rows in sorted(groups.items())
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/tmp/halo-triton-model-eval"))
    parser.add_argument("--limit", type=int, default=0, help="first N cases; 0 evaluates all")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Triton model evaluation requires a cloud CUDA GPU")

    panel = build_panel(args.output)
    if args.limit < 0 or args.limit > len(panel):
        parser.error(f"limit must be 0..{len(panel)}")
    cases = panel[:args.limit] if args.limit else panel
    panel_sha256 = (args.output / "panel.sha256").read_text(encoding="utf-8").strip()
    emit("TRITON_MODEL_PANEL", {
        "panel_sha256": panel_sha256, "n": len(panel), "evaluated": len(cases),
        "model": BASE, "revision": BASE_REVISION,
        "max_new_tokens": MAX_NEW_TOKENS, "do_sample": False,
    })
    sandbox = build_sandbox("local", memory_limit_mb=32768)

    # Preflight the complete panel before paying to load and decode with the model.
    for case in cases:
        directory = args.output / case["case"]
        shared = {
            "task_py": (directory / "task.py").read_text(encoding="utf-8"),
            "task_yml": (directory / "task.yml").read_text(encoding="utf-8"),
            "reference_src": (directory / "reference.py").read_text(encoding="utf-8"),
            "timeout": 120.0,
        }
        teacher = (directory / "teacher.py").read_text(encoding="utf-8")
        verdict, elapsed = run_triton_verifier(sandbox, submission=teacher, **shared)
        emit("TRITON_MODEL_PREFLIGHT", {
            "case": case["case"], "split": case["split"],
            "teacher_sha256": case["teacher_sha256"],
            "verdict": verdict, "verifier_s": elapsed,
        })
        if not verdict.get("all_pass"):
            raise RuntimeError(f"Triton teacher preflight failed: {case['case']}")

    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=BASE_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, revision=BASE_REVISION, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    records = []
    records_path = args.output / "records.jsonl"
    with records_path.open("w", encoding="utf-8") as stream:
        for case in cases:
            directory = args.output / case["case"]
            prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
            chat = tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT},
                 {"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True,
            )
            prompt_ids = tokenizer(chat, return_tensors="pt")["input_ids"].to(model.device)
            started = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(
                    input_ids=prompt_ids,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            generation_s = time.perf_counter() - started
            token_ids = output[0, prompt_ids.shape[1]:].tolist()
            completion = tokenizer.decode(token_ids, skip_special_tokens=True)
            source = extract_kernel_source(completion)
            verdict, verifier_s = run_triton_verifier(
                sandbox,
                submission=source,
                task_py=(directory / "task.py").read_text(encoding="utf-8"),
                task_yml=(directory / "task.yml").read_text(encoding="utf-8"),
                reference_src=(directory / "reference.py").read_text(encoding="utf-8"),
                timeout=120.0,
            )
            if verdict.get("n_tests") == 0:
                raise RuntimeError(
                    f"Triton verifier did not run tests: {case['case']}: {verdict.get('error')}"
                )
            row = {
                "case": case["case"], "family": case["family"], "split": case["split"],
                "panel_sha256": panel_sha256, "model": BASE, "model_revision": BASE_REVISION,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                "completion": completion, "source": source, "token_length": len(token_ids),
                "hit_generation_limit": len(token_ids) >= MAX_NEW_TOKENS,
                "generation_s": generation_s, "verifier_s": verifier_s, "verdict": verdict,
            }
            records.append(row)
            line = json.dumps(row, sort_keys=True)
            stream.write(line + "\n")
            stream.flush()
            emit("TRITON_MODEL_RECORD", row)
    summary = {"panel_sha256": panel_sha256, "model_revision": BASE_REVISION,
               "records": len(records), "by_slice": summarize(records)}
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    emit("TRITON_MODEL_SUMMARY", summary)


if __name__ == "__main__":
    main()
