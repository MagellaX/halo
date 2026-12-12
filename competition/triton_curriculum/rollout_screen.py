"""Measure real strict-verifier reward diversity before paired Triton RL."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from competition.kernel_eval.upstream.kernels import extract_kernel_source
from competition.triton_curriculum.panel import build_panel as build_curriculum_panel
from competition.triton_frontier.panel import build_panel as build_frontier_panel
from competition.triton_gate.verifier import run_triton_verifier
from competition.triton_model_eval import BASE, BASE_REVISION, SYSTEM_PROMPT
from competition.triton_seed.panel import build_panel as build_seed_panel
from competition.triton_sft.run import verify_teachers
from halo.environments.sandbox.factory import build_sandbox

PANEL_SHA256 = "2a301a555c68943d4d98b49b5fbd2beb4298e24e870901a120334433c6d617d1"
SEED_PANEL_SHA256 = "285fce4528e87cd6cf691f1ca726c8c51699c1d17b4da243a98a462a9deb3e93"
FRONTIER_PANEL_SHA256 = "7938f79473050fae0398d2bcbd2553c0ec156d823274ca2557df5e90d568c80b"


def reward(verdict: dict) -> float:
    """Pay for strict correctness, then for measured speed; invalid code gets zero."""
    if not verdict.get("all_pass") or verdict.get("triton_launches", 0) <= 0:
        return 0.0
    speedup = verdict.get("geom_speedup")
    if not isinstance(speedup, (int, float)) or not math.isfinite(speedup):
        return 0.0
    return 0.25 + 0.75 * min(1.0, max(0.0, math.log(max(speedup, 1e-6)) / math.log(4.0)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--base-path", default=BASE)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--panel", choices=("curriculum", "seed", "frontier"), default="curriculum")
    parser.add_argument("--usd-per-hour", type=float, default=5.0)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    args = parser.parse_args()
    if not 0 < args.temperature <= 2 or not 0 < args.top_p <= 1:
        parser.error("sampling requires 0 < temperature <= 2 and 0 < top-p <= 1")
    if not torch.cuda.is_available() or not (args.adapter / "adapter_config.json").is_file():
        raise RuntimeError("A saved adapter and cloud CUDA GPU are required")
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    panel_dir = args.output / "panel"
    builders = {"curriculum": build_curriculum_panel, "seed": build_seed_panel,
                "frontier": build_frontier_panel}
    panel = builders[args.panel](panel_dir)
    panel_sha = (panel_dir / "panel.sha256").read_text().strip()
    expected_sha = {"curriculum": PANEL_SHA256, "seed": SEED_PANEL_SHA256,
                    "frontier": FRONTIER_PANEL_SHA256}[args.panel]
    if panel_sha != expected_sha:
        raise RuntimeError("Frozen panel changed; refuse cross-panel screen")
    if args.panel == "seed":
        cases = panel
    elif args.panel == "frontier":
        cases = [case for case in panel if case["split"] == "train"]
    else:
        train = [case for case in panel if case["split"] == "train"]
        rng = random.Random(731)
        cases = rng.sample([case for case in train if case["kind"] == "pointwise"], 28)
        cases.extend(rng.sample([case for case in train if case["kind"] == "reduction"], 12))
        rng.shuffle(cases)
    model_kwargs = {"revision": BASE_REVISION} if args.base_path == BASE else {}
    tokenizer = AutoTokenizer.from_pretrained(args.base_path, **model_kwargs)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_path, **model_kwargs, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model = PeftModel.from_pretrained(base, str(args.adapter)).eval()
    sandbox = build_sandbox("local", memory_limit_mb=32768)
    if args.panel in {"seed", "frontier"}:
        verify_teachers(panel, panel_dir, sandbox)
    records_path = args.output / "records.jsonl"
    n_correct = n_fast = n_nonflat = n_meaningful = 0
    generation_s = verifier_s = 0.0
    with records_path.open("w", encoding="utf-8") as stream:
        for group_index, case in enumerate(cases):
            directory = panel_dir / case["case"]
            prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
            chat = tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True,
            )
            ids = tokenizer(chat, return_tensors="pt")["input_ids"].to(model.device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                sequences = model.generate(
                    input_ids=ids, do_sample=True, num_return_sequences=4,
                    temperature=args.temperature, top_p=args.top_p, max_new_tokens=1024,
                    pad_token_id=tokenizer.eos_token_id,
                )
            generation_s += time.perf_counter() - t0
            siblings = []
            for sample_index, sequence in enumerate(sequences):
                tokens = sequence[ids.shape[1]:].tolist()
                completion = tokenizer.decode(tokens, skip_special_tokens=True)
                source = extract_kernel_source(completion)
                verdict, elapsed = run_triton_verifier(
                    sandbox, submission=source,
                    task_py=(directory / "task.py").read_text(encoding="utf-8"),
                    task_yml=(directory / "task.yml").read_text(encoding="utf-8"),
                    reference_src=(directory / "reference.py").read_text(encoding="utf-8"),
                    timeout=120.0,
                )
                verifier_s += elapsed
                value = reward(verdict)
                n_correct += bool(verdict.get("all_pass"))
                n_fast += bool(verdict.get("all_pass")) and (verdict.get("geom_speedup") or 0) > 1.05
                siblings.append({"sample": sample_index, "completion": completion, "source": source,
                                 "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                                 "tokens": len(tokens), "hit_limit": len(tokens) >= 1024,
                                 "verdict": verdict, "verifier_s": elapsed, "reward": value})
            values = [sibling["reward"] for sibling in siblings]
            nonflat = max(values) - min(values) > 1e-6
            meaningful = max(values) - min(values) > 0.05
            n_nonflat += nonflat
            n_meaningful += meaningful
            row = {"case": case["case"], "kind": case.get("kind", case["family"]), "group": group_index,
                   "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                   "siblings": siblings, "nonflat": nonflat, "meaningful_reward_range": meaningful}
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            stream.flush()
            sys.stdout.write("CURRICULUM_GROUP " + json.dumps({
                "group": group_index, "case": case["case"], "correct": sum(s["verdict"].get("all_pass", False) for s in siblings),
                "nonflat": nonflat, "meaningful_reward_range": meaningful, "rewards": values,
            }, sort_keys=True) + "\n")
            sys.stdout.flush()
    summary = {"panel": args.panel, "panel_sha256": panel_sha,
               "base_path": args.base_path,
               "base_revision": BASE_REVISION if args.base_path == BASE else None,
               "adapter": str(args.adapter), "groups": len(cases), "samples": len(cases) * 4,
               "temperature": args.temperature, "top_p": args.top_p,
               "correct": n_correct, "correct_faster_105": n_fast,
               "nonflat_groups": n_nonflat, "meaningful_reward_groups": n_meaningful,
               "generation_s": generation_s,
               "full_verifier_s": verifier_s, "wall_s": time.perf_counter() - started,
               "quoted_usd_per_hour": args.usd_per_hour}
    summary["estimated_gpu_usd"] = summary["wall_s"] * args.usd_per_hour / 3600
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    sys.stdout.write("CURRICULUM_SCREEN_SUMMARY " + json.dumps(summary, sort_keys=True) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
