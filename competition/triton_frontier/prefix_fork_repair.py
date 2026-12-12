"""Paired, frozen-policy kernel repair after the same failed first turn."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

MODEL = "merged-frontier-frontier-sft-step20-1d0d93bf3712-step20-f317e83a21df"
ADAPTER = "frontier-rl-modal-compiled2-audit-s735-60-t6/adapter/checkpoint-60"
SOURCE_EVAL = "frontier-eval-{panel}-modal-compiled2-audit-s735-60-t6"
SOURCE_CURVE = "frontier-curve-{panel}-modal-compiled2-audit-s735-60-t6"
QUOTAS = {"fresh": {"residual_layernorm_gate": 4, "masked_softmax_fusion": 2,
                     "swiglu_residual": 2},
          "novel": {"prefix_sum_gate": 8, "logsumexp_gate": 8}}
MAX_WALL_S = 3300.0


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def select_prefixes(store: Path) -> list[dict]:
    """Freeze 24 first-turn numeric failures, balanced by operator family."""
    selected = []
    for panel, quotas in QUOTAS.items():
        eval_dir = store / SOURCE_EVAL.format(panel=panel)
        curve_dir = store / SOURCE_CURVE.format(panel=panel)
        strict = {(r["case"], r["seed"]): r for r in _read_jsonl(curve_dir / "turn1.jsonl")}
        pool = {family: [] for family in quotas}
        for row in _read_jsonl(eval_dir / "adapter.jsonl"):
            if row["family"] not in quotas:
                continue
            first = row["revisions"][0]
            proxy = first["proxy"]
            label = proxy["results"][0]
            baseline = strict[(row["case"], row["seed"])]
            if first["source_sha256"] != baseline["source_sha256"]:
                raise ValueError("Saved first-turn source differs from strict revision curve")
            if not proxy["session_ok"] or label["passed"] is not False or label["error"] is not None:
                continue
            if baseline["verdict"]["all_pass"]:
                continue
            pool[row["family"]].append({"panel": panel, "case": row["case"],
                                         "family": row["family"], "seed": row["seed"],
                                         "prompt_sha256": row["prompt_sha256"],
                                         "source": first["source"],
                                         "source_sha256": first["source_sha256"]})
        for family, count in quotas.items():
            choices = sorted(pool[family], key=lambda r: hashlib.sha256(
                f"repair-v1/{r['case']}/{r['seed']}".encode()).hexdigest())
            if len(choices) < count:
                raise ValueError(f"Only {len(choices)} failed prefixes for {family}; need {count}")
            selected.extend(choices[:count])
    # A budget stop should cover each operator family, not just the first one.
    buckets = {(panel, family): [row for row in selected
                                 if row["panel"] == panel and row["family"] == family]
               for panel, quotas in QUOTAS.items() for family in quotas}
    return [bucket[rank] for rank in range(max(map(len, buckets.values())))
            for bucket in buckets.values() if rank < len(bucket)]


def _strict(sandbox, case_dir: Path, source: str) -> dict:
    from competition.triton_gate.verifier import run_triton_verifier  # noqa: PLC0415

    verdict, seconds = run_triton_verifier(
        sandbox, submission=source,
        task_py=(case_dir / "task.py").read_text(encoding="utf-8"),
        task_yml=(case_dir / "task.yml").read_text(encoding="utf-8"),
        reference_src=(case_dir / "reference.py").read_text(encoding="utf-8"),
        timeout=240.0, benchmark_baseline="compiled")
    speed = verdict.get("geom_speedup")
    return {"verdict": verdict, "verifier_s": seconds,
            "correct_and_faster": bool(verdict.get("all_pass") and
                                       isinstance(speed, (int, float)) and speed > 1.05)}


def _proxy(sandbox, case_dir: Path, source: str, seed: int) -> dict:
    from competition.triton_gate.interpreter_proxy import run_interpreter_proxy  # noqa: PLC0415

    return run_interpreter_proxy(
        sandbox, submissions=[source],
        task_py=(case_dir / "task.py").read_text(encoding="utf-8"),
        task_yml=(case_dir / "task.yml").read_text(encoding="utf-8"),
        reference_src=(case_dir / "reference.py").read_text(encoding="utf-8"),
        timeout=120.0, detailed=True, probe_seed=seed)


def _continue(model, tokenizer, sandbox, case_dir: Path, item: dict,
              mode: str, first_probe: dict) -> dict:
    import torch  # noqa: PLC0415

    from competition.kernel_eval.upstream.kernels import extract_kernel_source  # noqa: PLC0415
    from competition.triton_frontier.proxy_feedback import format_proxy_feedback  # noqa: PLC0415
    from competition.triton_model_eval import SYSTEM_PROMPT  # noqa: PLC0415

    prompt = (case_dir / "prompt.txt").read_text(encoding="utf-8")
    if hashlib.sha256(prompt.encode()).hexdigest() != item["prompt_sha256"]:
        raise ValueError("Frozen prompt hash mismatch")
    feedback = format_proxy_feedback(first_probe, detailed=mode == "detailed")
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": item["source"]},
                {"role": "user", "content": feedback}]
    history = [{"turn": 1, "source_sha256": item["source_sha256"],
                "proxy": first_probe, "feedback": feedback}]
    previous = item["source_sha256"]
    changed = 0
    for turn in range(2, 9):
        chat = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tokenizer(chat, return_tensors="pt")["input_ids"].to(model.device)
        draw_seed = item["seed"] + 1000 * int(hashlib.sha256(item["case"].encode()).hexdigest()[:6], 16)
        draw_seed += 100000 * turn
        torch.manual_seed(draw_seed)
        torch.cuda.manual_seed_all(draw_seed)
        with torch.inference_mode():
            tokens = model.generate(input_ids=ids, do_sample=True, temperature=0.8,
                                    top_p=0.95, max_new_tokens=1024,
                                    pad_token_id=tokenizer.eos_token_id)
        completion = tokenizer.decode(tokens[0, ids.shape[1]:].tolist(), skip_special_tokens=True)
        source = extract_kernel_source(completion)
        source_sha = hashlib.sha256(source.encode()).hexdigest()
        changed += source_sha != previous
        row = {"turn": turn, "source_sha256": source_sha, "source": source}
        if turn in {4, 8}:
            row["strict"] = _strict(sandbox, case_dir, source)
        if turn < 8:
            probe_seed = item["seed"] + 100000 * turn
            probe = _proxy(sandbox, case_dir, source, probe_seed)
            feedback = format_proxy_feedback(probe, detailed=mode == "detailed")
            row["proxy"] = probe
            row["feedback"] = feedback
            messages.extend([{"role": "assistant", "content": completion},
                             {"role": "user", "content": feedback}])
        history.append(row)
        previous = source_sha
    return {"mode": mode, "changed_transitions": changed, "history": history}


def run(store: Path, output: Path, volume) -> dict:
    """Run both continuations on one cloud GPU, saving complete pairs."""
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    from halo.environments.sandbox.factory import build_sandbox  # noqa: PLC0415

    output.mkdir(parents=True, exist_ok=True)
    prefixes = select_prefixes(store)
    (output / "selection.json").write_text(json.dumps(prefixes, indent=2, sort_keys=True) + "\n")
    results_path = output / "pairs.jsonl"
    completed = _read_jsonl(results_path) if results_path.exists() else []
    done = {(r["panel"], r["case"], r["seed"]) for r in completed}
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(store / MODEL))
    base = AutoModelForCausalLM.from_pretrained(str(store / MODEL),
                                                dtype=torch.bfloat16, device_map="auto")
    model = PeftModel.from_pretrained(base, str(store / ADAPTER))
    model.eval()
    sandbox = build_sandbox("local", memory_limit_mb=32768)
    for index, item in enumerate(prefixes):
        key = (item["panel"], item["case"], item["seed"])
        if key in done:
            continue
        if time.perf_counter() - started > MAX_WALL_S:
            break
        case_dir = store / SOURCE_EVAL.format(panel=item["panel"]) / "panel" / item["case"]
        first = _strict(sandbox, case_dir, item["source"])
        probe_seed = item["seed"] + 100000
        first_probe = _proxy(sandbox, case_dir, item["source"], probe_seed)
        modes = ("current", "detailed") if index % 2 == 0 else ("detailed", "current")
        arms = {mode: _continue(model, tokenizer, sandbox, case_dir, item, mode, first_probe)
                for mode in modes}
        row = {k: item[k] for k in ("panel", "case", "family", "seed", "source_sha256")}
        row.update({"turn1_strict": first, "arms": arms})
        with results_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
        completed.append(row)
        volume.commit()
        sys.stdout.write("REPAIR_PAIR_DONE " + json.dumps({
            "panel": item["panel"], "case": item["case"], "seed": item["seed"],
            "current": arms["current"]["history"][-1]["strict"]["correct_and_faster"],
            "detailed": arms["detailed"]["history"][-1]["strict"]["correct_and_faster"],
        }) + "\n")
        sys.stdout.flush()
    summary = {"selected": len(prefixes), "completed": len(completed),
               "budget_stop": len(completed) < len(prefixes),
               "wall_s": time.perf_counter() - started,
               "gpu": "H200", "model": ADAPTER}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    volume.commit()
    return summary
