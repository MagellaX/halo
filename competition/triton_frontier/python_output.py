"""Paired code-reading check using all 800 CRUXEval-O examples, with a local scoring protocol.

Do not run a benchmark function or model-written code. Compare bounded literal ASTs.
This is a regression diagnostic, not an official leaderboard submission.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import time
import urllib.request
from pathlib import Path

from .analyze_regression import read_lf
from .regression_suite import canonical, digest, unique_object

VERSION = "halo-python-v1"
URL = "https://huggingface.co/datasets/cruxeval-org/cruxeval/resolve/b96af0450242eb4da433032b90998f25588a5d0f/test.jsonl"
SHA = "8368b81047dc5014e4caf5a2f97604eff7644e0ecd7415e3ceeb184bbc2e0c96"
BATCH, LIMIT = 16, 128


def typed(value):
    if isinstance(value, dict):
        return "dict", frozenset((typed(k), typed(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return type(value).__name__, tuple(map(typed, value))
    return type(value).__name__, value


def literal(text):
    if not 0 < len(text) <= 4096:
        raise ValueError("Literal length out of range")
    tree = ast.parse(text.strip(), mode="eval")
    allowed = (ast.Expression, ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Load, ast.UnaryOp, ast.USub, ast.UAdd)
    if any(not isinstance(node, allowed) for node in ast.walk(tree)):
        raise ValueError("Expected one data literal")
    return typed(ast.literal_eval(tree))


def grade(task, response, truncated):
    expected = literal(task["output"])
    try:
        result = literal(response)
    except (SyntaxError, TypeError, ValueError, RecursionError, OverflowError):
        return {"passed": False, "parsed": False}
    return {"passed": result == expected and not truncated, "parsed": True}


def panel(data):
    if digest(data) != SHA:
        raise ValueError("Wrong CRUXEval revision")
    tasks = [json.loads(line, object_pairs_hook=unique_object) for line in data.splitlines()]
    if len(tasks) != 800 or any(t["id"] != f"sample_{i}" for i, t in enumerate(tasks)):
        raise ValueError("Expected 800 ordered functions")
    for task in tasks:
        literal(task["output"])
        task["prompt"] = (
            "What value does this Python 3 function call return? Reply only with the returned value as one "
            "Python literal. Quote strings, including strings inside containers. No explanation or Markdown.\n\n"
            + task["code"] + "\n\nf(" + task["input"] + ")"
        )
    return tasks


def manifest():
    return {"version": VERSION, "url": URL, "panel_sha256": SHA, "n": 800,
            "source_sha256": digest(read_lf(Path(__file__)))}


def summarize(rows):
    return {"n": len(rows), **{k: sum(r[k] for r in rows) for k in ("passed", "parsed", "truncated")}}


def evaluate(tasks, model_dir, tokenizer_dir, output):
    import torch  # noqa: PLC0415
    import transformers  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    if not torch.cuda.is_available():
        raise RuntimeError("Cloud CUDA worker required")
    started = time.monotonic()
    torch.manual_seed(731)
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), padding_side="left", local_files_only=True)
    eos, pad = tok.eos_token_id, tok.pad_token_id
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16,
                                               device_map={"": 0}, local_files_only=True)
    model.eval()
    rows = []
    with torch.inference_mode(), (output / "results.jsonl").open("x", encoding="utf-8") as f:
        for i in range(0, len(tasks), BATCH):
            batch = tasks[i:i + BATCH]
            prompts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}],
                                               tokenize=False, add_generation_prompt=True) for r in batch]
            inputs = tok(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
            width = inputs["input_ids"].shape[1]
            gen = model.generate(**inputs, max_new_tokens=LIMIT, do_sample=False, num_beams=1, use_cache=True,
                                 pad_token_id=pad, eos_token_id=eos, repetition_penalty=1.0)
            for task, prompt, seq in zip(batch, prompts, gen[:, width:].tolist(), strict=True):
                truncated = eos not in seq
                tokens = seq if truncated else seq[:seq.index(eos)]
                answer = tok.decode(tokens, skip_special_tokens=False)
                row = {"id": task["id"], "prompt_sha256": digest(prompt.encode()), "output": answer,
                       "generated_tokens": len(tokens), "truncated": truncated, **grade(task, answer, truncated)}
                rows.append(row)
                f.write(canonical(row) + "\n")
            f.flush()
    return {**summarize(rows), "version": VERSION, "panel_sha256": SHA, "device": torch.cuda.get_device_name(0),
            "model": model_dir.name, "tokenizer": tokenizer_dir.name, "torch": str(torch.__version__),
            "transformers": transformers.__version__, "batch_size": BATCH, "limits": {"python": LIMIT},
            "sampling": "greedy", "eos_token_id": eos, "pad_token_id": pad, "wall_s": time.monotonic() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    for key in ("output", "panel", "model", "tokenizer"):
        parser.add_argument("--" + key, type=Path, required=key == "output")
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error("Create a new directory outside the repository")
    if args.prepare_only:
        with urllib.request.urlopen(URL, timeout=90) as response:
            data = response.read()
    else:
        if not (args.model and args.panel and args.tokenizer):
            parser.error("Expected panel, model and tokenizer")
        data = args.panel.read_bytes()
        if json.loads(args.panel.with_name("manifest.json").read_bytes()) != manifest():
            raise ValueError("Evaluator changed")
    tasks = panel(data)
    args.output.mkdir(parents=True)
    (args.output / "manifest.json").write_text(canonical(manifest()) + "\n", encoding="utf-8")
    if args.prepare_only:
        (args.output / "panel.jsonl").write_bytes(data)
        return
    result = evaluate(tasks, args.model, args.tokenizer, args.output)
    (args.output / "summary.json").write_text(canonical(result) + "\n", encoding="utf-8")
    sys.stdout.write("REGRESSION_SUMMARY " + canonical(result) + "\n")


if __name__ == "__main__":
    main()
