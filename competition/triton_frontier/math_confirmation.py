"""Confirm strict and paired-delimiter GSM8K outcomes on the unseen test remainder.

The 96 math examples in halo-regression-v1 motivated a secondary parser.
Exclude those IDs before generation. The primary outcome uses the original
grader without modification. Every truncation fails both checks.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from decimal import Decimal
from pathlib import Path

from . import regression_suite as suite

VERSION = "halo-math-confirmation-v1"
TEST_ROWS = 1319
HOLDOUT = TEST_ROWS - suite.SIZES["math"]
BATCH = 16
LIMIT = suite.LIMITS["math"]
SUFFIX = "\nShow your reasoning briefly. End with a line containing #### and the answer as a number."
WRAPPED = re.compile(r"####\s*[-+]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?\s*####")


def indices() -> list[int]:
    return sorted(range(TEST_ROWS), key=lambda i: suite.rank("gsm8k", i))


def panel_bytes() -> bytes:
    math = suite.dataset("openai/gsm8k")
    if len(math) != TEST_ROWS or HOLDOUT != 1223:
        raise ValueError("Unexpected GSM8K split size or original sample size")
    rows = []
    for i in indices()[suite.SIZES["math"]:]:
        row = math[i]
        _, sep, value = row["answer"].rpartition("#### ")
        if not sep or not Decimal(value.replace(",", "")).is_finite():
            raise ValueError("Unparseable GSM8K reference")
        rows.append(suite.probe("math", "gsm8k", i, row["question"] + SUFFIX, value.strip()))
    return "".join(suite.canonical(r) + "\n" for r in rows).encode()


def manifest_for(data: bytes) -> dict:
    def sha(path):
        return suite.digest(Path(path).read_bytes().replace(b"\r\n", b"\n"))

    return {
        "version": VERSION, "n": HOLDOUT, "panel_sha256": suite.digest(data),
        "source_sha256": sha(__file__), "suite_sha256": sha(suite.__file__),
        "excluded_panel_sha256": suite.PANEL_SHA256,
        "excluded_math_ids": [f"math-{i:05d}" for i in indices()[:suite.SIZES["math"]]],
        "sources": {"openai/gsm8k": list(suite.SOURCES["openai/gsm8k"])},
    }


def checked_rows(data: bytes) -> list[dict]:
    rows = [json.loads(s, object_pairs_hook=suite.unique_object) for s in data.splitlines()]
    expected = [f"math-{i:05d}" for i in indices()[suite.SIZES["math"]:]]
    if [row["id"] for row in rows] != expected or len(rows) != 1223:
        raise ValueError("Wrong probe IDs or order for held-out GSM8K")
    for row in rows:
        if (row["domain"] != "math" or row["kind"] != "gsm8k" or not row["prompt"].endswith(SUFFIX)
                or not Decimal(row["target"].replace(",", "")).is_finite()):
            raise ValueError(f"Invalid probe {row['id']}")
    return rows


def grade(row: dict, output: str, truncated: bool) -> dict:
    """Allow exactly one extra closing #### on an otherwise valid final answer line."""
    strict = not truncated and suite.grade(row, output)
    last = output.strip().split("\n")[-1].strip()
    wrapped = WRAPPED.fullmatch(last) is not None
    secondary = strict or (not truncated and wrapped and suite.grade(row, last[:-4]))
    return {"passed": strict, "alternate_passed": secondary, "trailing_delimiter": wrapped}


def select_shard(rows: list[dict], shards: int, shard_index: int) -> list[dict]:
    if not 0 <= shard_index < shards <= (len(rows) + BATCH - 1) // BATCH:
        raise ValueError("Invalid zero-based shard index or shard count")
    # Shard whole batches. The neighboring inputs and padding stay fixed.
    return [row for i, row in enumerate(rows) if (i // BATCH) % shards == shard_index]


def summarize(records: list[dict]) -> dict:
    return {
        "n": len(records), "passed": sum(r["passed"] for r in records),
        "alternate_passed": sum(r["alternate_passed"] for r in records),
        "trailing_delimiter": sum(r["trailing_delimiter"] for r in records),
        "delimiter_recovered": sum(r["alternate_passed"] and not r["passed"] for r in records),
        "truncated": sum(r["truncated"] for r in records),
    }


def evaluate(rows, model_dir: Path, tokenizer_dir: Path, output: Path) -> dict:
    import torch  # noqa: PLC0415
    import transformers  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    if not torch.cuda.is_available():
        raise RuntimeError("Cloud CUDA worker required")
    started = time.perf_counter()
    torch.manual_seed(731)
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), padding_side="left", local_files_only=True)
    if not tokenizer.chat_template or tokenizer.pad_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError("Expected complete Qwen chat tokenizer")
    eos, pad = tokenizer.eos_token_id, tokenizer.pad_token_id
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16,
                                               device_map={"": 0}, local_files_only=True)
    model.eval()
    records = []
    with torch.inference_mode(), (output / "results.jsonl").open("x", encoding="utf-8") as stream:
        for start in range(0, len(rows), BATCH):
            batch = rows[start:start + BATCH]
            prompts = [tokenizer.apply_chat_template(
                [{"role": "user", "content": row["prompt"]}], tools=None, tokenize=False, add_generation_prompt=True,
            ) for row in batch]
            inputs = tokenizer(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
            width = inputs["input_ids"].shape[1]
            if width > 8192:
                raise RuntimeError(f"Excessive prompt length {width}")
            generated = model.generate(
                **inputs, max_new_tokens=LIMIT, do_sample=False, num_beams=1, use_cache=True,
                pad_token_id=pad, eos_token_id=eos, repetition_penalty=1.0,
            )
            for row, prompt, tokens in zip(batch, prompts, generated[:, width:].tolist(), strict=True):
                truncated = eos not in tokens
                if not truncated:
                    tokens = tokens[:tokens.index(eos)]
                answer = tokenizer.decode(tokens, skip_special_tokens=False)
                record = {
                    "id": row["id"], "domain": row["domain"], "kind": row["kind"],
                    "prompt_sha256": suite.digest(prompt.encode()), "generated_tokens": len(tokens),
                    "truncated": truncated, "output": answer, **grade(row, answer, truncated),
                }
                records.append(record)
                stream.write(suite.canonical(record) + "\n")
            stream.flush()
            sys.stdout.write(f"MATH_PROGRESS {len(records)}/{len(rows)}\n")
            sys.stdout.flush()
    return {
        **summarize(records), "model": model_dir.name, "tokenizer": tokenizer_dir.name,
        "device": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
        "transformers": transformers.__version__, "batch_size": BATCH, "sampling": "greedy",
        "limits": {"math": LIMIT}, "eos_token_id": eos, "pad_token_id": pad,
        "wall_s": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    output = args.output.resolve()
    workspace = Path(__file__).resolve().parent.parent.parent
    if output.exists() or ((workspace / "competition").is_dir() and output.is_relative_to(workspace)):
        parser.error("Output must be a new directory outside the repo")
    if args.prepare_only:
        if args.model or args.tokenizer or args.panel or (args.shards, args.shard_index) != (1, 0):
            parser.error("--prepare-only takes only --output")
        data = panel_bytes()
    else:
        if not args.panel or not args.model or not args.tokenizer:
            parser.error("Scoring needs --panel, --model and --tokenizer")
        data = args.panel.read_bytes().replace(b"\r\n", b"\n")
    manifest = manifest_for(data)
    if not args.prepare_only:
        saved = json.loads(args.panel.with_name("manifest.json").read_bytes(), object_pairs_hook=suite.unique_object)
        if saved != manifest:
            raise ValueError("CPU and GPU panel or source fingerprints differ")
    rows = select_shard(checked_rows(data), args.shards, args.shard_index)
    output.mkdir(parents=True)
    (output / "manifest.json").write_text(suite.canonical(manifest) + "\n", encoding="utf-8")
    if args.prepare_only:
        (output / "panel.jsonl").write_bytes(data)
        sys.stdout.write("MATH_PANEL " + manifest["panel_sha256"] + "\n")
        return
    report = evaluate(rows, args.model, args.tokenizer, output)
    report.update({"panel_sha256": manifest["panel_sha256"], "version": VERSION,
                   "shards": args.shards, "shard_index": args.shard_index})
    (output / "summary.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write("MATH_SUMMARY " + suite.canonical(report) + "\n")


if __name__ == "__main__":
    main()
