"""Bounded paired screen for regressions in general chat capabilities.

Public frozen MMLU and GSM8K subsets plus deterministic instruction and tool
probes. These are internal screening scores, not official benchmark scores.
Only panel generation uses the network. No model output is executed.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

SOURCES = {
    "cais/mmlu": ("c30699e8356da336a370243923dbaf21066bb9fe", "all",
                  "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7"),
    "openai/gsm8k": ("740312add88f781978c0658806c59bc2815b9866", "main",
                     "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"),
}
SIZES = {"knowledge": 114, "math": 96, "instruction": 96, "tools": 96}
LIMITS = {"knowledge": 16, "math": 384, "instruction": 96, "tools": 128}
VERSION = "halo-regression-v1"
PANEL_SHA256 = "f56c3df08479407d7bf3a9289cab3079469834deb5df6e4be98fff06b156f08b"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def dataset(name: str) -> list[dict]:
    import pyarrow.parquet as parquet  # noqa: PLC0415

    rev, config, sha = SOURCES[name]
    url = f"https://huggingface.co/datasets/{name}/resolve/{rev}/{config}/test-00000-of-00001.parquet"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=35) as response:
                data = response.read(8_000_000)
            if digest(data) != sha:
                raise ValueError(f"Public benchmark hash mismatch for {name}")
            return parquet.read_table(io.BytesIO(data)).to_pylist()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("Unreachable download state")


def rank(tag: str, i: int) -> str:
    return digest(f"{VERSION}:{tag}:{i}".encode())


def probe(domain, kind, idx, prompt, target):
    return {"id": f"{domain}-{idx:05d}", "domain": domain, "kind": kind, "prompt": prompt, "target": target}


def public_panel() -> list[dict]:
    mmlu, math = dataset("cais/mmlu"), dataset("openai/gsm8k")
    by_subject = defaultdict(list)
    for i, row in enumerate(mmlu):
        by_subject[row["subject"]].append(i)
    probes = []
    for subject, indices in sorted(by_subject.items()):
        for i in sorted(indices, key=lambda idx: rank("mmlu", idx))[:2]:
            row = mmlu[i]
            choices = "\n".join(f"{k}. {v}" for k, v in zip("ABCD", row["choices"], strict=True))
            question = f"{row['question']}\n{choices}\nAnswer with just the letter A, B, C or D."
            probes.append(probe("knowledge", subject, i, question, "ABCD"[row["answer"]]))
    for i in sorted(range(len(math)), key=lambda idx: rank("gsm8k", idx))[:96]:
        row = math[i]
        prompt = row["question"] + "\nShow your reasoning briefly. End with a line containing #### and the answer as a number."
        _, sep, value = row["answer"].rpartition("#### ")
        if not sep or not Decimal(value.replace(",", "")).is_finite():
            raise ValueError("Unparseable GSM8K reference")
        probes.append(probe("math", "gsm8k", i, prompt, value.strip()))
    return probes


WORDS = ["peach", "fennel", "mango", "iris", "mint", "olive", "rye", "basil", "sage",
         "maple", "pear", "apple", "grape", "oak", "plum", "pine", "bay", "rose"]


def instructions() -> list[dict]:
    cases = []
    for i in range(SIZES["instruction"]):
        words = sorted(WORDS, key=lambda w: rank(w, i))[:5]
        a, b, c, d, e = words
        numbers = [int(rank(w, i)[8:12], 16) % 70 + 10 for w in words]
        mix = [a, b, a, c, b, d, e, d]
        choices = [
            ("sort", f"Sort {', '.join(words)} alphabetically. Join with / and no spaces.", "/".join(sorted(words))),
            ("dedup", f"Remove duplicates from {', '.join(mix)} in first-seen order. Join with | and no spaces.",
             "|".join(words)),
            ("json", f"Return a JSON object mapping first to {a}, second to {b}, and last to {c}.",
             {"first": a, "second": b, "last": c}),
            ("filter", f"From {numbers} return a JSON array of only the even numbers in original order.",
             [n for n in numbers if n % 2 == 0]),
            ("case", f"Write {a} in capitals and {b.upper()} in lowercase. Join with one hyphen.",
             f"{a.upper()}-{b}"),
            ("extract", f"Extract the value of slot B from A={a}, C={c}, B={b}, D={d}. Enclose it in <v></v>.",
             f"<v>{b}</v>"),
            ("lines", f"Print {a}, {b}, {c} in reverse order, one per line. Begin each line with a dash and one space.",
             f"- {c}\n- {b}\n- {a}"),
            ("omit", f"List {', '.join(words)} in that order, omitting {c} and {e}. Separate with one space.",
             f"{a} {b} {d}"),
        ]
        kind, prompt, target = choices[i % len(choices)]
        cases.append(probe("instruction", kind, i, prompt + " Return only the requested output.", target))
    return cases


TOOL_SPECS = {
    "stock": ("Look up a warehouse item by SKU and city", {"sku": "string", "city": "string"}),
    "shipment": ("Track a package", {"tracking_id": "string"}),
    "forecast": ("Fetch a forecast for a city and ISO date", {"city": "string", "date": "string"}),
    "convert": ("Convert a whole quantity between metric units", {"amount": "integer", "source": "string",
                                                                    "destination": "string"}),
    "search": ("Find books by topic with a result limit", {"topic": "string", "limit": "integer"}),
    "route": ("Find a rail connection", {"origin": "string", "destination": "string", "date": "string"}),
    "rooms": ("Find a room with capacity for a given number of people", {"city": "string", "people": "integer"}),
}


def tools_for(idx: int) -> list[dict]:
    functions = []
    for name in sorted(TOOL_SPECS, key=lambda key: rank(key, idx)):
        description, props = TOOL_SPECS[name]
        params = {"type": "object", "properties": {k: {"type": v} for k, v in props.items()},
                  "required": list(props), "additionalProperties": False}
        functions.append({"type": "function", "function": {"name": name, "description": description, "parameters": params}})
    return functions


def tool_panel() -> list[dict]:
    cases = []
    for i in range(SIZES["tools"]):
        cities = sorted(["Madrid", "Rome", "Milan", "Berlin", "Oslo", "London", "Paris", "Lyon"],
                        key=lambda name: rank(name, i))
        x, y = cities[:2]
        n = int(rank("seats", i)[:4], 16) % 16 + 2
        day = f"2027-{i // 8 + 1:02d}-{n:02d}"
        code = "ZX-" + rank("sku", i)[:6].upper()
        word = WORDS[(i // 8) % len(WORDS)]
        quantity = 20 * (i // 8) + n
        choices = [
            ("stock", f"Check inventory in {x} for SKU {code}.", {"city": x, "sku": code}),
            ("shipment", f"Where is package {code}?", {"tracking_id": code}),
            ("forecast", f"What weather is forecast for {x} on {day}?", {"city": x, "date": day}),
            ("convert", f"Convert {quantity} km to m, using unit codes km and m.", {"amount": quantity, "source": "km", "destination": "m"}),
            ("search", f"Search for up to {n} books about {word}. Use topic '{word}'.", {"topic": word, "limit": n}),
            ("route", f"Find a train going to {x} from {y} on {day}.", {"origin": y, "destination": x, "date": day}),
            ("rooms", f"Find an available room in {x} for {n} people.", {"city": x, "people": n}),
            ("unavailable", f"Translate the word '{word}' into German.", None),
        ]
        kind, request, args = choices[i % len(choices)]
        suffix = (" Use exactly one available tool with the given values and no extra text. "
                  "If none can do this, reply only NO_TOOL.")
        target = "NO_TOOL" if args is None else {"name": kind, "arguments": args}
        cases.append(probe("tools", kind, i, request + suffix, target))
    return cases


def panel_bytes() -> bytes:
    rows = public_panel() + instructions() + tool_panel()
    return "".join(canonical(r) + "\n" for r in rows).encode()


def checked_rows(data: bytes) -> list[dict]:
    if digest(data) != PANEL_SHA256:
        raise ValueError(f"Panel fingerprint mismatch: {digest(data)}")
    rows = [json.loads(s) for s in data.splitlines()]
    if Counter(r["domain"] for r in rows) != SIZES or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Invalid probe coverage")
    return rows


def unique_object(pairs) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON keys")
    return obj


def grade(row: dict, output: str) -> bool:
    text = output.strip()
    target = row["target"]
    if row["domain"] == "math":
        # Do not take an arbitrary last number from rationale or an unfinished response.
        match = re.fullmatch(r"####\s*([-+]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?)", text.split("\n")[-1].strip())
        return bool(match and Decimal(match[1].replace(",", "")) == Decimal(target.replace(",", "")))
    if isinstance(target, str):
        return text == target
    if row["domain"] == "tools":
        match = re.fullmatch(r"<tool_call>\s*(.*?)\s*</tool_call>", text, flags=re.S)
        if not match:
            return False
        text = match[1]
    try:
        return canonical(json.loads(text, object_pairs_hook=unique_object)) == canonical(target)
    except (ValueError, RecursionError):
        return False


def summarize(records: list[dict]) -> dict:
    def counts(rows):
        return {"n": len(rows), "passed": sum(r["passed"] for r in rows),
                "truncated": sum(r["truncated"] for r in rows)}

    by_domain = defaultdict(list)
    by_kind = defaultdict(list)
    for row in records:
        by_domain[row["domain"]].append(row)
        by_kind[row["domain"] + "/" + row["kind"]].append(row)
    if {k: len(v) for k, v in by_domain.items()} != SIZES:
        raise ValueError("Incomplete outputs")
    return {"by_domain": {k: counts(v) for k, v in by_domain.items()},
            "by_kind": {k: counts(v) for k, v in by_kind.items()}}


def evaluate(rows, model_dir: Path, tokenizer_dir: Path, output: Path, batch_size: int) -> dict:
    # The panel builder must also run on a CPU worker without the inference stack.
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
        for domain, limit in LIMITS.items():
            items = [r for r in rows if r["domain"] == domain]
            for start in range(0, len(items), batch_size):
                batch = items[start:start + batch_size]
                prompts = []
                for row in batch:
                    tools = tools_for(int(row["id"].split("-")[1])) if domain == "tools" else None
                    prompts.append(tokenizer.apply_chat_template(
                        [{"role": "user", "content": row["prompt"]}], tools=tools,
                        tokenize=False, add_generation_prompt=True,
                    ))
                inputs = tokenizer(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
                width = inputs["input_ids"].shape[1]
                if width > 8192:
                    raise RuntimeError(f"Excessive prompt length {width}")
                generated = model.generate(
                    **inputs, max_new_tokens=limit, do_sample=False, num_beams=1, use_cache=True,
                    pad_token_id=pad, eos_token_id=eos, repetition_penalty=1.0,
                )
                for row, prompt, tokens in zip(batch, prompts, generated[:, width:].tolist(), strict=True):
                    truncated = eos not in tokens
                    if not truncated:
                        tokens = tokens[:tokens.index(eos)]
                    # Preserve Qwen tool delimiters. Remove only the end-of-turn token and batch padding.
                    answer = tokenizer.decode(tokens, skip_special_tokens=False)
                    record = {
                        "id": row["id"], "domain": domain, "kind": row["kind"],
                        "prompt_sha256": digest(prompt.encode()), "generated_tokens": len(tokens),
                        "truncated": truncated, "passed": not truncated and grade(row, answer),
                        "output": answer,
                    }
                    records.append(record)
                    stream.write(canonical(record) + "\n")
                stream.flush()
                sys.stdout.write(f"REGRESSION_PROGRESS {domain} {len(records)}/{len(rows)}\n")
                sys.stdout.flush()
    return {
        **summarize(records), "version": VERSION, "panel_sha256": PANEL_SHA256,
        "model": model_dir.name, "tokenizer": tokenizer_dir.name,
        "device": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
        "transformers": transformers.__version__, "batch_size": batch_size, "sampling": "greedy",
        "limits": LIMITS, "eos_token_id": eos, "pad_token_id": pad,
        "wall_s": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--tokenizer", type=Path, help="Use the same pinned tokenizer for both models")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--panel", type=Path, help="Prepared panel.jsonl for offline evaluation")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.prepare_only and (args.panel or args.model or args.tokenizer):
        parser.error("--prepare-only cannot be combined with --model, --panel or --tokenizer")
    if not args.prepare_only and (args.model is None or not (args.model / "config.json").is_file()):
        parser.error("Supply --model pointing at a staged local checkpoint")
    if not 1 <= args.batch_size <= 64:
        parser.error("--batch-size must be 1–64")
    output = args.output.resolve()
    workspace = Path(__file__).resolve().parent.parent.parent
    if output.exists() or ((workspace / "competition").is_dir() and output.is_relative_to(workspace)):
        parser.error("Output must be a new directory outside the repo")
    data = args.panel.read_bytes() if args.panel else panel_bytes()
    rows = checked_rows(data)
    output.mkdir(parents=True)
    manifest = {"version": VERSION, "sources": SOURCES, "sizes": SIZES, "panel_sha256": PANEL_SHA256,
                "source_sha256": digest(Path(__file__).read_bytes().replace(b"\r\n", b"\n"))}
    (output / "manifest.json").write_text(canonical(manifest) + "\n", encoding="utf-8")
    if args.prepare_only:
        (output / "panel.jsonl").write_bytes(data)
        sys.stdout.write("REGRESSION_PANEL " + canonical(manifest) + "\n")
        return
    report = evaluate(rows, args.model, args.tokenizer or args.model, output, args.batch_size)
    (output / "summary.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write("REGRESSION_SUMMARY " + canonical(report["by_domain"]) + "\n")


if __name__ == "__main__":
    main()
