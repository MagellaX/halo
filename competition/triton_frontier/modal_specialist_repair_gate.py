"""Frozen composition gate for a public kernel specialist under Halo's contract."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import modal

from competition.triton_frontier.modal_broad_transfer import (
    COMPOSITION_SELECTION,
    DRT_ALL,
    ROOT,
    SEEDS,
    image,
    selected_tasks,
    volume,
)

MODEL_ID = "hkust-nlp/drkernel-8b"
MODEL_REVISION = "990fe42cd4970686b50d9e84f25043270618ed7f"
RUN_TAG = "drkernel8b-composition-repair-v1"
MAX_TURNS = 3
app = modal.App("halo-specialist-composition-repair-gate")
EXAMPLE = """Example of the required answer format for adding two tensors:
```python
import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n: tl.constexpr, block: tl.constexpr):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    x = tl.load(x_ptr + offsets, offsets < n, other=0)
    y = tl.load(y_ptr + offsets, offsets < n, other=0)
    tl.store(out_ptr + offsets, x + y, offsets < n)

def custom_kernel(data):
    x, y = data
    out = torch.empty_like(x)
    n = x.numel()
    add_kernel[(triton.cdiv(n, 256),)](x, y, out, n, 256)
    return out
```
Follow this file structure, but implement the actual requested workload. """


def feedback(verdict: dict) -> str:
    if verdict.get("all_pass"):
        speed = verdict.get("geom_speedup") or 0.0
        return (f"All strict GPU tests passed. Speedup against torch.compile: {speed:.4f}x. "
                "Improve the code to exceed 1.05x while retaining correctness. "
                "Return a complete Python file defining custom_kernel(data).")
    detail = verdict.get("error") or "; ".join(verdict.get("test_errors", [])[:2])
    if not detail:
        detail = "The strict GPU tests failed."
    return (f"Strict GPU verifier: {verdict.get('n_pass', 0)}/{verdict.get('n_tests', 0)} "
            f"tests passed. Failure: {detail[:1200]}\n"
            "Repair the implementation. Return a complete Python file defining "
            "custom_kernel(data), with computation inside Triton kernels. No explanation.")


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, gpu="H200",
              cpu=4, memory=32768, timeout=7200)
def measure(selection_sha: str, source_sha: str, prompt_style: str = "zero") -> dict:
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    from competition.kernel_eval.upstream.kernels import extract_kernel_source  # noqa: PLC0415
    from competition.triton_gate.verifier import run_triton_verifier  # noqa: PLC0415
    from competition.triton_model_eval import SYSTEM_PROMPT  # noqa: PLC0415
    from halo.environments.sandbox.factory import build_sandbox  # noqa: PLC0415

    if prompt_style not in {"zero", "example", "example_prefill",
                            "example_prefill_chatstop"}:
        raise ValueError(prompt_style)
    tasks = selected_tasks(selection_sha, "composition")
    run_tag = {"zero": RUN_TAG, "example": RUN_TAG + "-example",
               "example_prefill": RUN_TAG + "-example-prefill-4096",
               "example_prefill_chatstop": RUN_TAG + "-example-prefill-chatstop-4096"}[prompt_style]
    prefill_style = prompt_style in {"example_prefill", "example_prefill_chatstop"}
    max_turns = 1 if prefill_style else MAX_TURNS
    max_new_tokens = 4096 if prefill_style else 2048
    prefix = ("import torch\nimport triton\nimport triton.language as tl\n\n"
              if prefill_style else "")
    output = Path("/mnt/checkpoints") / run_tag
    output.mkdir(exist_ok=True)
    trace_file = output / "turns.jsonl"
    rows = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()
            if line.strip()] if trace_file.is_file() else []
    lookup = {(row["task_id"], row["seed"], row["turn"]): row for row in rows}
    if len(lookup) != len(rows) or any(row["selection_sha"] != selection_sha
                                     or row["model_revision"] != MODEL_REVISION
                                     or row.get("prompt_style", "zero") != prompt_style
                                     for row in rows):
        raise RuntimeError("Incompatible or duplicate saved specialist traces")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    assistant_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if not isinstance(assistant_end_id, int) or assistant_end_id < 0:
        raise RuntimeError("Tokenizer has no assistant turn terminator")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    sandbox = build_sandbox("local", memory_limit_mb=32768)
    with trace_file.open("a", encoding="utf-8") as stream:
        # Cover the entire panel at turn 1 before buying any second/third turns.
        # This keeps a budget-limited partial run from being one-task evidence.
        for turn in range(1, max_turns + 1):
            for task_index, task in enumerate(tasks):
                directory = task["directory"]
                task_py = (directory / "task.py").read_text(encoding="utf-8")
                task_yml = (directory / "task.yml").read_text(encoding="utf-8")
                reference = (directory / "reference.py").read_text(encoding="utf-8")
                for seed in SEEDS:
                    system = SYSTEM_PROMPT + ("\n\n" + EXAMPLE if prompt_style != "zero" else "")
                    messages = [{"role": "system", "content": system},
                                {"role": "user", "content": task["prompt"]}]
                    prior_success = False
                    for previous_turn in range(1, turn):
                        prior = lookup[(task["task_id"], seed, previous_turn)]
                        if (prior["verdict"].get("all_pass") and
                                (prior["verdict"].get("geom_speedup") or 0) > 1.05):
                            prior_success = True
                            break
                        messages.extend([{"role": "assistant", "content": prior["completion"]},
                                         {"role": "user", "content": feedback(prior["verdict"])}])
                    if prior_success:
                        continue
                    key = (task["task_id"], seed, turn)
                    row = lookup.get(key)
                    if row is None:
                        rendered = tokenizer.apply_chat_template(
                            messages, tokenize=False, add_generation_prompt=True) + prefix
                        ids = tokenizer(rendered, return_tensors="pt")["input_ids"].to(model.device)
                        rng_seed = seed + task_index * 1000 + turn * 100_000
                        torch.manual_seed(rng_seed)
                        torch.cuda.manual_seed_all(rng_seed)
                        with torch.inference_mode():
                            stop_ids = ([tokenizer.eos_token_id, assistant_end_id]
                                        if prompt_style == "example_prefill_chatstop"
                                        else tokenizer.eos_token_id)
                            generated = model.generate(
                                input_ids=ids, do_sample=True, temperature=0.8, top_p=0.95,
                                max_new_tokens=max_new_tokens,
                                eos_token_id=stop_ids,
                                pad_token_id=tokenizer.eos_token_id)
                        completion = prefix + tokenizer.decode(
                            generated[0, ids.shape[-1]:].tolist(), skip_special_tokens=True)
                        source = extract_kernel_source(completion)
                        try:
                            verdict, verifier_s = run_triton_verifier(
                                sandbox, submission=source, task_py=task_py, task_yml=task_yml,
                                reference_src=reference, timeout=180.0,
                                benchmark_baseline="compiled")
                        except Exception as error:
                            verdict = {"all_pass": False, "error": repr(error)[-1200:],
                                       "n_pass": 0, "n_tests": 0, "geom_speedup": None}
                            verifier_s = None
                        row = {"selection_sha": selection_sha, "source_sha": source_sha,
                               "prompt_style": prompt_style,
                               "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
                               "task_id": task["task_id"], "prompt_sha256": task["prompt_sha256"],
                               "seed": seed, "turn": turn, "completion": completion,
                               "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                               "generated_tokens": int(generated.shape[-1] - ids.shape[-1]),
                               "generation_limit": max_new_tokens,
                               "assistant_turn_ended": bool(generated[0, -1].item() == assistant_end_id),
                               "verdict": verdict, "verifier_s": verifier_s}
                        stream.write(json.dumps(row, sort_keys=True) + "\n")
                        stream.flush()
                        lookup[key] = row
                        volume.commit()

    successes = {row["task_id"] for row in lookup.values()
                 if row["verdict"].get("all_pass")
                 and (row["verdict"].get("geom_speedup") or 0) > 1.05}
    summary = {"run_tag": run_tag, "selection_sha": selection_sha,
               "source_sha": source_sha, "model_id": MODEL_ID,
               "model_revision": MODEL_REVISION, "prompt_style": prompt_style,
               "tasks": len(tasks),
               "seeds": list(SEEDS), "max_turns": max_turns,
               "generation_limit": max_new_tokens,
               "measured_turns": len(lookup),
               "correct_turns": sum(bool(row["verdict"].get("all_pass")) for row in lookup.values()),
               "fast_turns": sum(bool(row["verdict"].get("all_pass")) and
                                 (row["verdict"].get("geom_speedup") or 0) > 1.05
                                 for row in lookup.values()),
               "fast_distinct_tasks": len(successes), "fast_task_ids": sorted(successes),
               "first_turn_fast": sum(row["turn"] == 1 and bool(row["verdict"].get("all_pass"))
                                      and (row["verdict"].get("geom_speedup") or 0) > 1.05
                                      for row in lookup.values()),
               "error_types": dict(Counter(
                   (row["verdict"].get("error") or "test_failure").split(":", 1)[0]
                   for row in lookup.values() if not row["verdict"].get("all_pass")))}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                                         encoding="utf-8")
    volume.commit()
    return summary


@app.local_entrypoint()
def main(prompt_style: str = "zero") -> None:
    if not (DRT_ALL / "manifest.json").is_file():
        raise FileNotFoundError(DRT_ALL / "manifest.json")
    selection_sha = hashlib.sha256(COMPOSITION_SELECTION.read_bytes()).hexdigest()
    source_sha = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                         cwd=ROOT, text=True).strip()
    sys.stdout.write("SPECIALIST_GATE " + json.dumps(measure.remote(selection_sha, source_sha,
                                                                    prompt_style),
                                                      sort_keys=True) + "\n")
