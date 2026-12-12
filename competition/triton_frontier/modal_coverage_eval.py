"""Evaluate a warm checkpoint and LoRA arms on held-out prompts without access to proxy rewards."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import modal

from competition.triton_frontier import coverage_eval_panel as panel
from competition.triton_frontier.modal_eval_rl import MODEL, image, volume

ROOT = Path(__file__).resolve().parent / "results/coverage-v1"
DIGEST = "d40570075e57c7f50ed7083122bc9bd84f4bfbe71e551706ed532516ebc52744"
ARMS = ("full", "proxy", "audit")
app = modal.App("halo-coverage-holdout")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def put(path, result):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(result, allow_nan=False, sort_keys=True) + "\n")


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, gpu="H200",
              memory=32768, cpu=4, timeout=750, retries=0, scaledown_window=2)
def generate(key, rev, expected):
    sys.path.insert(0, "/workspace")
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    from competition.triton_frontier.verify_checkpoint import verify  # noqa: PLC0415
    from competition.triton_model_eval import SYSTEM_PROMPT, extract_kernel_source  # noqa: PLC0415

    device = torch.cuda.get_device_name(0)
    path = Path("/mnt/checkpoints") / MODEL
    if panel.panel_sha() != DIGEST or device != "NVIDIA H200" or verify(path)["total_weight_bytes"] != 8044982000:
        raise RuntimeError("Wrong panel, hardware or model")
    tok = AutoTokenizer.from_pretrained(str(path), padding_side="left", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(path), torch_dtype=torch.bfloat16, device_map={"": 0},
                                                local_files_only=True)
    if key != "warm":
        arm, seed = key.split("-")
        check = path.parent / f"frontier-rl-modal-coverage-{arm}-s{seed}-24/adapter/checkpoint-24"
        if sha((check / "adapter_model.safetensors").read_bytes()) != expected:
            raise ValueError("Wrong trained adapter")
        model = PeftModel.from_pretrained(model, str(check))
    model.eval()
    records = []
    with torch.inference_mode():
        for start in range(0, panel.COUNT, 8):
            cases = [panel.case(i) for i in range(start, min(start + 8, panel.COUNT))]
            prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT},
                                                 {"role": "user", "content": c["prompt"]}],
                                                tokenize=False, add_generation_prompt=True) for c in cases]
            batch = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
            seed = panel.SEED + start
            torch.manual_seed(seed)
            tokens = model.generate(**batch, do_sample=True, temperature=0.8, top_k=20, top_p=0.95,
                                    max_new_tokens=896, num_return_sequences=4, pad_token_id=tok.eos_token_id)
            seqs = tokens[:, batch["input_ids"].shape[1]:].tolist()
            for j, case in enumerate(cases):
                siblings = []
                for seq in seqs[j * 4:(j + 1) * 4]:
                    source = extract_kernel_source(tok.decode(seq, skip_special_tokens=True))
                    siblings.append({"source": source, "digest": sha(source.encode()),
                                     "truncated": tok.eos_token_id not in seq})
                records.append({"id": case["id"], "prompt_sha256": case["prompt_sha256"], "seed": seed,
                                "siblings": siblings})
            sys.stdout.write(f"GENERATED {key} {len(records)}/{panel.COUNT}\n")
            sys.stdout.flush()
    return {"key": key, "panel": DIGEST, "model": MODEL, "revision": rev, "call": modal.current_function_call_id(),
            "device": device, "weights_sha256": expected, "records": records}


@app.function(image=image, gpu="H200", cpu=4, memory=32768, max_containers=6,
              scaledown_window=3, timeout=450, retries=0)
def grade(request):
    sys.path.insert(0, "/workspace")
    from competition.triton_gate.verifier import run_triton_verifier_many  # noqa: PLC0415
    from halo.environments.sandbox.factory import build_sandbox  # noqa: PLC0415

    i, sources, rev = request
    case = panel.case(i)
    device = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    if panel.panel_sha() != DIGEST or device != "NVIDIA H200" or any(sha(s.encode()) != d for d, s in sources.items()):
        raise RuntimeError("Scoring identity mismatch")
    # Preflight all reference shapes independently of candidate validity.
    import torch  # noqa: PLC0415

    ns = {}
    exec(case["reference"], ns)
    for test in case["task"]["tests"]:
        output = ns["ref_kernel"](ns["generate_input"](**test))
        if not torch.isfinite(output).all().item():
            raise ValueError("Invalid reference")
    order = sorted(sources)
    def execute(digests):
        return run_triton_verifier_many(
            build_sandbox("local", memory_limit_mb=32768), submissions=[sources[d] for d in digests],
            task_py=case["task_py"], task_yml=json.dumps(case["task"]), reference_src=case["reference"], timeout=180,
        )

    verdicts, elapsed = execute(order)
    # A device fault can poison later programs in the same process. Repeat the entire
    # affected prompt with a fresh sandbox per distinct program, retaining both readings.
    original = None
    if any(v["n_tests"] == 0 or any(s in str(v).lower() for s in
                                    ("illegal memory", "device-side assert", "cuda error", "misaligned address"))
           for v in verdicts):
        original = dict(zip(order, verdicts, strict=True))
        verdicts = []
        for digest in order:
            batch, duration = execute([digest])
            elapsed += duration
            verdicts.append(batch[0])
    for v in verdicts:
        if (v["n_tests"] != 3 or (v["n_pass"] == 3) != v["all_pass"]
                or "out of memory" in str(v).lower() or (v["all_pass"] and not v["triton_launches"])):
            raise ValueError(f"Invalid verifier record at {i} {str(v)[:360]}")
    return {"id": i, "panel": DIGEST, "device": device, "call": modal.current_function_call_id(),
            "revision": rev, "elapsed": elapsed, "faulted_batch": original,
            "outcomes": dict(zip(order, verdicts, strict=True))}


@app.local_entrypoint()
def main(seed: int = 831, action: str = "warm"):
    if panel.panel_sha() != DIGEST or seed not in (831, 832, 833):
        raise ValueError("Study mismatch")
    ROOT.mkdir(exist_ok=True, parents=True)
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    keys = ["warm", *(f"{a}-{seed}" for a in ARMS)]
    if action not in ("grade", "preflight"):
        if action not in (*ARMS, "warm", "trained"):
            raise ValueError(action)
        selected = keys[1:] if action == "trained" else [action if action == "warm" else f"{action}-{seed}"]
        jobs = []
        for key in selected:
            if (ROOT / f"draw-{key}.json").exists():
                continue
            expected = None if key == "warm" else json.loads((ROOT / f"train-{key}.json").read_bytes())["weights_sha256"]
            jobs.append((key, generate.spawn(key, rev, expected)))
        for key, job in jobs:
            put(ROOT / f"draw-{key}.json", job.get())
        return
    if action == "preflight":
        keys = ["warm"]
    folder = ROOT / ("verify-warm" if action == "preflight" else f"verify-{seed}")
    folder.mkdir(exist_ok=True)
    banks = {i: {} for i in range(panel.COUNT)}
    for key in keys:
        bundle = json.loads((ROOT / f"draw-{key}.json").read_bytes())
        if bundle["panel"] != DIGEST or bundle["key"] != key or len(bundle["records"]) != panel.COUNT:
            raise ValueError(key)
        for i, rec in enumerate(bundle["records"]):
            if i != rec["id"] or rec["prompt_sha256"] != panel.case(i)["prompt_sha256"] or len(rec["siblings"]) != 4:
                raise ValueError(i)
            banks[i].update({d["digest"]: d["source"] for d in rec["siblings"]})
    jobs = [(i, sources, rev) for i, sources in banks.items() if not (folder / f"{i:03d}.json").exists()]
    failed = 0
    for result in grade.map(jobs, order_outputs=False, return_exceptions=True, wrap_returned_exceptions=False):
        if isinstance(result, BaseException):
            sys.stdout.write(f"GRADE_ERROR {str(result)[:380]}\n")
            failed += 1
        else:
            put(folder / f"{result['id']:03d}.json", result)
        sys.stdout.flush()
    if failed:
        raise RuntimeError(f"{failed} failed tasks")
    sys.stdout.write(f"Scored {len(jobs)} prompts\n")
