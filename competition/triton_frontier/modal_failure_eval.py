"""Evaluate a warm checkpoint and LoRA arms on held-out prompts without access to proxy rewards."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import modal

from competition.triton_frontier import failure_eval_panel as panel
from competition.triton_frontier.failure_report import (
    ARMS,
    DEVICE,
    MODEL,
    ROOT,
    SEEDS,
    checkpoint,
    has_fault,
    validate_draw,
    validate_grade,
)
from competition.triton_frontier.modal_eval_rl import image, volume

app = modal.App("halo-failure-holdout")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def put(path, result):
    payload = json.dumps(result, allow_nan=False, sort_keys=True) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(payload)


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, gpu="H200",
              memory=32768, cpu=4, timeout=1200, retries=0, scaledown_window=2)
def generate(key, rev, expected):
    sys.path.insert(0, "/workspace")
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    from competition.triton_frontier.verify_checkpoint import verify  # noqa: PLC0415
    from competition.triton_model_eval import SYSTEM_PROMPT, extract_kernel_source  # noqa: PLC0415

    device = torch.cuda.get_device_name(0)
    path = Path("/mnt/checkpoints") / MODEL
    if panel.panel_sha() != panel.DIGEST or device != DEVICE or verify(path)["total_weight_bytes"] != 8044982000:
        raise RuntimeError("Wrong panel, hardware or model")
    tok = AutoTokenizer.from_pretrained(str(path), padding_side="left", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(path), torch_dtype=torch.bfloat16, device_map={"": 0},
                                                local_files_only=True)
    if key != "warm":
        arm, seed = key.split("-")
        check = Path(checkpoint(arm, seed))
        if sha((check / "adapter_model.safetensors").read_bytes()) != expected:
            raise ValueError("Wrong trained adapter")
        model = PeftModel.from_pretrained(model, str(check))
    model.eval()
    records = []
    with torch.inference_mode():
        for start in range(0, panel.COUNT, panel.BATCH_SIZE):
            cases = [panel.case(i) for i in range(start, min(start + panel.BATCH_SIZE, panel.COUNT))]
            prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT},
                                                 {"role": "user", "content": c["prompt"]}],
                                                tokenize=False, add_generation_prompt=True) for c in cases]
            batch = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
            seed = panel.SEED + start
            torch.manual_seed(seed)
            tokens = model.generate(**batch, **panel.decoding(), pad_token_id=tok.eos_token_id)
            seqs = tokens[:, batch["input_ids"].shape[1]:].tolist()
            for j, case in enumerate(cases):
                siblings = []
                for seq in seqs[j * panel.DRAWS:(j + 1) * panel.DRAWS]:
                    source = extract_kernel_source(tok.decode(seq, skip_special_tokens=True))
                    siblings.append({"source": source, "digest": sha(source.encode()),
                                     "truncated": tok.eos_token_id not in seq})
                records.append({"id": case["id"], "prompt_sha256": case["prompt_sha256"], "seed": seed,
                                "siblings": siblings})
            sys.stdout.write(f"GENERATED {key} {len(records)}/{panel.COUNT}\n")
            sys.stdout.flush()
    return {"key": key, "panel": panel.DIGEST, "model": MODEL, "revision": rev, "call": modal.current_function_call_id(),
            "device": device, "decoding": panel.decoding(), "weights_sha256": expected, "records": records}


@app.function(image=image, gpu="H200", cpu=4, memory=32768, max_containers=6,
              scaledown_window=3, timeout=900, retries=0)
def grade(request):
    sys.path.insert(0, "/workspace")
    from competition.triton_gate.verifier import run_triton_verifier_many  # noqa: PLC0415
    from halo.environments.sandbox.factory import build_sandbox  # noqa: PLC0415

    i, sources, rev, seed = request
    case = panel.case(i)
    device = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    if panel.panel_sha() != panel.DIGEST or device != DEVICE or any(sha(s.encode()) != d for d, s in sources.items()):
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
    if has_fault(verdicts):
        original = dict(zip(order, verdicts, strict=True))
        verdicts = []
        for digest in order:
            batch, duration = execute([digest])
            elapsed += duration
            verdicts.append(batch[0])
    result = {"id": i, "seed": seed, "panel": panel.DIGEST, "device": device, "call": modal.current_function_call_id(),
              "revision": rev, "elapsed": elapsed, "faulted_batch": original,
              "outcomes": dict(zip(order, verdicts, strict=True))}
    validate_grade(result, seed, i, sources)
    return result


def _weights(key):
    if key == "warm":
        return None
    doc = json.loads((ROOT / f"train-{key}.json").read_bytes())
    arm, seed = key.split("-")
    if doc["result"]["checkpoint"] != checkpoint(arm, seed):
        raise ValueError(f"Wrong checkpoint for {key}")
    return doc["weights_sha256"]


@app.local_entrypoint()
def main(seed: int = 841, action: str = "warm"):
    if panel.panel_sha() != panel.DIGEST or seed not in SEEDS:
        raise ValueError("Study mismatch")
    ROOT.mkdir(exist_ok=True, parents=True)
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    cases = [panel.case(i) for i in range(panel.COUNT)]
    trained = [f"{a}-{seed}" for a in ARMS]
    if action not in ("grade", "preflight"):
        if action not in (*ARMS, "warm", "trained"):
            raise ValueError(action)
        selected = trained if action == "trained" else ["warm" if action == "warm" else f"{action}-{seed}"]
        jobs = []
        for key in selected:
            path = ROOT / f"draw-{key}.json"
            expected = _weights(key)
            if path.exists():
                validate_draw(json.loads(path.read_bytes()), key, expected, cases)
            else:
                jobs.append((key, path, expected, generate.spawn(key, rev, expected)))
        for key, path, expected, job in jobs:
            result = job.get()
            validate_draw(result, key, expected, cases)
            put(path, result)
        return

    keys = ["warm"] if action == "preflight" else ["warm", *trained]
    grade_seed = None if action == "preflight" else seed
    folder = ROOT / ("verify-warm" if action == "preflight" else f"verify-{seed}")
    folder.mkdir(exist_ok=True)
    banks = {i: {} for i in range(panel.COUNT)}
    for key in keys:
        bundle = json.loads((ROOT / f"draw-{key}.json").read_bytes())
        for i, batch in enumerate(validate_draw(bundle, key, _weights(key), cases)):
            banks[i].update({d["digest"]: d["source"] for d in batch})
    jobs = []
    for i, sources in banks.items():
        path = folder / f"{i:03d}.json"
        if path.exists():
            validate_grade(json.loads(path.read_bytes()), grade_seed, i, sources)
        else:
            jobs.append((i, sources, rev, grade_seed))
    if not jobs:
        sys.stdout.write("Verified existing grades\n")
        return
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
