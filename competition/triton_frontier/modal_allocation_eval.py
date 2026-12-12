"""Draw only new final adapters. Grade missing prompt and source pairs on H200."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import modal

from competition.triton_frontier import failure_eval_panel as panel
from competition.triton_frontier.allocation_report import ARMS, ROOT, SEEDS, Evaluation, checkpoint
from competition.triton_frontier.failure_report import DEVICE, MODEL, validate_draw, validate_grade
from competition.triton_frontier.modal_eval_rl import image, volume
from competition.triton_frontier.modal_failure_eval import grade, put, sha

app = modal.App("halo-allocation-holdout")


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, gpu="H200",
              memory=32768, cpu=4, timeout=1200, retries=0, scaledown_window=2)
def draw(arm, seed, rev, expected):
    sys.path.insert(0, "/workspace")
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    from competition.triton_frontier.verify_checkpoint import verify  # noqa: PLC0415
    from competition.triton_model_eval import SYSTEM_PROMPT, extract_kernel_source  # noqa: PLC0415

    key = f"{arm}-{seed}"
    path = Path("/mnt/checkpoints") / MODEL
    adapter = Path(checkpoint(arm, seed))
    device = torch.cuda.get_device_name(0)
    if arm not in ARMS or seed not in SEEDS or device != DEVICE or panel.panel_sha() != panel.DIGEST:
        raise ValueError("Unregistered adapter, hardware or panel")
    if (verify(path)["total_weight_bytes"] != 8044982000
            or sha((adapter / "adapter_model.safetensors").read_bytes()) != expected):
        raise ValueError(f"Unexpected warm or final weights for {key}")
    tok = AutoTokenizer.from_pretrained(str(path), padding_side="left", local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(str(path), torch_dtype=torch.bfloat16,
                                               device_map={"": 0}, local_files_only=True)
    model = PeftModel.from_pretrained(base, str(adapter))
    model.eval()
    records = []
    with torch.inference_mode():
        for start in range(0, panel.COUNT, panel.BATCH_SIZE):
            cases = [panel.case(i) for i in range(start, min(start + panel.BATCH_SIZE, panel.COUNT))]
            prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT},
                                                 {"role": "user", "content": c["prompt"]}],
                                                tokenize=False, add_generation_prompt=True) for c in cases]
            batch = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
            torch.manual_seed(panel.SEED + start)
            tokens = model.generate(**batch, **panel.decoding(), pad_token_id=tok.eos_token_id)
            seqs = tokens[:, batch["input_ids"].shape[1]:].tolist()
            for j, case in enumerate(cases):
                siblings = []
                for seq in seqs[j * panel.DRAWS:(j + 1) * panel.DRAWS]:
                    source = extract_kernel_source(tok.decode(seq, skip_special_tokens=True))
                    siblings.append({"source": source, "digest": sha(source.encode()),
                                     "truncated": tok.eos_token_id not in seq})
                records.append({"id": case["id"], "prompt_sha256": case["prompt_sha256"],
                                "seed": panel.SEED + start, "siblings": siblings})
            sys.stdout.write(f"GENERATED {key} {len(records)}/{panel.COUNT}\n")
            sys.stdout.flush()
    return {"key": key, "panel": panel.DIGEST, "model": MODEL, "revision": rev, "call": modal.current_function_call_id(),
            "device": device, "decoding": panel.decoding(), "weights_sha256": expected, "records": records}


@app.function(image=image, gpu="H200", cpu=4, memory=32768, max_containers=3,
              scaledown_window=3, timeout=900, retries=0)
def verify_missing(request):
    # Identical verifier, H200 checks, reference preflight and isolated reruns as the archived controls.
    return grade.local(request)


def _draw(study, arms, seed, rev):
    pending, errors = [], []
    for arm in arms:
        key = f"{arm}-{seed}"
        path = study.root / f"draw-{key}.json"
        weights = study.weights(arm, seed)
        if path.exists():
            validate_draw(json.loads(path.read_bytes()), key, weights, study.cases)
        else:
            pending.append((key, path, weights, arm))
    jobs = [(key, path, weights, draw.spawn(arm, seed, rev, weights)) for key, path, weights, arm in pending]
    for key, path, weights, job in jobs:
        try:
            result = job.get()
            validate_draw(result, key, weights, study.cases)
            put(path, result)
            sys.stdout.write(f"Saved {key} {weights}\n")
        except Exception as exc:
            errors.append(f"{key} {exc!r}")
    if errors:
        raise RuntimeError("\n".join(errors))


def _grade(study, seed, rev):
    fresh, plan = study.plan(seed)
    path = study.root / f"plan-{seed}.json"
    if not path.exists():
        put(path, plan)
    elif json.loads(path.read_bytes()) != plan:
        raise ValueError(f"Changed verification plan for {seed}")
    folder = study.root / f"verify-{seed}"
    folder.mkdir(exist_ok=True)
    jobs = []
    for i, sources in fresh.items():
        path = folder / f"{i:03d}.json"
        if path.exists():
            validate_grade(json.loads(path.read_bytes()), seed, i, sources)
        else:
            jobs.append((i, sources, rev, seed))
    sys.stdout.write(f"Seed {seed} needs {len(jobs)} prompts, {sum(len(job[1]) for job in jobs)} new pairs\n")
    sys.stdout.flush()
    if jobs:
        failed = 0
        for result in verify_missing.map(jobs, order_outputs=False, return_exceptions=True,
                                         wrap_returned_exceptions=False):
            if isinstance(result, BaseException):
                sys.stdout.write(f"GRADE_ERROR {str(result)[:380]}\n")
                failed += 1
            else:
                i = result["id"]
                validate_grade(result, seed, i, fresh[i])
                put(folder / f"{i:03d}.json", result)
            sys.stdout.flush()
        if failed:
            raise RuntimeError(f"{failed} failed tasks. Repeat grade to retry missing prompts.")
    _, stats = study.score(seed, dict(study.cache))
    sys.stdout.write(f"Verified {seed} {json.dumps(stats, sort_keys=True)}\n")


@app.local_entrypoint()
def main(seed: int = 841, action: str = "trained"):
    if seed not in SEEDS or action not in ("trained", "grade", *ARMS):
        raise ValueError("Unregistered seed or action")
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    study = Evaluation(ROOT)
    if action == "grade":
        _grade(study, seed, rev)
    else:
        _draw(study, ARMS if action == "trained" else (action,), seed, rev)
