"""Sample two four-answer groups per fresh program on isolated Modal H200s."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import modal

from competition.triton_frontier import gap_panel as panel
from competition.triton_frontier.modal_eval_rl import MODEL, image, volume

app = modal.App("halo-gap-draw")
PANEL_SHA = "4a5b3b3646b20b83c439f0599fefa228587dba3000d4d8ff43e9b09ff0db19c9"
SHARDS, BATCH_CASES, DRAWS, LIMIT = 6, 4, 8, 896


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, gpu="H200", cpu=4, memory=32768,
              timeout=650, max_containers=6, retries=0)
def sample(shard, revision):
    return sample_impl(shard, revision, panel, PANEL_SHA, SHARDS)


def sample_impl(shard, revision, study, digest, shards):
    sys.path.insert(0, "/workspace")
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    from competition.triton_model_eval import SYSTEM_PROMPT, extract_kernel_source  # noqa: PLC0415

    started = time.monotonic()
    if study.panel_sha() != digest or torch.cuda.get_device_name(0) != "NVIDIA H200":
        raise ValueError("Wrong panel or GPU")
    path = Path("/mnt/checkpoints") / MODEL
    tok = AutoTokenizer.from_pretrained(str(path), padding_side="left", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(path), torch_dtype=torch.bfloat16, device_map={"": 0},
                                                local_files_only=True)
    model.eval()
    cases = list(range(shard, study.COUNT, shards))
    results = []
    with torch.inference_mode():
        for offset in range(0, len(cases), BATCH_CASES):
            items = [study.case(i) for i in cases[offset:offset + BATCH_CASES]]
            prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT},
                                                {"role": "user", "content": item["prompt"]}],
                                               tokenize=False, add_generation_prompt=True) for item in items]
            batch = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
            seed = study.SEED + 10000 + 100 * shard + offset
            torch.manual_seed(seed)
            response = model.generate(**batch, do_sample=True, temperature=0.8, top_p=0.95,
                                      num_return_sequences=DRAWS, max_new_tokens=LIMIT, pad_token_id=tok.eos_token_id)
            tokens = response[:, batch["input_ids"].shape[1]:].tolist()
            for j, item in enumerate(items):
                siblings = []
                for seq in tokens[j * DRAWS:(j + 1) * DRAWS]:
                    text = tok.decode(seq, skip_special_tokens=True)
                    source = extract_kernel_source(text)
                    siblings.append({"source": source, "digest": panel._sha(source),
                                     "truncated": tok.eos_token_id not in seq})
                results.append({"id": item["id"], "prompt_sha256": item["prompt_sha256"], "seed": seed,
                                "siblings": siblings})
            sys.stdout.write(f"GAP_DRAW {shard} {len(results)} / {len(cases)}\n")
            sys.stdout.flush()
    return {"shard": shard, "panel": digest, "model": MODEL, "device": torch.cuda.get_device_name(0),
            "call": modal.current_function_call_id(), "revision": revision, "records": results,
            "elapsed": time.monotonic() - started}


@app.local_entrypoint()
def main():
    dest = Path(__file__).resolve().parent / "results/gap-v1"
    dest.mkdir(exist_ok=True, parents=True)
    if panel.panel_sha() != PANEL_SHA:
        raise ValueError("Changed study")
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    jobs = [(s, sample.spawn(s, rev)) for s in range(SHARDS) if not (dest / f"draw-{s}.json").exists()]
    failed = []
    for s, job in jobs:
        try:
            output = job.get()
            with (dest / f"draw-{s}.json").open("x", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(output, sort_keys=True) + "\n")
            sys.stdout.write(f"DRAW_DONE {s} {len(output['records'])} {output['elapsed']:.2f}\n")
            sys.stdout.flush()
        except Exception as exc:
            failed.append(str(exc))
    if failed:
        raise RuntimeError(str(failed))
