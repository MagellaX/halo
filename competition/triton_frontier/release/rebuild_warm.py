"""Rebuild the two-stage Qwen3-4B SFT checkpoint used to start kernel RL."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from competition.triton_frontier.prepare_release_data import CURRICULUM_SHA, FRONTIER_SHA
from competition.triton_frontier.release.fetch_inputs import SFT_FILES, fetch_inputs
from competition.triton_frontier.verify_checkpoint import verify

ROOT = Path(__file__).resolve().parents[3]
SFT = ROOT / "scripts/training/sft.py"
BASE = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
STAGES = (
    ("curriculum", CURRICULUM_SHA, 186, 558, "bb8160c3807c650826ad72e3345f1750917f9f9ad3584f99e1d66c2cca6c89a9"),
    ("frontier", FRONTIER_SHA, 120, 20, "258f4d4b998eed179627d82a7083cc4586b305949c9a15ac51d2ddb40d49bb3d"),
)


def _file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_rows(release):
    """Require the original SFT messages and ordering, allowing CRLF checkouts."""
    manifest = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
    if (manifest["base_model"], manifest["base_revision"]) != (BASE, REVISION):
        raise ValueError("The release requires a different base model or revision")
    rows = {}
    for name, panel_sha, count, _, expected in STAGES:
        filename = f"{name}_sft.jsonl"
        text = (release / filename).read_text(encoding="utf-8")
        entry = manifest["files"][filename]
        rows[name] = [json.loads(line) for line in text.splitlines()]
        if (manifest[f"{name}_panel_sha256"] != panel_sha or len(rows[name]) != count or entry["rows"] != count
                or entry["sha256"] != expected or hashlib.sha256(text.encode()).hexdigest() != expected):
            raise ValueError(f"Changed {name} SFT data or panel")
    return rows


def _train(config, steps):
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    subprocess.run([sys.executable, str(SFT), str(config)], cwd=ROOT, env=env, check=True, timeout=7200)
    checkpoint = config.parent / "adapter" / f"checkpoint-{steps}"
    state = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
    if (state["global_step"] != steps or not (checkpoint / "adapter_config.json").is_file()
            or not (checkpoint / "adapter_model.safetensors").is_file()):
        raise RuntimeError(f"Incomplete step-{steps} LoRA checkpoint")
    return checkpoint


def rebuild(output, rows):
    """Run the original Halo SFT recipes sequentially on a single visible GPU."""
    import torch  # noqa: PLC0415
    import yaml  # noqa: PLC0415
    from datasets import load_from_disk  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    from competition.triton_curriculum import run as curriculum  # noqa: PLC0415
    from competition.triton_frontier import run_sft as frontier  # noqa: PLC0415

    if (curriculum.BASE, curriculum.BASE_REVISION, frontier.PANEL_SHA256) != (BASE, REVISION, FRONTIER_SHA):
        raise ValueError("Training source and frozen release disagree")
    if not SFT.is_file():
        raise FileNotFoundError(SFT)
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported() or torch.cuda.mem_get_info()[0] < 55e9:
        raise RuntimeError("Expose one free BF16 GPU with at least 55 GB available")
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < 30e9:
        raise RuntimeError("Use an output volume with at least 30 GB free")
    output.mkdir(exist_ok=False)
    source, options = BASE, {"revision": REVISION}
    for recipe, (name, panel_sha, _, steps, rows_sha) in zip((curriculum, frontier), STAGES, strict=True):
        stage = output / name
        cases = recipe.build_panel(stage / "panel")
        if (stage / "panel" / "panel.sha256").read_text(encoding="utf-8").strip() != panel_sha:
            raise ValueError(f"Regenerated {name} panel changed")
        tokenizer = AutoTokenizer.from_pretrained(source, **options)
        dataset = recipe.prepare_data(cases, tokenizer, stage)
        if list(load_from_disk(str(dataset))["train"]) != rows[name]:
            raise ValueError(f"Regenerated {name} messages or order differ from the release")
        if recipe is curriculum:
            config = curriculum.make_config(dataset, stage)
        else:
            config = frontier.make_config(dataset, stage, stop_step=steps)
            # Keep the original recipe intact. Replace its private input path only in this run's YAML.
            settings = yaml.safe_load(config.read_text(encoding="utf-8"))
            if settings["model_name_or_path"] != str(frontier.MERGED):
                raise ValueError("Unexpected frontier base in generated config")
            settings["model_name_or_path"] = source
            config.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
        checkpoint = _train(config, steps)
        base = AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16, device_map={"": 0}, **options)
        adapter = PeftModel.from_pretrained(base, str(checkpoint), is_trainable=False)
        model = adapter.merge_and_unload(safe_merge=True)
        merged = stage / "merged"
        model.save_pretrained(merged, safe_serialization=True, max_shard_size="5GB")
        tokenizer.save_pretrained(merged)
        del model, adapter, base, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
        info = verify(merged)
        if info["weights"] != 398:
            raise RuntimeError(f"Unexpected Qwen3 weight index after {name}")
        info.update(source=source, revision=options.get("revision"), gpu=torch.cuda.get_device_name(),
                    steps=steps, rows_sha256=rows_sha, config_sha256=_file_sha(config),
                    adapter_sha256=_file_sha(checkpoint / "adapter_model.safetensors"),
                    shard_sha256={s: _file_sha(merged / s) for s in info["shards"]})
        (stage / "rebuild.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        source, options = str(merged), {"local_files_only": True}
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-release", type=Path, help="Local release directory. Defaults to pinned public SFT rows.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true", help="Check frozen SFT rows without a GPU or model download")
    mode.add_argument("--output", type=Path, help="New scratch directory for both stages and merged checkpoints")
    args = parser.parse_args()
    rows = load_rows(args.frozen_release or fetch_inputs(SFT_FILES))
    if args.check_only:
        sys.stdout.write(json.dumps({"model": BASE, "revision": REVISION, "rows": {k: len(v) for k, v in rows.items()}})
                         + "\n")
        return
    model = rebuild(args.output.resolve(), rows)
    sys.stdout.write(f"Warm model for run_rl_cloud --model {model}\n")


if __name__ == "__main__":
    main()
