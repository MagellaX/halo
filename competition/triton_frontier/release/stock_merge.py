"""Merge the locally retrained audited Halo adapter using the Modal package settings."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from competition.triton_frontier.verify_checkpoint import verify


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warm", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.warm)
    manifest = json.loads((args.run / "run_manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    adapter = args.run / "adapter/checkpoint-60"
    if (manifest["arm"], manifest["reward_objective"], manifest["seed"], manifest["steps"], manifest["turns"]) != (
        "audit", "compiled2", 731, 60, 1
    ) or Path(manifest["config"]["model_name_or_path"]) != args.warm or Path(summary["checkpoint"]) != adapter:
        raise ValueError("Expected the completed seed-731 audited run on this warm model")
    args.output.mkdir(exist_ok=False)
    base = AutoModelForCausalLM.from_pretrained(str(args.warm), dtype=torch.bfloat16, device_map="auto")
    tuned = PeftModel.from_pretrained(base, str(adapter), is_trainable=False)
    merged = tuned.merge_and_unload(safe_merge=True)
    merged.save_pretrained(args.output, safe_serialization=True, max_shard_size="2GB")
    AutoTokenizer.from_pretrained(str(args.warm)).save_pretrained(args.output)
    sys.stdout.write("MERGED_CHECKPOINT_VERIFIED " + json.dumps(verify(args.output), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
