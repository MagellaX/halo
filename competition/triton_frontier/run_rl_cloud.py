"""Prepare one matched Halo RL arm on cloud and run its full training horizon."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

from competition.triton_frontier.prepare_rl_panel import prepare, prepare_frozen
from competition.triton_frontier.verify_checkpoint import verify

TEMPLATE = Path("/workspace/competition/triton_frontier/frontier_rl.yaml")


def emit(tag: str, payload: dict) -> None:
    sys.stdout.write(tag + " " + json.dumps(payload, sort_keys=True) + "\n")
    sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("full", "audit", "proxy", "targeted", "center", "uniform"), required=True)
    parser.add_argument("--model", required=True,
                        help="Merged local warm checkpoint or public Hugging Face model ID")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--screen", type=Path)
    selection.add_argument("--frozen-release", type=Path)
    selection.add_argument("--coverage", action="store_true")
    selection.add_argument("--failure", action="store_true")
    parser.add_argument("--compiled-screen", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--turns", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=10)
    args = parser.parse_args()
    if args.arm in {"center", "uniform"} and not args.failure:
        parser.error("Allocation requires the failure panel and pipelined generation")
    if args.frozen_release and args.compiled_screen:
        parser.error("--compiled-screen is used only with --screen")
    if args.steps < 20 or args.steps > 120:
        raise ValueError("Paired RL horizon must be 20–120 steps")
    if not 1 <= args.turns <= 8:
        raise ValueError("Kernel revision horizon must be 1–8 turns")
    if not 1 <= args.save_every <= args.steps:
        raise ValueError("Checkpoint interval must be between 1 and the training horizon")
    started = time.perf_counter()
    # Modal can reuse a container for another arm after a call completes.
    # Keep each call's prepared panel and config in its own directory.
    root = Path(f"/workspace/frontier_rl_s{args.seed}_{args.arm}_{args.steps}_t{args.turns}")
    local_model = Path(args.model)
    if not local_model.is_dir():
        if local_model.is_absolute() or len(args.model.split("/")) != 2:
            raise FileNotFoundError(f"Warm model is neither a local checkpoint nor a Hub ID: {args.model}")
        local_model = Path(snapshot_download(repo_id=args.model, token=False))
    model = verify(local_model)
    if args.failure:
        from competition.triton_frontier.failure_data import prepare_coverage as prep_failure  # noqa: PLC0415

        selected = prep_failure(root)
    elif args.coverage:
        from competition.triton_frontier.coverage_data import prepare_coverage  # noqa: PLC0415

        selected = prepare_coverage(root)
    else:
        selected = (prepare_frozen(args.frozen_release, root) if args.frozen_release else
                    prepare(args.screen, root, args.compiled_screen))
    screen_summary = (json.loads((args.screen / "summary.json").read_text(encoding="utf-8"))
                      if args.screen else {"temperature": 0.8, "top_p": 0.95})
    args.output.mkdir(parents=True, exist_ok=False)
    url = os.environ.get("HALO_ROLLOUT_SERVER_URL")
    if not url:
        prefix = os.environ["HF_NETWORK_GROUP_PREFIX"]
        url = f"http://{prefix}sglang:30000"
    for attempt in range(120):
        try:
            urllib.request.urlopen(url + "/health", timeout=5).close()
            break
        except Exception:
            if attempt == 119:
                raise RuntimeError("SGLang server did not become healthy") from None
            time.sleep(5)
    config = yaml.safe_load(TEMPLATE.read_text(encoding="utf-8"))
    config.update({"model_name_or_path": str(local_model), "rollout_server_url": url,
                   "max_steps": args.steps, "save_steps": args.save_every,
                   "save_total_limit": 2,
                   "output_dir": str(args.output / "adapter"),
                   "seed": args.seed, "data_seed": args.seed})
    config["rollout_temperature"] = screen_summary.get("temperature", 0.8)
    config["rollout_top_p"] = screen_summary.get("top_p", 0.95)
    config["max_turns"] = args.turns
    if args.failure:
        config["per_device_train_batch_size"] = 8
    config["environment_kwargs"]["run_fix"] = args.turns > 1
    config["dataset"] = [str(root / "train.jsonl")]
    config["environment_kwargs"]["cases_root"] = str(root / "panel")
    config["environment_kwargs"]["speedup_cap"] = (
        2.0 if selected["reward_objective"] == "compiled2" else 4.0
    )
    config_path = root / "frontier_rl.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    manifest = {"arm": args.arm, "seed": args.seed, "steps": args.steps,
                "turns": args.turns,
                "reward_objective": selected["reward_objective"],
                "save_every": args.save_every,
                "model": model, "selection": selected, "server_url": url,
                "config": config, "source_sha": os.environ.get("HALO_TRITON_COMMIT")}
    (args.output / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    emit("FRONTIER_RL_START", {"arm": args.arm, "seed": args.seed, "steps": args.steps,
                               "turns": args.turns,
                               "selected": selected["selected"], "mixed": selected["mixed_correctness"],
                               "model": str(args.model), "output": str(args.output)})
    env = os.environ.copy()
    env["HALO_TRITON_ARM"] = args.arm
    env["HALO_TRITON_OVERLAP"] = "1" if args.failure else "0"
    env["HALO_TRITON_REWARD_OBJECTIVE"] = selected["reward_objective"]
    env["HALO_TRITON_TRACE"] = str(args.output / "trace.jsonl")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    subprocess.run(["torchrun", "--nproc_per_node=1", "-m", "competition.triton_frontier.train_rl",
                    str(config_path)], check=True, timeout=7 * 3600, env=env)
    checkpoint = args.output / "adapter" / f"checkpoint-{args.steps}"
    if not (checkpoint / "adapter_config.json").is_file():
        raise RuntimeError("Halo RL checkpoint is missing")
    result = {"arm": args.arm, "seed": args.seed, "steps": args.steps,
              "turns": args.turns,
              "wall_s": time.perf_counter() - started,
              "checkpoint": str(checkpoint), "selection": selected["selected"]}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    emit("FRONTIER_RL_DONE", result)


if __name__ == "__main__":
    main()
