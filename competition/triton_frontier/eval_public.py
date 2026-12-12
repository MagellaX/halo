"""One-command, token-free evaluation of a public kernel model on Halo GPUs."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

from huggingface_hub import snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Public Hugging Face model ID or local checkpoint directory")
    parser.add_argument("--revision", help="Optional pinned public model revision")
    parser.add_argument("--panel", choices=("fresh", "novel", "stress", "contrast"), default="fresh")
    parser.add_argument("--panel-seed", type=int, help="Required only for the contrast panel")
    parser.add_argument("--turns", type=int, choices=range(1, 9), default=6)
    parser.add_argument("--benchmark-baseline", choices=("eager", "compiled"), default="compiled")
    parser.add_argument("--output", type=Path,
                        help="New directory outside the repository; defaults to a unique temporary path")
    args = parser.parse_args()
    if (args.panel == "contrast") != (args.panel_seed is not None):
        parser.error("Supply --panel-seed only and always for the contrast panel")
    if args.panel == "contrast" and (args.turns != 1 or args.benchmark_baseline != "compiled"
                                     or not 0 <= args.panel_seed < 2**31):
        parser.error("Contrasts require --turns 1, compiled baseline and a nonnegative 31-bit panel seed")
    repo = Path(__file__).resolve().parents[2]
    output = (args.output or Path(tempfile.gettempdir()) / f"halo-kernel-eval-{uuid4().hex}").resolve()
    if output == repo or repo in output.parents:
        parser.error("Evaluation outputs must be outside the repository")
    if output.exists():
        parser.error("Evaluation output directory already exists")
    local = Path(args.model)
    if local.is_dir():
        if args.revision:
            parser.error("A revision cannot be used with a local checkpoint")
        model = local.resolve()
    else:
        model = Path(snapshot_download(repo_id=args.model, revision=args.revision, token=False))
    if not (model / "config.json").is_file():
        raise FileNotFoundError("Model has no config.json")
    subprocess.run(
        [sys.executable, "-m", "competition.triton_frontier.eval_checkpoint",
         "--base", str(model), "--output", str(output), "--panel", args.panel,
         "--temperature", "0.8", "--top-p", "0.95", "--turns", str(args.turns),
         "--benchmark-baseline", args.benchmark_baseline,
         *(["--panel-seed", str(args.panel_seed)] if args.panel == "contrast" else [])],
        cwd=repo, check=True,
    )
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    seeds = summary["results"]["base"]["per_seed"]
    metric = {}
    if args.panel == "contrast":
        counts = summary["results"]["base"]["contrast"]["total"]
        if counts["draw_pairs"] != 48:
            raise ValueError("Incomplete contrast evaluation")
        metric = {"changed_fast_fraction": counts["changed_fast"] / counts["draw_pairs"]}
    sys.stdout.write("HALO_KERNEL_EVAL " + json.dumps({
        **metric,
        "model": args.model, "revision": args.revision, "panel": args.panel,
        "panel_sha256": summary["panel_sha256"], "panel_seed": args.panel_seed,
        "contrast": summary["results"]["base"].get("contrast"),
        "turns": args.turns, "benchmark_baseline": args.benchmark_baseline,
        "seeds": [731, 732, 733], "cases": summary["results"]["base"]["cases"],
        "correct": sum(item["correct"] for item in seeds.values()),
        "correct_and_faster_105": sum(item["fast_105"] for item in seeds.values()),
        "output": str(output),
    }, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
