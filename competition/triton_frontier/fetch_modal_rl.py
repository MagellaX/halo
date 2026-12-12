"""Download completed compiled-reward RL summaries and traces, excluding weights."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
VOLUME = "halo-frontier-cloud"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=("full", "audit", "proxy", "targeted"))
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--turns", type=int, default=1)
    args = parser.parse_args()
    remote = f"frontier-rl-modal-compiled2-{args.arm}-s{args.seed}-{args.steps}"
    if args.turns > 1:
        remote += f"-t{args.turns}"
    local = RESULTS / remote
    local.mkdir(parents=True, exist_ok=True)
    for filename in ("summary.json", "run_manifest.json", "trace.jsonl"):
        subprocess.run(["modal", "volume", "get", VOLUME, f"{remote}/{filename}",
                        str(local / filename), "--force"], check=True)
        sys.stdout.write(str(local / filename) + "\n")


if __name__ == "__main__":
    main()
