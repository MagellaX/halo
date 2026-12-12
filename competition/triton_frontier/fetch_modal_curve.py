"""Download the completed strict-GPU horizon curve without model weights."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("fresh", "novel"), required=True)
    parser.add_argument("--arm", choices=("base", "full", "audit"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--turns", type=int, default=6)
    args = parser.parse_args()
    remote = (f"frontier-curve-{args.panel}-modal-compiled2-{args.arm}"
              f"-s{args.seed}-{args.steps}-t{args.turns}")
    local = RESULTS / remote
    local.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    for name in ("summary.json", "turn1.jsonl", "turn3.jsonl", "turn6.jsonl"):
        subprocess.run(["modal", "volume", "get", "halo-frontier-cloud", f"{remote}/{name}",
                        str(local / name), "--force"], check=True, env=env)
        sys.stdout.write(str(local / name) + "\n")


if __name__ == "__main__":
    main()
