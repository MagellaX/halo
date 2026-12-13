"""Run the seed-731 recipe on a Linux host with Halo's two public 1.3.0 images."""

from __future__ import annotations

import argparse
import shlex
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[3]
TRAINER = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
SERVER = "public.ecr.aws/whitecircle/halo:sglang-0.5.22-1.3.0"
URL = "http://127.0.0.1:30000"
NCCL = ("--env", "NCCL_CUMEM_ENABLE=1", "--env", "NCCL_NET=Socket",
        "--env", "NCCL_IB_DISABLE=1", "--env", "NCCL_SOCKET_IFNAME=lo")


def build_commands(scratch: Path, name: str, commit: str | None) -> dict[str, list[str]]:
    """Use the image's Halo code and scripts. Only the competition package comes from this checkout."""
    inputs = scratch / "kernel-inputs"
    release = str(inputs / "release-data-compiled2")
    out = scratch / "kernel-warm-731"
    warm = str(out / "frontier/merged")
    rl = str(out / "rl-audit")
    merged = str(out / "rl-merged")
    shell = ["whitehalo", "shell", "--engine", "docker", "--auto-pull", "--repo", "image",
             "--scratch", str(scratch), "--env-file", "none", "--aws", "none", "--no-sys-ptrace"]
    trainer = [*shell, "--image", TRAINER, "--mount", f"{ROOT / 'competition'}:/workspace/competition:ro"]
    gpu0 = [*trainer, "--no-network-host", "--env", "CUDA_VISIBLE_DEVICES=0", "--", "python", "-m"]
    return {
        "fetch": [*gpu0, "competition.triton_frontier.release.fetch_inputs", "--output", str(inputs)],
        "sft": [*gpu0, "competition.triton_frontier.release.rebuild_warm",
                "--frozen-release", release, "--output", str(out)],
        "server": [*shell, "--image", SERVER, "--name", name, *NCCL, "--env", "CUDA_VISIBLE_DEVICES=0",
                   "--", "/opt/sglang/bin/python", "-m", "sglang.launch_server", "--model-path", warm,
                   "--host", "127.0.0.1", "--port", "30000", "--tp-size", "1",
                   "--mem-fraction-static", "0.7", "--tool-call-parser", "auto", "--moe-runner-backend", "triton"],
        "rl": [*trainer, *NCCL, "--env", "CUDA_VISIBLE_DEVICES=1", "--env", f"HALO_ROLLOUT_SERVER_URL={URL}",
               *(["--env", f"HALO_TRITON_COMMIT={commit}"] if commit else []),
               "--", "python", "-m", "competition.triton_frontier.run_rl_cloud", "--model", warm,
               "--frozen-release", release, "--output", rl, "--arm", "audit", "--seed", "731",
               "--steps", "60", "--turns", "1", "--save-every", "10"],
        "merge": [*gpu0, "competition.triton_frontier.release.stock_merge", "--warm", warm,
                  "--run", rl, "--output", merged],
        "eval": [*gpu0, "competition.triton_frontier.eval_public", "--model", merged,
                 "--panel", "contrast", "--panel-seed", "638973155", "--turns", "1",
                 "--benchmark-baseline", "compiled", "--output", str(out / "contrast")],
    }


def run_pair(commands: dict[str, list[str]], scratch: Path, name: str) -> None:
    """Start the server before the trainer, and stop this run's server on success or failure."""
    for port in (30000, 51217, 29500):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))
    log = scratch / f"{name}.log"
    sys.stderr.write(f"SGLang log: {log}\n")
    with log.open("xb") as stream:
        server = subprocess.Popen(commands["server"], cwd=scratch, stdout=stream, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 900
            health = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            while server.poll() is None:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"SGLang startup timed out. See {log}")
                try:
                    with health.open(URL + "/health", timeout=5):
                        break
                except OSError:
                    time.sleep(5)
            else:
                raise RuntimeError(f"SGLang exited with {server.returncode}. See {log}")
            subprocess.run(commands["rl"], cwd=scratch, check=True)
        finally:
            if server.poll() is None:
                subprocess.run(["docker", "stop", name], cwd=scratch, check=False, timeout=60)
                server.wait(timeout=60)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", required=True, type=Path, help="Existing dedicated host directory outside the repo")
    parser.add_argument("--stage", choices=("all", "sft", "rl", "merge", "eval"), default="all",
                        help="all runs SFT, RL and the final merge. Evaluation is separate.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without launching containers")
    args = parser.parse_args()
    scratch = args.scratch.expanduser().resolve()
    if not scratch.is_dir() or scratch.is_relative_to(ROOT) or ROOT.is_relative_to(scratch):
        parser.error("Choose a dedicated scratch directory separate from this checkout")
    if not args.dry_run and (Path("/.dockerenv").exists() or Path("/run/.containerenv").exists()):
        parser.error("Run this command on the Linux Docker host, outside a container")
    commit = None
    if (ROOT / ".git").exists():
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    name = f"kernel-sglang-{uuid4().hex}"
    commands = build_commands(scratch, name, commit)
    stages = {"all": ("fetch", "sft", "rl", "merge"), "sft": ("fetch", "sft")}.get(args.stage, (args.stage,))
    # With --repo image whitehalo also mounts cwd. Use scratch so the checkout stays read-only.
    if args.dry_run:
        sys.stdout.write(shlex.join(["cd", str(scratch)]) + "\n")
    for stage in stages:
        if args.dry_run:
            if stage == "rl":
                sys.stdout.write(shlex.join(commands["server"]) + " &\n")
            sys.stdout.write(shlex.join(commands[stage]) + "\n")
            if stage == "rl":
                sys.stdout.write(f"docker stop {name}\n")
        elif stage == "rl":
            run_pair(commands, scratch, name)
        else:
            subprocess.run(commands[stage], cwd=scratch, check=True)


if __name__ == "__main__":
    main()
