"""Run matched full-verifier and selective-audit Halo RL on Modal GPUs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
MODEL = "merged-frontier-frontier-sft-step20-1d0d93bf3712-step20-f317e83a21df"
SCREEN = "frontier-frontier-sft-step20-1d0d93bf3712-step20-t0p8-p0p95-screen-542fd61b8b2d"
COMPILED_SCREEN = "frontier-compiled-reward-screen-dedup.json"
FROZEN_RELEASE = "/workspace/frozen-release"
app = modal.App("halo-triton-frontier-paired-rl")
volume = modal.Volume.from_name("halo-frontier-cloud", version=2)
base_image = modal.Image.from_dockerfile(
    ROOT / "competition" / "triton_frontier" / "Dockerfile.modal-paired",
    context_dir=ROOT / "competition" / "triton_frontier",
).entrypoint([])
image = base_image.add_local_dir(
    str(ROOT / "competition"), "/workspace/competition",
    ignore=lambda path: (path.is_dir() and path.name in {"results", "__pycache__"})
    or (path.is_file() and path.suffix not in {".py", ".yaml", ".yml"}),
)
# Modal calls ignore with paths relative to competition. Only mount the two public selection files from results.
release = ROOT / "competition/triton_frontier/results/release-data-compiled2"
paired_code = base_image.add_local_dir(
    str(ROOT / "competition"), "/workspace/competition",
    ignore=lambda path: "results" in path.parts or path.suffix not in {".py", ".yaml", ".yml"},
)
paired_image = (paired_code.add_local_file(release / "manifest.json", FROZEN_RELEASE + "/manifest.json")
                .add_local_file(release / "selected_rl_prompts.jsonl", FROZEN_RELEASE + "/selected_rl_prompts.jsonl"))


def _selection_args(store: Path, objective: str) -> list[str]:
    if objective in {"coverage", "failure", "allocation"}:
        return ["--failure" if objective == "allocation" else "--" + objective]
    screen = store / SCREEN
    compiled = store / COMPILED_SCREEN
    summary = screen / "summary.json"
    if objective == "compiled2" and not all(p.is_file() for p in (summary, screen / "records.jsonl", compiled)):
        return ["--frozen-release", FROZEN_RELEASE]
    if not summary.is_file():
        raise FileNotFoundError(summary)
    args = ["--screen", str(screen)]
    if objective == "compiled2":
        args.extend(["--compiled-screen", str(compiled)])
    return args


def wait_for_server(server: subprocess.Popen, url: str) -> None:
    for attempt in range(40):
        if server.poll() is not None:
            raise RuntimeError(f"SGLang exited before health check: {server.returncode}")
        try:
            with urllib.request.urlopen(url + "/health", timeout=5):
                return
        except (OSError, urllib.error.URLError):
            if attempt == 39:
                raise RuntimeError("SGLang did not become healthy within 10 minutes") from None
            time.sleep(15)


@app.function(image=paired_code, cpu=4, memory=16384, timeout=600)
def smoke_revisions() -> dict:
    """Exercise the real CPU feedback and final-turn boundary in the cloud image."""
    import tempfile  # noqa: PLC0415

    from competition.triton_frontier.panel import build_panel  # noqa: PLC0415
    from competition.triton_frontier.rl_trainer import TritonFrontierEnvironment  # noqa: PLC0415
    from halo.environments.episodes.messages import Message  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp) / "panel"
        cases = build_panel(root)
        case = next(row for row in cases if row["split"] == "train")
        directory = root / case["case"]
        teacher = (directory / "teacher.py").read_text(encoding="utf-8")
        prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
        env = TritonFrontierEnvironment(cases_root=str(root), run_fix=True, max_turns=4)
        trajectory = env._reset_single(prompt, {"case": case["case"], "split": "train"})
        for turn in range(4):
            trajectory.add_message(Message.assistant(teacher, token_ids=[turn + 1]))
            outcome = env._step_single(trajectory, teacher)
            if outcome.done != (turn == 3):
                raise AssertionError(f"Wrong done state after turn {turn + 1}")
        rows = trajectory.info.get("kernel_proxy_turns", [])
        if len(rows) != 3 or any(not row["passed"] for row in rows):
            raise AssertionError(f"CPU feedback did not pass three teacher revisions: {rows}")
        env._grade_episode(trajectory)
        return {"case": case["case"], "turns": trajectory.num_turns,
                "feedback_checks": len(rows), "all_proxy_pass": True}


@app.function(image=paired_image, volumes={"/mnt/checkpoints": volume}, gpu="H200:2",
              cpu=12, memory=65536, timeout=8 * 3600)
def train_arm(arm: str, seed: int, source_sha: str, objective: str,
              steps: int, turns: int) -> dict:
    if objective == "allocation":
        if arm not in {"center", "uniform"} or turns != 1 or steps != 24:
            raise ValueError("Unregistered allocation run")
    elif (arm not in {"full", "audit", "proxy", "targeted"}
          or objective not in {"eager4", "compiled2", "coverage", "failure"}):
        raise ValueError(arm)
    store = Path("/mnt/checkpoints")
    model = store / MODEL
    online = objective in {"coverage", "failure", "allocation"}
    if not (model / "config.json").is_file():
        raise FileNotFoundError(model / "config.json")
    selection = _selection_args(store, objective)
    slug = (f"frontier-rl-modal-{arm}-s{seed}-60" if objective == "eager4" and steps == 60 else
            f"frontier-rl-modal-{objective}-{arm}-s{seed}-{steps}")
    if turns > 1:
        slug += f"-t{turns}"
    output = store / slug
    if output.exists():
        raise FileExistsError(output)
    url = "http://127.0.0.1:30000"
    common_env = {"NCCL_CUMEM_ENABLE": "1", "NCCL_NET": "Socket",
                  "NCCL_IB_DISABLE": "1", "NCCL_SOCKET_IFNAME": "lo"}
    server_env = os.environ.copy()
    server_env.update(common_env)
    server_env["CUDA_VISIBLE_DEVICES"] = "0"
    trainer_env = os.environ.copy()
    trainer_env.update(common_env)
    trainer_env["CUDA_VISIBLE_DEVICES"] = "1"
    trainer_env["HALO_ROLLOUT_SERVER_URL"] = url
    trainer_env["HALO_TRITON_COMMIT"] = source_sha
    server_command = [
        "/opt/sglang/bin/python", "-m", "sglang.launch_server",
        "--model-path", str(model), "--host", "127.0.0.1", "--port", "30000",
        "--tp-size", "1", "--mem-fraction-static", "0.7",
        "--tool-call-parser", "auto", "--moe-runner-backend", "triton",
    ]
    if online:
        server_command.extend(["--random-seed", str(seed)])
    server_log = store / f"{slug}-server.log"
    started = time.perf_counter()
    with server_log.open("w", encoding="utf-8") as log:
        server = subprocess.Popen(server_command, stdout=log, stderr=subprocess.STDOUT,
                                  env=server_env, cwd="/workspace")
        try:
            wait_for_server(server, url)
            sys.stdout.write("MODAL_PAIRED_SERVER_HEALTHY " + json.dumps({
                "arm": arm, "server_gpu": "0", "trainer_gpu": "1",
                "output": str(output)}) + "\n")
            sys.stdout.flush()
            command = [
                "/usr/bin/python", "-m", "competition.triton_frontier.run_rl_cloud",
                "--arm", arm, "--model", str(model),
                *selection,
                "--output", str(output), "--seed", str(seed), "--steps", str(steps),
                "--turns", str(turns), "--save-every", "12" if objective == "allocation" else str(steps) if online else "10",
            ]
            subprocess.run(command, env=trainer_env, cwd="/workspace", check=True,
                           timeout=7 * 3600 + 60)
            result = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            result["modal_wall_s"] = time.perf_counter() - started
            return result
        finally:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=10)
            volume.commit()


@app.local_entrypoint()
def main(seed: int = 731, objective: str = "eager4", steps: int = 60,
         turns: int = 1, arms: str = "full,audit", smoke_only: bool = False) -> None:
    if smoke_only:
        sys.stdout.write("FRONTIER_LONG_SMOKE " + json.dumps(smoke_revisions.remote()) + "\n")
        return
    selected = tuple(arms.split(","))
    if seed < 0 or not 20 <= steps <= 120 or not 1 <= turns <= 8 or objective not in {"eager4", "compiled2"}:
        raise ValueError(seed)
    if not selected or len(selected) != len(set(selected)) or any(
        arm not in {"full", "audit", "proxy", "targeted"} for arm in selected
    ):
        raise ValueError(arms)
    source_sha = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                         cwd=ROOT, text=True).strip()
    calls = {arm: train_arm.spawn(arm, seed, source_sha, objective, steps, turns) for arm in selected}
    errors = []
    for arm, call in calls.items():
        try:
            sys.stdout.write("MODAL_PAIRED_RL_DONE " + json.dumps(call.get(), sort_keys=True) + "\n")
        except Exception as exc:
            errors.append(f"{arm}: {exc!r}")
    if errors:
        raise RuntimeError("; ".join(errors))
