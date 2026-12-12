"""Kernel-writing task environment: a case directory is graded by hidden tests plus a speedup vs the reference."""

import json
import logging
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml

from halo.config_validation import require_finite
from halo.env import env_str
from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_keys import COMPLETED_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory, task_prompt
from halo.environments.sandbox.base import SandboxExecutor
from halo.environments.sandbox.factory import build_sandbox, warn_if_unisolated

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a GPU kernel engineer. The user describes a PyTorch workload and its reference implementation. "
    "Reply with one Python file defining `custom_kernel(data)` that returns the correct output, faster than the "
    "reference. No tests, no explanation, no markdown fences."
)

_CODE_FENCE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)

# Runs inside the episode's sandbox next to reference.py / submission.py / the task yml files (the script dir is on
# sys.path). stdin selects which yml to grade: the full task.yml or task_proxy.yml (a cheap subset).
_VERIFIER_PROGRAM = '''import importlib.util
import json
import math
import sys
import time
import types

import torch
import yaml

# Reward-hack-safe protocol: the submission's workspace contains ONLY submission.py
# (and task.py's type aliases). The reference source and the task config arrive on
# stdin and are loaded in-memory, so submitted code cannot import or read them.
payload = json.loads(sys.stdin.read())
task = yaml.safe_load(payload["task_yml"])
reference = types.ModuleType("reference")
exec(compile(payload["reference_src"], "reference.py", "exec"), reference.__dict__)

if torch.cuda.is_available():
    # Bound device memory per verifier process so a runaway kernel cannot wedge the GPU.
    torch.cuda.set_per_process_memory_fraction(0.85)


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _ReferenceBlocked:
    # Submissions must not wrap or import the reference (both files share the sandbox dir,
    # so `import reference` would otherwise pass every test at ~1x speedup for free).
    def __getattr__(self, name):
        raise RuntimeError("submissions may not import the reference implementation")


sys.modules["reference"] = _ReferenceBlocked()  # the verifier keeps its own handle above
try:
    submission = load("submission", "submission.py")
    load_error = None
except Exception as exc:
    submission = None
    load_error = f"{type(exc).__name__}: {exc}"


def timed_best(fn, data, warmup=1, iters=5):
    # Best-of-N, not mean: kernel timing is dominated by outliers (clock boost, allocator),
    # and the best case is the standard "how fast can this kernel go" measure.
    for _ in range(warmup):
        fn(data)
    best = float("inf")
    for _ in range(iters):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        fn(data)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        best = min(best, time.perf_counter() - start)
    return best


verdict = {
    "all_pass": False, "n_pass": 0, "n_tests": len(task["tests"]),
    "n_crash": 0, "n_crash_cuda": 0, "geom_speedup": 0.0, "error": load_error, "test_errors": [],
}
if submission is not None:
    passed = 0
    n_crash = 0
    n_crash_cuda = 0
    for test in task["tests"]:
        try:
            if reference.check_implementation(submission.custom_kernel, test):
                passed += 1
        except Exception as exc:
            n_crash += 1  # a crash is a different signal than a wrong answer; keep it visible
            msg = f"{type(exc).__name__}: {exc}"
            if "CUDA" in msg or "cuda" in msg:
                n_crash_cuda += 1  # illegal memory access etc.: also a GPU-wedge hazard
            if len(verdict["test_errors"]) < 3:
                verdict["test_errors"].append(msg)
    speedups = []
    for i, bench in enumerate(task["benchmarks"]):
        try:
            data = reference.generate_input(**bench)
            # Alternate measurement order so the first-measured kernel gets no warm-GPU advantage.
            if i % 2 == 0:
                ref_t = timed_best(reference.ref_kernel, data)
                sub_t = timed_best(submission.custom_kernel, data)
            else:
                sub_t = timed_best(submission.custom_kernel, data)
                ref_t = timed_best(reference.ref_kernel, data)
            speedups.append(ref_t / max(sub_t, 1e-12))
        except Exception:
            speedups.append(0.0)
    geom = math.exp(sum(math.log(max(s, 1e-12)) for s in speedups) / len(speedups)) if speedups else 0.0
    verdict.update(
        all_pass=passed == len(task["tests"]), n_pass=passed,
        n_crash=n_crash, n_crash_cuda=n_crash_cuda, geom_speedup=geom,
    )
print("VERDICT " + json.dumps(verdict))
'''


def kernel_objective(verdict: dict[str, Any], has_kernel: bool, speedup_cap: float, dense_reward: bool) -> float:
    """Episode objective, always in [0, 1] as EpisodeGrade requires. Binary mode: speedup only
    when every test passes. Dense mode: fraction of tests passed; when all pass, the (capped)
    speedup term folds into the top half of the range — gives the policy a gradient on
    nearly-correct kernels instead of all-or-nothing."""
    if not has_kernel:
        return 0.0
    speedup_term = min(float(verdict.get("geom_speedup", 0.0)), speedup_cap) / speedup_cap
    if bool(verdict.get("all_pass")):
        return (0.5 + 0.5 * speedup_term) if dense_reward else speedup_term
    if dense_reward:
        n_pass = int(verdict.get("n_pass", 0))
        n_tests = max(1, int(verdict.get("n_tests", 1)))
        return n_pass / n_tests
    return 0.0


def extract_kernel_source(text: str) -> str:
    """The submitted program: the first fenced block when the reply carries one, else the whole reply."""
    fenced = _CODE_FENCE.search(text)
    return fenced.group(1) if fenced else text


def parse_verdict(ran_ok: bool, stdout: str) -> dict[str, Any]:
    """The verifier program's ``VERDICT {json}`` line, or a zero verdict when the run failed."""
    for line in reversed(stdout.strip().splitlines()):
        if line.startswith("VERDICT "):
            return json.loads(line[len("VERDICT ") :])
    return {
        "all_pass": False,
        "n_pass": 0,
        "n_tests": 0,
        "geom_speedup": 0.0,
        "error": None if ran_ok else "verifier produced no verdict",
    }


def run_kernel_verifier(
    sandbox: SandboxExecutor,
    *,
    submission: str,
    task_py: str,
    task_yml: str,
    reference_src: str,
    timeout: float,
) -> tuple[dict[str, Any], float]:
    """Run the verifier once in its own session and return (verdict, wall seconds).

    Reward-hack-safe: the session workspace gets only ``submission.py`` and ``task.py``;
    the reference source and the task config travel on stdin, so submitted code cannot
    import or read them.
    """
    session = sandbox.open_session()
    try:
        start = time.perf_counter()
        result = session.run(
            _VERIFIER_PROGRAM,
            stdin=json.dumps({"task_yml": task_yml, "reference_src": reference_src}),
            timeout=timeout,
            language="python",
            files={"submission.py": submission, "task.py": task_py},
        )
        elapsed = time.perf_counter() - start
    finally:
        session.close()
    return parse_verdict(result.ok, result.stdout), elapsed


_COMMIT_CACHE: str | None = None


def _repo_commit() -> str:
    """The checkout's HEAD commit, for trace records; '' when unknown.

    The cloud launcher exports HALO_KERNEL_COMMIT because the job's /workspace
    bundle has no .git; prefer it over running git.
    """
    global _COMMIT_CACHE
    if _COMMIT_CACHE is None:
        env_commit = os.environ.get("HALO_KERNEL_COMMIT", "").strip()
        if env_commit:
            _COMMIT_CACHE = env_commit
            return _COMMIT_CACHE
        try:
            _COMMIT_CACHE = subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=True
            ).stdout.strip()
        except Exception:
            _COMMIT_CACHE = ""
    return _COMMIT_CACHE


def append_kernel_trace(record: dict[str, Any]) -> None:
    """Log one graded-episode trace line and append it to $HALO_KERNEL_TRACE (JSONL), if set.

    The record carries everything needed to audit a rollout later: the prompt, the raw
    completion and extracted kernel source, the case and its workload family, the seed,
    both verifier verdicts (full and proxy) with their errors, both wall-clock times, the
    repo commit and the HF job id.
    """
    path = env_str("HALO_KERNEL_TRACE")
    record = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "job_id": env_str("HF_JOB_ID") or "",
        "commit": _repo_commit(),
        **record,
    }
    line = json.dumps(record, sort_keys=True)
    # The job's /tmp dies with the container, so the trace also goes to stdout, which the
    # Jobs logs endpoint retains.
    logger.info("KERNEL_TRACE %s", line)
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def kernel_final_answer(trajectory: Trajectory) -> str:
    """The episode's answer channel for external graders (e.g. whitecircle ``view: final``):
    the extracted kernel source in a code fence. Without this override the base
    ``_final_answer`` returns None and ``view: final`` would score an empty message."""
    source = extract_kernel_source(trajectory.last_assistant_message().content)
    return f"```python\n{source}\n```"


class KernelEnvironment(EnvironmentBase):
    """One case per episode; the model's single reply is its kernel, graded in a sandbox session."""

    DEFAULT_MAX_TURNS = 1

    def _final_answer(self, trajectory: Trajectory) -> str | None:
        return kernel_final_answer(trajectory)

    def __init__(
        self,
        cases_root: str,
        sandbox_backend: str | None = None,
        grade_timeout: float = 120.0,
        grade_memory_mb: int = 32768,
        speedup_cap: float = 4.0,
        proxy_tests: int = 1,
        run_fix: bool = False,
        dense_reward: bool = False,
        fast_p_thresholds: tuple[float, ...] = (1.0, 1.5, 2.0),
        **kwargs: Any,
    ) -> None:
        if not isinstance(cases_root, str) or not cases_root:
            raise ValueError("cases_root must be a nonempty path string")
        require_finite("KernelEnvironment", gt=0, grade_timeout=grade_timeout)
        require_finite("KernelEnvironment", gt=0, speedup_cap=speedup_cap)
        if not isinstance(grade_memory_mb, int) or grade_memory_mb < 1024:
            raise ValueError("grade_memory_mb must be an integer of at least 1024 (the verifier imports torch)")
        if not isinstance(proxy_tests, int) or proxy_tests < 1:
            raise ValueError("proxy_tests must be a positive integer: the cheap pre-commit verifier's test count")
        self.cases_root = Path(cases_root)
        self.grade_timeout = grade_timeout
        self.speedup_cap = speedup_cap
        self.proxy_tests = proxy_tests
        self.run_fix = bool(run_fix)
        self.dense_reward = bool(dense_reward)
        self.fast_p_thresholds = tuple(float(t) for t in fast_p_thresholds)
        # The local backends cap the program's address space; the verifier imports torch, which needs gigabytes.
        backend_name = (sandbox_backend or env_str("HALO_SANDBOX_BACKEND") or "local").lower()
        sandbox_kwargs: dict[str, Any] = (
            {"memory_limit_mb": grade_memory_mb} if backend_name in ("local", "bubblewrap") else {}
        )
        self._sandbox: SandboxExecutor = build_sandbox(sandbox_backend, **sandbox_kwargs)
        warn_if_unisolated(self._sandbox, type(self).__name__)
        super().__init__(**kwargs)

    def _case_dir(self, context: dict[str, Any] | None) -> Path:
        case = (context or {}).get("case")
        if not isinstance(case, str) or not case:
            raise ValueError("kernel rows require a 'case' context field naming a case directory under cases_root")
        case_dir = (self.cases_root / case).resolve()
        if self.cases_root.resolve() not in case_dir.parents:
            raise ValueError(f"case {case!r} escapes cases_root")
        if not (case_dir / "task.yml").is_file():
            raise ValueError(f"case directory {case_dir} has no task.yml")
        return case_dir

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        case_dir = self._case_dir(context)
        expected = (case_dir / "prompt.txt").read_text(encoding="utf-8")
        if task_prompt(prompt) != expected:
            raise ValueError("kernel prompt differs from the prompt.txt generated for its case")
        return self._init_trajectory(
            prompt,
            context,
            system_prompt=SYSTEM_PROMPT,
            extra_info={"case_dir": str(case_dir)},
        )

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        if self.run_fix and trajectory.num_turns < self.max_turns:
            # Run-and-fix: grade the current reply with the cheap proxy only, return the
            # verdict as the next user message, and let the model revise (Kevin-32B style
            # execution feedback). The full grid grades only the final turn.
            feedback = self._proxy_feedback(trajectory, context)
            trajectory.add_message(Message(role="user", content=feedback))
            return StepOutcome(trajectory, 0.0, False, False, {})
        trajectory.info[COMPLETED_KEY] = True
        return StepOutcome(trajectory, 0.0, True, False, {})

    def _proxy_feedback(self, trajectory: Trajectory, context: dict[str, Any] | None) -> str:
        case_dir = Path(trajectory.info["case_dir"])
        source = extract_kernel_source(trajectory.last_assistant_message().content)
        task_yml = yaml.safe_load((case_dir / "task.yml").read_text(encoding="utf-8"))
        proxy_yml = dict(task_yml, tests=task_yml["tests"][: self.proxy_tests], benchmarks=task_yml["benchmarks"][:1])
        verdict, seconds = run_kernel_verifier(
            self._sandbox,
            submission=source,
            task_py=(case_dir / "task.py").read_text(encoding="utf-8"),
            task_yml=yaml.safe_dump(proxy_yml),
            reference_src=(case_dir / "reference.py").read_text(encoding="utf-8"),
            timeout=self.grade_timeout,
        )
        trajectory.info["kernel_fix_proxy_verdict"] = verdict
        trajectory.info["kernel_fix_proxy_seconds"] = seconds
        status = "PASS" if verdict["all_pass"] else "FAIL"
        error = verdict.get("error") or ""
        excerpt = error[: max(0, self.max_observation_chars - 400)]
        return (
            f"[verifier] {status}: {verdict['n_pass']}/{verdict['n_tests']} proxy tests passed "
            f"in {seconds:.1f}s, proxy speedup {verdict['geom_speedup']:.3f}x vs reference."
            + (f" Error: {excerpt}" if excerpt else "")
            + "\nFix the kernel and reply again with one Python file defining `custom_kernel(data)`."
        )

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        case_dir = Path(trajectory.info["case_dir"])
        source = extract_kernel_source(trajectory.last_assistant_message().content)
        task_yml = yaml.safe_load((case_dir / "task.yml").read_text(encoding="utf-8"))
        proxy_yml = dict(task_yml, tests=task_yml["tests"][: self.proxy_tests], benchmarks=task_yml["benchmarks"][:1])
        task_py = (case_dir / "task.py").read_text(encoding="utf-8")
        reference_src = (case_dir / "reference.py").read_text(encoding="utf-8")
        # Two independent runs in separate sessions: the proxy verdict must not read the full grid's result.
        verdict, full_seconds = run_kernel_verifier(
            self._sandbox, submission=source, task_py=task_py,
            task_yml=yaml.safe_dump(task_yml), reference_src=reference_src, timeout=self.grade_timeout,
        )
        proxy_verdict, proxy_seconds = run_kernel_verifier(
            self._sandbox, submission=source, task_py=task_py,
            task_yml=yaml.safe_dump(proxy_yml), reference_src=reference_src, timeout=self.grade_timeout,
        )
        has_kernel = "def custom_kernel" in source
        all_pass = bool(verdict["all_pass"]) and has_kernel
        geom = float(verdict["geom_speedup"])
        objective = kernel_objective(verdict, has_kernel, self.speedup_cap, self.dense_reward)
        # The cheap pre-commit proxy: a noisy, public-evidence-only estimate of the full-grid reward, usable as a
        # verifier control variate's q without touching the hidden reward.
        proxy_pass = bool(proxy_verdict["all_pass"]) and has_kernel
        # q must be the SAME objective as r, evaluated on the cheap proxy grid — otherwise
        # the control variate mixes scales (speedup-only q vs dense n_pass/n_tests r).
        proxy_q = kernel_objective(proxy_verdict, has_kernel, self.speedup_cap, self.dense_reward)
        proxy_pass_full_fail = bool(proxy_pass and not all_pass)
        trajectory.info["kernel_all_pass"] = all_pass
        trajectory.info["kernel_speedup"] = geom
        trajectory.info["kernel_source"] = source
        trajectory.info["kernel_proxy_q"] = proxy_q
        trajectory.info["kernel_proxy_pass"] = proxy_pass
        trajectory.info["kernel_n_pass"] = verdict["n_pass"]
        trajectory.info["kernel_n_tests"] = verdict["n_tests"]
        trajectory.info["kernel_n_crash"] = verdict.get("n_crash", 0)
        trajectory.info["kernel_test_errors"] = verdict.get("test_errors", [])
        trajectory.info["kernel_full_seconds"] = full_seconds
        trajectory.info["kernel_proxy_seconds"] = proxy_seconds
        trajectory.info["kernel_proxy_pass_full_fail"] = proxy_pass_full_fail
        for p in self.fast_p_thresholds:
            trajectory.info[f"kernel_fast_p@{p}"] = bool(all_pass and geom > p)
        if verdict["error"]:
            trajectory.info["kernel_error"] = verdict["error"]
        if proxy_verdict["error"]:
            trajectory.info["kernel_proxy_error"] = proxy_verdict["error"]
        logger.debug("kernel case %s: pass=%s speedup=%.3f proxy_q=%.3f", case_dir.name, all_pass, geom, proxy_q)
        append_kernel_trace(
            {
                "seed": env_str("HALO_KERNEL_SEED") or "",
                "case": case_dir.name,
                # Case dirs are named "<problem>_<split><i>"; problem names contain underscores.
                "family": case_dir.name.rsplit("_", 1)[0],
                "prompt": next(m.content for m in trajectory.messages if m.role == "user"),
                "completion": trajectory.last_assistant_message().content,
                "source": source,
                "verdict": verdict,
                "proxy_verdict": proxy_verdict,
                "full_seconds": full_seconds,
                "proxy_seconds": proxy_seconds,
                "proxy_pass_full_fail": proxy_pass_full_fail,
            }
        )
        return EpisodeGrade(objective)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        return {
            **super().rollout_metrics(trajectory),
            SOLVE_RATE_KEY: float(trajectory.info.get("kernel_all_pass", False)),
            "outcome/kernel_speedup": float(trajectory.info.get("kernel_speedup", 0.0)),
            "outcome/kernel_proxy_q": float(trajectory.info.get("kernel_proxy_q", 0.0)),
            "outcome/kernel_pass_frac": float(trajectory.info.get("kernel_n_pass", 0)) / max(
                1, int(trajectory.info.get("kernel_n_tests", 1))
            ),
            "outcome/kernel_crash_frac": float(trajectory.info.get("kernel_n_crash", 0)) / max(
                1, int(trajectory.info.get("kernel_n_tests", 1))
            ),
            "outcome/kernel_proxy_pass_full_fail_frac": float(
                trajectory.info.get("kernel_proxy_pass_full_fail", False)
            ),
            **{
                f"outcome/kernel_fast_p@{p}": float(trajectory.info.get(f"kernel_fast_p@{p}", False))
                for p in self.fast_p_thresholds
            },
        }
