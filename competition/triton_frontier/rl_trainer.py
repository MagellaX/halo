"""Halo GRPO with strict Triton rewards and group-level CPU proxy audits."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from competition.audited_group_math import audit_corrected_advantage, group_advantage
from competition.kernel_eval.upstream.kernels import KernelEnvironment, extract_kernel_source
from competition.triton_frontier.proxy_feedback import format_proxy_feedback
from competition.triton_gate.interpreter_proxy import run_interpreter_proxy
from competition.triton_gate.verifier import CompiledReferenceError, run_triton_verifier, run_triton_verifier_many
from competition.triton_model_eval import SYSTEM_PROMPT
from halo.environments.episodes.episode_keys import COMPLETED_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory, task_prompt
from halo.environments.sandbox.factory import build_sandbox
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer

logger = logging.getLogger(__name__)
GROUP_SIZE = 4
AUDIT_PROBABILITY = 0.25
TARGET_ALL_PASS_PROBABILITY = 0.70
TARGET_OTHER_PROBABILITY = 0.10
COVERAGE_RISK_PROBABILITY = 0.60
COVERAGE_OTHER_PROBABILITY = 0.10
COVERAGE_TESTS = 3
STD_FLOOR = 0.01


def reward(verdict: dict, speed_cap: float = 4.0) -> float:
    """Score strict correctness and a speed ratio against the chosen baseline."""
    if not verdict.get("all_pass") or verdict.get("triton_launches", 0) <= 0:
        return 0.0
    speedup = verdict.get("geom_speedup")
    if not isinstance(speedup, (int, float)) or not math.isfinite(speedup):
        return 0.0
    return 0.25 + 0.75 * min(1.0, max(0.0, math.log(max(speedup, 1e-6)) / math.log(speed_cap)))


class TritonFrontierEnvironment(KernelEnvironment):
    """Defer all group rewards until the trainer has all four siblings."""

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict | None = None) -> Trajectory:
        case_dir = self._case_dir(context)
        expected = (case_dir / "prompt.txt").read_text(encoding="utf-8")
        if task_prompt(prompt) != expected:
            raise ValueError("Frontier prompt differs from the frozen task")
        trajectory = self._init_trajectory(
            prompt, context, system_prompt=SYSTEM_PROMPT,
            extra_info={"case_dir": str(case_dir)},
        )
        trajectory.info["request_begin"] = time.monotonic_ns()
        return trajectory

    def _grade_episode(self, trajectory: Trajectory, context: dict | None = None) -> EpisodeGrade:
        source = extract_kernel_source(trajectory.last_assistant_message().content)
        trajectory.info["kernel_source"] = source
        trajectory.info["kernel_source_sha256"] = hashlib.sha256(source.encode()).hexdigest()
        return EpisodeGrade(0.0)

    def _step_single(self, trajectory: Trajectory, action: str,
                     context: dict | None = None) -> StepOutcome:
        trajectory.info["request_end"] = time.monotonic_ns()
        if not self.run_fix or trajectory.num_turns >= self.max_turns:
            trajectory.info[COMPLETED_KEY] = True
            return StepOutcome(trajectory, 0.0, True, False, {})
        case_dir = Path(trajectory.info["case_dir"])
        source = extract_kernel_source(trajectory.last_assistant_message().content)
        probe = run_interpreter_proxy(
            self._sandbox, submissions=[source],
            task_py=(case_dir / "task.py").read_text(encoding="utf-8"),
            task_yml=(case_dir / "task.yml").read_text(encoding="utf-8"),
            reference_src=(case_dir / "reference.py").read_text(encoding="utf-8"),
            timeout=120.0,
        )
        result = probe["results"][0]
        trajectory.info.setdefault("kernel_proxy_turns", []).append({
            "turn": trajectory.num_turns,
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "source": source,
            "session_ok": probe["session_ok"],
            "passed": result["passed"],
            "error": result["error"],
            "wall_s": probe["wall_s"],
            "test": probe.get("test"),
        })
        trajectory.add_message(Message.user(format_proxy_feedback(probe)))
        return StepOutcome(trajectory, 0.0, False, False, {})


def audit_coin(seed: int, step: int, group_index: int, case: str,
               probability: float = AUDIT_PROBABILITY) -> bool:
    digest = hashlib.sha256(
        f"triton-frontier-audit-v1:{seed}:{step}:{group_index}:{case}".encode()
    ).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < probability


def _coverage_risk(source: str) -> bool:
    """Flag an unmasked reduction or recognizable subtraction of a row mean."""
    if "tl.sum" not in source:
        return False
    return "tl.where" not in source or (
        "tl.rsqrt" in source
        and bool(re.search(r"-=?\s*\(?(?:mean\w*\b|mu\b|center\b|tl\.sum\([^\n]*?\)\s*/)", source))
    )


def _check_coverage_session(rows: list[dict], elapsed: float) -> None:
    """Reject failed infrastructure without turning candidate syntax errors into outages."""
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise RuntimeError("Coverage verifier returned invalid session time")
    for row in rows:
        errors = " ".join(str(row.get(key, "")) for key in ("error", "test_errors", "session_stderr")).lower()
        if any(issue in errors for issue in (
            "out of memory", "memoryerror", "no space left", "no module named", "driver initialization failed",
            "cuda error:", "cuda driver", "no cuda gpus", "timed out", "timeout expired", "broken pipe",
        )):
            raise RuntimeError(f"Coverage verifier infrastructure failure: {errors[:500]}")


def _coverage_proxy(sandbox, directory: Path, task_py: str, unique: dict, hashes: list[str]) -> dict:
    stress_yml = (directory / "stress.yml").read_text(encoding="utf-8")
    (spec,) = yaml.safe_load(stress_yml)["tests"]
    probe = run_interpreter_proxy(
        sandbox, submissions=list(unique.values()), task_py=task_py, task_yml=stress_yml,
        reference_src=(directory / "stress_reference.py").read_text(encoding="utf-8"),
        timeout=120.0, detailed=True,
    )
    if probe["session_ok"] is not True or probe.get("test") != {**spec, "rows": 4}:
        raise RuntimeError("Coverage stress probe failed or used a different test")
    _check_coverage_session(probe["results"], probe["wall_s"])
    by_hash = dict(zip(unique, probe["results"], strict=True))
    for digest, row in by_hash.items():
        if type(row["passed"]) is not bool or (row["passed"] and (row["error"] or row["interpreted_launches"] <= 0)):
            raise RuntimeError("Invalid coverage stress verdict")
        row["risk"] = row["passed"] and _coverage_risk(unique[digest])
    return {**probe, "results": [by_hash[digest] for digest in hashes]}


def _coverage_full(sandbox, task_py: str, task_yml: str, reference: str,
                   unique: dict, hashes: list[str]) -> tuple[list[dict], float, float]:
    task = yaml.safe_load(task_yml)
    if len(task["tests"]) != COVERAGE_TESTS or task.get("benchmarks"):
        raise ValueError("Coverage requires three correctness tests and no benchmarks")
    started = time.perf_counter()
    rows, elapsed = run_triton_verifier_many(
        sandbox, submissions=list(unique.values()), task_py=task_py, task_yml=task_yml,
        reference_src=reference, timeout=120.0,
    )
    wall = time.perf_counter() - started
    _check_coverage_session(rows, elapsed)
    by_hash = dict(zip(unique, rows, strict=True))
    full = []
    for index, digest in enumerate(hashes):
        row = by_hash[digest]
        if (row["n_tests"] != COVERAGE_TESTS or not 0 <= row["n_pass"] <= COVERAGE_TESTS
                or row["all_pass"] is not (row["n_pass"] == COVERAGE_TESTS)
                or (row["all_pass"] and (row.get("error") or row.get("test_errors")))):
            raise RuntimeError("Incomplete or inconsistent coverage GPU verdict")
        # The legacy trace reader sums per-source time. Charge the shared session once.
        full.append({"reward": float(row["all_pass"] and row["triton_launches"] > 0), "verdict": row,
                     "verifier_s": elapsed if index == 0 else 0.0, "wall_s": wall if index == 0 else 0.0})
    return full, elapsed, wall


class TritonFrontierTrainer(DistributedAsyncEnvironmentalGRPOTrainer):
    """Install a proxy-corrected group advantage into Halo's token loss."""

    def __init__(self, *args, **kwargs):
        self.arm = os.environ.get("HALO_TRITON_ARM", "full")
        if self.arm not in {"full", "audit", "proxy", "targeted", "center", "uniform"}:
            raise ValueError("Unknown HALO_TRITON_ARM")
        self.reward_objective = os.environ.get("HALO_TRITON_REWARD_OBJECTIVE", "eager4")
        if self.arm in {"center", "uniform"} and (
            self.reward_objective != "coverage" or os.environ.get("HALO_TRITON_OVERLAP") != "1"
        ):
            raise ValueError("Allocation requires pipelined correctness checks")
        if self.reward_objective not in {"eager4", "compiled2", "coverage"}:
            raise ValueError("HALO_TRITON_REWARD_OBJECTIVE must be eager4, compiled2 or coverage")
        if self.reward_objective == "coverage" and self.arm == "targeted":
            raise ValueError("Coverage supports only full, proxy and audit")
        self.benchmark_baseline = "compiled" if self.reward_objective == "compiled2" else "eager"
        self.speed_cap = 2.0 if self.reward_objective == "compiled2" else 4.0
        super().__init__(*args, **kwargs)
        if self.args.scale_rewards != "group" or self.num_generations != GROUP_SIZE:
            raise ValueError("Triton audit requires four siblings and group-scaled rewards")
        if self.async_config.drop_degenerate_groups or not self.async_config.train_on_sampled_tokens:
            raise ValueError("Triton audit must preserve complete sampled groups")
        if self._prefetch_enabled or self.num_iterations != 1:
            raise ValueError("Triton audit needs fresh groups and one update per round")
        if self.async_config.loss_forward_importance_weights or self._isr_mask_config.any_mask_active:
            raise ValueError("Triton audit requires matched loss masks and importance weights")
        self.sandbox = build_sandbox("local", memory_limit_mb=32768)

    def _collect_and_score_rollouts(self, inputs):
        if not self.model.training or os.environ.get("HALO_TRITON_OVERLAP") != "1":
            return super()._collect_and_score_rollouts(inputs)
        from .failure_schedule import Waves  # noqa: PLC0415

        if self.reward_objective != "coverage" or self.accelerator.num_processes != 1:
            raise ValueError("Only single-rank coverage training supports waves")
        manager = self._rollout_manager
        self._waves = Waves(manager, self, _coverage_proxy, _coverage_full, audit_coin)
        self._rollout_manager = self._waves
        try:
            return super()._collect_and_score_rollouts(inputs)
        finally:
            self._rollout_manager = manager
            self._waves = None

    def _build_training_tensors(self, rollout_results, device, mode, num_padding, reasoning_tokens):
        if mode != "train":
            return super()._build_training_tensors(rollout_results, device, mode, num_padding, reasoning_tokens)
        if len(rollout_results) % GROUP_SIZE or not all(
            result.counts_toward_baseline and result.trajectory is not None for result in rollout_results
        ):
            raise ValueError("Triton audit requires complete valid groups")
        corrected_all = []
        traces = []
        coverage = self.reward_objective == "coverage"
        for group_index, start in enumerate(range(0, len(rollout_results), GROUP_SIZE)):
            siblings = rollout_results[start:start + GROUP_SIZE]
            infos = [result.trajectory.info for result in siblings]
            cases = {info["context"]["case"] for info in infos}
            if len(cases) != 1 or any(info["context"].get("split") != "train" for info in infos):
                raise ValueError("Triton audit mixed case or held-out data into a group")
            case = next(iter(cases))
            directory = Path(infos[0]["case_dir"])
            if any(Path(info["case_dir"]) != directory for info in infos):
                raise ValueError("Triton audit group points to multiple task directories")
            sources = [info["kernel_source"] for info in infos]
            hashes = [info["kernel_source_sha256"] for info in infos]
            unique = dict(zip(hashes, sources, strict=True))
            waves = getattr(self, "_waves", None)
            ready = waves.checks[group_index] if waves is not None else None
            if ready and (ready["step"] != self.state.global_step or ready["case"] != case
                          or ready["hashes"] != hashes):
                raise RuntimeError("Verifier pipeline misalignment")
            task_py = (directory / "task.py").read_text(encoding="utf-8")
            task_yml = (directory / "task.yml").read_text(encoding="utf-8")
            reference = (directory / "reference.py").read_text(encoding="utf-8")
            proxy = None
            full = []
            full_calls = 0
            full_batch_s = full_batch_wall_s = 0.0
            # A group of byte-identical programs has zero policy preference;
            # scoring it four times would train solely on benchmark noise.
            degenerate = len(unique) == 1
            if degenerate:
                point = np.zeros(GROUP_SIZE)
                corrected = point
                audited = False
                probability = 0.0
            else:
                if self.arm in {"audit", "proxy", "targeted", "center", "uniform"}:
                    if self.arm in {"center", "uniform"} and not ready:
                        raise RuntimeError("Expected scheduled verification")
                    if ready:
                        proxy = ready["cpu"]
                    elif coverage:
                        proxy = _coverage_proxy(self.sandbox, directory, task_py, unique, hashes)
                    else:
                        proxy = run_interpreter_proxy(
                            self.sandbox, submissions=sources, task_py=task_py,
                            task_yml=task_yml, reference_src=reference, timeout=120.0,
                        )
                    if ready:
                        probability = ready["probability"]
                    elif self.arm == "proxy":
                        probability = 0.0
                    elif coverage:
                        probability = (COVERAGE_RISK_PROBABILITY if any(row["risk"] for row in proxy["results"])
                                       else COVERAGE_OTHER_PROBABILITY)
                    elif not proxy["session_ok"]:
                        probability = 1.0
                    elif self.arm == "targeted":
                        probability = (TARGET_ALL_PASS_PROBABILITY if all(
                            item["passed"] for item in proxy["results"]
                        ) else TARGET_OTHER_PROBABILITY)
                    else:
                        probability = AUDIT_PROBABILITY
                    pass_reward = 1.0 if coverage else 0.25
                    q = np.asarray([pass_reward if item["passed"] else 0.0 for item in proxy["results"]]
                                   if proxy["session_ok"] else [0.0] * GROUP_SIZE)
                    point = group_advantage(q, STD_FLOOR)
                    audited = self.arm in {"audit", "targeted", "center", "uniform"} and (probability == 1.0 or audit_coin(
                        self.args.seed, self.state.global_step, group_index, case, probability
                    ))
                else:
                    probability = 1.0
                    point = np.zeros(GROUP_SIZE)
                    audited = True
                if ready and audited != ready["audited"]:
                    raise RuntimeError("Scheduled audit differs from training decision")
                if audited and ready:
                    full, full_batch_s, full_batch_wall_s = ready["gpu"]
                elif audited and coverage:
                    full, full_batch_s, full_batch_wall_s = _coverage_full(
                        self.sandbox, task_py, task_yml, reference, unique, hashes,
                    )
                elif audited:
                    by_hash = {}
                    for digest, source in unique.items():
                        started = time.perf_counter()
                        try:
                            verdict, verifier_s = run_triton_verifier(
                                self.sandbox, submission=source, task_py=task_py,
                                task_yml=task_yml, reference_src=reference,
                                timeout=240.0 if self.reward_objective == "compiled2" else 120.0,
                                benchmark_baseline=self.benchmark_baseline,
                            )
                        except CompiledReferenceError:
                            raise
                        except Exception as exc:
                            verdict, verifier_s = {"all_pass": False, "error": f"{type(exc).__name__}: {exc}"}, None
                        by_hash[digest] = {"reward": reward(verdict, self.speed_cap), "verdict": verdict,
                                           "verifier_s": verifier_s,
                                           "wall_s": time.perf_counter() - started}
                    full = [by_hash[digest] for digest in hashes]
                if audited:
                    full_calls = len(unique)
                    verified = group_advantage(
                        np.asarray([item["reward"] for item in full]), STD_FLOOR
                    )
                if self.arm == "full":
                    corrected = verified
                elif self.arm in {"audit", "targeted", "center", "uniform"}:
                    corrected = audit_corrected_advantage(
                        point, verified if audited else point, audited, probability
                    )
                else:
                    corrected = point
            provisional = [item["reward"] for item in full] if self.arm == "full" and not degenerate else (
                [float(value) for value in q] if self.arm != "full" and not degenerate
                else [0.0] * GROUP_SIZE
            )
            for result, value in zip(siblings, provisional, strict=True):
                result.total_reward = float(value)
                result.trajectory.total_reward = float(value)
            corrected_all.extend(map(float, corrected))
            traces.append({"case": case, "step": self.state.global_step,
                           "group": group_index, "arm": self.arm, "audited": audited,
                           "reward_objective": self.reward_objective,
                           "audit_probability": probability, "degenerate": degenerate,
                           "source_hashes": hashes, "sources": sources,
                           "revision_histories": [info.get("kernel_proxy_turns", [])
                                                  for info in infos],
                           "unique_sources": len(unique),
                           "proxy": proxy, "full": full, "full_calls": full_calls,
                           "corrected_advantage": list(map(float, corrected))})
            if ready:
                traces[-1]["pipeline"] = ready["timing"]
            if coverage:
                traces[-1].update(full_sessions=int(audited), full_batch_s=full_batch_s,
                                  full_batch_wall_s=full_batch_wall_s)
        batch = super()._build_training_tensors(rollout_results, device, mode, num_padding, reasoning_tokens)
        if self.async_config.train_on_sampled_tokens:
            counts = [sum(m.role == "assistant" and bool(m.token_ids)
                          for m in result.trajectory.messages)
                      for result in rollout_results]
            if any(count == 0 for count in counts):
                raise ValueError("A Triton rollout has no sampled assistant turn")
            corrected_rows = np.repeat(corrected_all, counts)
        else:
            corrected_rows = np.asarray(corrected_all)
        if batch["advantages"].ndim != 1 or batch["advantages"].shape[0] != len(corrected_rows):
            raise ValueError("Halo advantage rows do not match Triton rollout turns")
        adjusted = batch["advantages"].clone()
        adjusted[:len(corrected_rows)] = torch.tensor(
            corrected_rows, device=adjusted.device, dtype=adjusted.dtype
        )
        batch["advantages"] = adjusted
        logger.info("triton_frontier_step %s", json.dumps({
            "step": self.state.global_step, "arm": self.arm,
            "groups": [{key: value for key, value in item.items()
                        if key not in {"sources", "revision_histories"}}
                       for item in traces],
            "full_calls_made": sum(item["full_calls"] for item in traces),
            "identical_source_groups": sum(item["degenerate"] for item in traces),
        }, sort_keys=True))
        trace_path = os.environ.get("HALO_TRITON_TRACE")
        if trace_path:
            with Path(trace_path).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"step": self.state.global_step, "arm": self.arm,
                                         "groups": traces}, sort_keys=True) + "\n")
        return batch
