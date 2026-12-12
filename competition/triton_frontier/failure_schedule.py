"""Two same-version rollout waves. Launch the first verifier before collecting wave two."""
from __future__ import annotations

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def probability(arm, sources):
    if len(set(sources)) == 1 or arm == "proxy":
        return 0.0
    if arm == "full":
        return 1.0
    if arm == "uniform":
        return 0.40
    if arm == "center":
        if any("tl.sum" in s and "tl.rsqrt" in s for s in sources):
            return 0.80
        if any("tl.sum" in s and "tl.exp" in s and "tl.where" not in s for s in sources):
            return 0.18
        return 0.10
    if arm != "audit":
        raise ValueError("Invalid arm")
    # Source-only routing permits concurrent CPU and GPU checks. No outcomes enter the coin.
    if any("tl.sum" in s and "tl.exp" in s and "tl.where" not in s for s in sources):
        return 0.50
    if any("tl.sum" in s and "tl.rsqrt" in s for s in sources):
        return 0.25
    return 0.10


def _timed(fn, *args):
    begin = time.monotonic_ns()
    value = fn(*args)
    return value, [begin, time.monotonic_ns()]


class Waves:
    def __init__(self, manager, trainer, cpu, gpu, coin):
        self.manager = manager
        self.trainer = trainer
        self.cpu, self.gpu, self.coin = cpu, gpu, coin
        self.step = trainer.state.global_step
        self.checks = []

    def __getattr__(self, name):
        return getattr(self.manager, name)

    def _check_version(self):
        if self.step != self.trainer.state.global_step or self.step != self.trainer._last_pushed_step:
            raise RuntimeError("Rollout and training policies differ")

    async def collect_rollouts(self, prompts, contexts):
        if len(prompts) != 8 or len(contexts) != 8 or self.checks:
            raise ValueError("Two fresh groups of four required")
        results, pending = [], []
        with ThreadPoolExecutor(2) as cpus, ThreadPoolExecutor(1) as gpus:
            for j, start in enumerate((0, 4)):
                self._check_version()
                begin = time.monotonic_ns()
                wave = await self.manager.collect_rollouts(prompts[start:start + 4], contexts[start:start + 4])
                end = time.monotonic_ns()
                self._check_version()
                if len(wave) != 4 or any(not r.counts_toward_baseline or r.trajectory is None for r in wave):
                    raise RuntimeError("Invalid generation in pipeline")
                info = [r.trajectory.info for r in wave]
                case = contexts[start]["case"]
                directory = Path(info[0]["case_dir"])
                if any(x["context"]["case"] != case or x["context"]["split"] != "train"
                       or Path(x["case_dir"]) != directory for x in info):
                    raise ValueError("Pipeline prompt mismatch")
                sources = [x["kernel_source"] for x in info]
                hashes = [hashlib.sha256(s.encode()).hexdigest() for s in sources]
                if hashes != [x["kernel_source_sha256"] for x in info]:
                    raise ValueError("Source mismatch")
                unique = dict(zip(hashes, sources, strict=True))
                task = (directory / "task.py").read_text(encoding="utf-8")
                p = probability(self.trainer.arm, sources)
                audit = p == 1 or (p > 0 and self.coin(self.trainer.args.seed, self.step, j, case, p))
                record = {"step": self.step, "case": case, "hashes": hashes, "probability": p, "audited": audit}
                record["timing"] = {
                    "weight_step": self.trainer._last_pushed_step, "wave_ns": [begin, end],
                    "requests_ns": [[x["request_begin"], x["request_end"]] for x in info],
                    "tokens": [r.generation_tokens for r in wave],
                }
                jobs = {}
                if len(unique) > 1 and self.trainer.arm != "full":
                    jobs["cpu"] = cpus.submit(_timed, self.cpu, self.trainer.sandbox, directory, task, unique, hashes)
                if audit:
                    jobs["gpu"] = gpus.submit(
                        _timed, self.gpu, self.trainer.sandbox, task,
                        (directory / "task.yml").read_text(encoding="utf-8"),
                        (directory / "reference.py").read_text(encoding="utf-8"), unique, hashes,
                    )
                pending.append((record, jobs))
                results.extend(wave)
            for record, jobs in pending:
                for key, future in jobs.items():
                    record[key], record["timing"][key + "_ns"] = future.result()
                self.checks.append(record)
        self._check_version()
        return results
