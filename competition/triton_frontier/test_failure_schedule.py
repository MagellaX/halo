"""Check scheduling and policy fences using synthetic rollouts and verifier calls."""
import asyncio
import hashlib
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as Box

from .failure_schedule import Waves, probability


class TestSchedule(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for name in ("task.py", "task.yml", "reference.py"):
            (self.root / name).write_text(name, encoding="utf-8")
        self.contexts = [{"case": k, "split": "train"} for k in ("A", "B") for _ in range(4)]
        self.trainer = Box(args=Box(seed=23), state=Box(global_step=3), _last_pushed_step=3,
                           arm="audit", sandbox=None)
        self.cpu_started = threading.Event()
        self.second_wave = threading.Event()

    async def collect_rollouts(self, prompts, contexts):
        if contexts[0]["case"] == "B":
            self.assertTrue(self.cpu_started.wait(2))
            self.second_wave.set()
        out = []
        for i, ctx in enumerate(contexts):
            src = f"{ctx['case']}-{i % 2}"
            info = {"context": ctx, "case_dir": str(self.root), "kernel_source": src,
                    "kernel_source_sha256": hashlib.sha256(src.encode()).hexdigest(),
                    "request_begin": time.monotonic_ns(), "request_end": time.monotonic_ns()}
            out.append(Box(counts_toward_baseline=True, trajectory=Box(info=info), generation_tokens=3))
        return out

    def cpu(self, sandbox, directory, task, unique, hashes):
        self.cpu_started.set()
        self.assertTrue(self.second_wave.wait(2))
        return [unique[h] for h in hashes]

    def test_concurrent_group_and_exact_multiplicity(self):
        waves = Waves(self, self.trainer, self.cpu, lambda *args: 7, lambda seed, step, j, *args: j == 1)
        rows = asyncio.run(waves.collect_rollouts([""] * 8, self.contexts))
        self.assertEqual(len(rows), 8)
        self.assertEqual(waves.checks[0]["cpu"], ["A-0", "A-1"] * 2)
        self.assertEqual(waves.checks[1]["cpu"], ["B-0", "B-1"] * 2)
        self.assertNotIn("gpu", waves.checks[0])
        self.assertEqual(waves.checks[1]["gpu"], 7)

    def test_policy_drift_and_worker_failure(self):
        def fail(*args):
            self.cpu(*args)
            raise ValueError("bad session")
        waves = Waves(self, self.trainer, fail, None, lambda *args: False)
        self.trainer._last_pushed_step = 2
        with self.assertRaises(RuntimeError):
            asyncio.run(waves.collect_rollouts([""] * 8, self.contexts))
        self.trainer._last_pushed_step = 3
        with self.assertRaisesRegex(ValueError, "bad session"):
            asyncio.run(waves.collect_rollouts([""] * 8, self.contexts))

    def test_routing(self):
        for source, chance in (("tl.sum(tl.exp(x))", 0.50), ("tl.rsqrt(tl.sum(x))", 0.25), ("other", 0.10)):
            for arm, expected in (("proxy", 0), ("audit", chance), ("full", 1)):
                self.assertEqual(probability(arm, [source, "y", "z", "z"]), expected)
                self.assertEqual(probability(arm, [source] * 4), 0)
