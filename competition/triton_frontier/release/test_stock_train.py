"""Check the stock recipe against the paired images and the recorded RL run without launching a job."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from competition.triton_frontier.release import stock_train


def _option(command, flag):
    return command[command.index(flag) + 1]


class StockTrainTest(unittest.TestCase):
    def test_images_data_devices_and_recipe(self):
        frontier = Path(__file__).resolve().parents[1]
        recorded = frontier / "results/frontier-rl-modal-compiled2-audit-s731-60/run_manifest.json"
        run = json.loads(recorded.read_text(encoding="utf-8"))
        dockerfile = (frontier / "Dockerfile.modal-paired").read_text(encoding="utf-8")
        images = [line.split()[1] for line in dockerfile.splitlines() if line.startswith("FROM ")]
        commands = stock_train.build_commands(Path("/disk/scratch"), "test-server", None)
        server, rl = commands["server"], commands["rl"]
        self.assertEqual([_option(server, "--image"), _option(rl, "--image")], images)
        self.assertIn("CUDA_VISIBLE_DEVICES=0", server)
        self.assertIn("CUDA_VISIBLE_DEVICES=1", rl)
        self.assertIn(f"HALO_ROLLOUT_SERVER_URL={run['server_url']}", rl)
        for command in (server, rl):
            self.assertNotIn("--no-network-host", command)
            self.assertIn("NCCL_CUMEM_ENABLE=1", command)
            self.assertIn("NCCL_SOCKET_IFNAME=lo", command)
        for flag in ("--arm", "--seed", "--steps", "--save-every"):
            self.assertEqual(_option(rl, flag), str(run[flag[2:].replace("-", "_")]))
        self.assertEqual(_option(rl, "--turns"), str(run["config"]["max_turns"]))
        self.assertEqual(_option(rl, "--model"), _option(server, "--model-path"))
        self.assertEqual(_option(rl, "--model"), _option(commands["merge"], "--warm"))
        self.assertEqual(_option(rl, "--output"), _option(commands["merge"], "--run"))
        self.assertEqual(_option(commands["merge"], "--output"), _option(commands["eval"], "--model"))
        release = Path(_option(commands["fetch"], "--output")) / "release-data-compiled2"
        for command in (commands["sft"], rl):
            self.assertEqual(Path(_option(command, "--frozen-release")), release)
            self.assertTrue(_option(command, "--mount").endswith(":/workspace/competition:ro"))

    def test_failed_training_stops_the_server(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(stock_train.socket, "socket"),
            patch.object(stock_train.urllib.request, "build_opener"),
            patch.object(subprocess, "Popen") as start,
            patch.object(subprocess, "run") as run,
        ):
            root = Path(directory)
            commands = stock_train.build_commands(root, "test-server", None)
            start.return_value.poll.return_value = None
            run.side_effect = [subprocess.CalledProcessError(1, commands["rl"]), None]
            with self.assertRaises(subprocess.CalledProcessError):
                stock_train.run_pair(commands, root, "test-server")
            self.assertEqual(run.call_args_list[0].args[0], commands["rl"])
            self.assertEqual(run.call_args_list[1].args[0], ["docker", "stop", "test-server"])
            start.return_value.wait.assert_called_once()
