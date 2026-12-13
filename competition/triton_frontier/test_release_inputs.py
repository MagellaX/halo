"""Offline checks for anonymous dataset staging, using regenerated public inputs."""

import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from .prepare_release_data import prepare
from .release.fetch_inputs import CONTRAST_FILE, DATA_FILES, DATASET_ID, REVISION, RL_FILE, fetch_inputs
from .release.rebuild_warm import load_rows


class ReleaseInputsTest(TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.source = Path(temporary.name) / "source"
        prepare(cls.source)

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        environment = patch.dict(os.environ, HF_HOME=str(self.root), HF_HUB_OFFLINE="0")
        environment.start()
        self.addCleanup(environment.stop)

    def test_release_matches_all_six_generated_inputs_and_reuses_cache(self):
        requests = []

        def respond(url, *, timeout):
            self.assertGreater(timeout, 0)
            self.assertRegex(REVISION, r"^[0-9a-f]{40}$")
            prefix = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{REVISION}/"
            self.assertTrue(url.startswith(prefix))
            name = url.removeprefix(prefix)
            self.assertIn(name, DATA_FILES)
            requests.append(name)
            return io.BytesIO((self.source / name).read_bytes())

        with patch("urllib.request.urlopen", side_effect=respond):
            release = fetch_inputs()
            self.assertEqual(release, self.root / "halo-kernel-audit-data" / REVISION / "release-data-compiled2")
            with patch.dict(os.environ, HF_HUB_OFFLINE="1"):
                self.assertEqual(fetch_inputs(), release)
        self.assertCountEqual(requests, DATA_FILES)
        self.assertEqual(len(requests), 6)
        for name in requests:
            target = release.parent if name == CONTRAST_FILE else release
            self.assertEqual((target / name).read_bytes(), (self.source / name).read_bytes())
        self.assertEqual({k: len(v) for k, v in load_rows(release).items()}, {"curriculum": 186, "frontier": 120})
        contrast = [json.loads(line) for line in (release.parent / CONTRAST_FILE).read_bytes().splitlines()]
        self.assertEqual(len(contrast), 32)
        self.assertEqual(len({row["pair"] for row in contrast}), 16)

    def test_rl_needs_only_the_mounted_manifest_and_rechecks_local_bytes(self):
        (self.root / "manifest.json").write_bytes((self.source / "manifest.json").read_bytes())
        data = (self.source / RL_FILE).read_bytes()
        output = self.root / "inputs"
        with patch("urllib.request.urlopen", return_value=io.BytesIO(data)) as request:
            release = fetch_inputs((RL_FILE,), output=output, release=self.root)
            self.assertEqual({p.name for p in release.iterdir()}, {"manifest.json", RL_FILE})
            self.assertEqual((release / RL_FILE).read_bytes(), data)
            (release / RL_FILE).write_bytes(data[:-1])
            with self.assertRaisesRegex(RuntimeError, "hash or row count"):
                fetch_inputs((RL_FILE,), output=output, release=self.root)
            request.assert_called_once()

    def test_bad_download_is_never_cached(self):
        with (
            patch("urllib.request.urlopen", return_value=io.BytesIO(b"<html>sign in</html>")),
            self.assertRaisesRegex(RuntimeError, "hash or row count"),
        ):
            fetch_inputs((RL_FILE,), output=self.root)
        self.assertFalse((self.root / "release-data-compiled2" / RL_FILE).exists())

    def test_changed_manifest_and_unknown_filename_fail_before_download(self):
        (self.root / "manifest.json").write_bytes(b"{}")
        with patch("urllib.request.urlopen") as request:
            with self.assertRaisesRegex(RuntimeError, "manifest hash"):
                fetch_inputs((RL_FILE,), release=self.root)
            with self.assertRaises(ValueError):
                fetch_inputs(("../" + RL_FILE,))
            request.assert_not_called()
