"""Offline release checks. No Hub, Modal or model downloads are needed."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from competition.triton_frontier.release import publish_small_assets as assets


@pytest.mark.parametrize("asset", ["dataset", "space"])
def test_publish_only_reviewed_files(monkeypatch, asset):
    class OfflineHub:
        def __init__(self):
            self.names = {".gitattributes"}

        def whoami(self):
            return {"name": "alpha69420"}

        def create_repo(self, *, repo_type, space_sdk, **kwargs):
            assert repo_type == asset
            assert space_sdk == ("static" if asset == "space" else None)

        def repo_info(self, **kwargs):
            return SimpleNamespace(private=False, sha="test", siblings=[
                SimpleNamespace(rfilename=name) for name in self.names
            ])

        def upload_folder(self, *, folder_path, allow_patterns, **kwargs):
            assert set(allow_patterns) == assets.PUBLIC_FILES[asset]
            folder = assets.Path(folder_path)
            assert {f.name for f in folder.iterdir()} == set(allow_patterns)
            for f in folder.iterdir():
                assert not assets.PRIVATE_MARKER.search(f.read_bytes())
            self.names.update(allow_patterns)

    monkeypatch.setattr(assets, "HfApi", OfflineHub)
    assert set(assets.publish(asset)["files"]) == assets.PUBLIC_FILES[asset]


def test_bundle_rejects_unexpected_files_and_private_paths(tmp_path):
    (tmp_path / "README.md").write_text("sdk: static", encoding="utf-8")
    (tmp_path / "index.html").write_text("/mnt/checkpoints/staged", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Unsafe release file"):
        assets.validate_bundle("space", tmp_path)
    (tmp_path / "unreviewed.txt").touch()
    with pytest.raises(RuntimeError, match="Unexpected or missing"):
        assets.validate_bundle("space", tmp_path)


def test_model_upload_uses_only_preflight_files_and_preserves_originals(tmp_path):
    pytest.importorskip("modal")
    from competition.triton_frontier.release import modal_publish_model as model  # noqa: PLC0415

    card = tmp_path / "README.md"
    card.write_bytes(b"Public card")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    source = b'{"_name_or_path":"/mnt/checkpoints/internal","hidden_size":256}'
    records = {}
    for name in model.MODEL_FILES:
        data = source if name == "config.json" else b"{}"
        (checkpoint / name).write_bytes(data)
        records[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    preflight = {"checkpoint": model.SLUG, "files": records, "shards": 5, "weight_bytes": 10}
    (checkpoint / "extra.txt").write_bytes(b"private")
    files = model.release_files(checkpoint, preflight, card)
    assert set(files) == model.MODEL_FILES | {"README.md"}
    assert json.loads(files["config.json"]) == {"hidden_size": 256}
    assert (checkpoint / "config.json").read_bytes() == source
    assert files["tokenizer_config.json"] == b"{}"
    for shard in model.SHARDS:
        assert files[shard] == checkpoint / shard
    with pytest.raises(RuntimeError, match="file list"):
        model.release_files(checkpoint, {**preflight, "files": {**records, "../extra.txt": {}}}, card)
    (checkpoint / min(model.SHARDS)).write_bytes(b"XX")
    with pytest.raises(RuntimeError, match="hash mismatch"):
        model.release_files(checkpoint, preflight, card)
