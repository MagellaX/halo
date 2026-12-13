"""A public release reconstructs the exact compiled-reward RL training panel."""

import hashlib
import json
from pathlib import Path

import pytest

from competition.triton_frontier.prepare_release_data import prepare
from competition.triton_frontier.prepare_rl_panel import (
    FROZEN_ROWS_SHA256,
    PANEL_SHA256,
    prepare_frozen,
)

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "competition/triton_frontier/results/frontier-rl-modal-compiled2-audit-s731-60/run_manifest.json"


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    directory = tmp_path_factory.mktemp("selection") / "release"
    prepare(directory)
    return directory


def test_released_rows_recreate_measured_training_input(tmp_path, release):
    output = tmp_path / "prepared"
    result = prepare_frozen(release, output)
    archived = json.loads(RUN.read_text(encoding="utf-8"))["selection"]
    rows = [json.loads(line) for line in (output / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    original_serialization = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    assert (output / "train.jsonl").read_bytes() == original_serialization.encode("utf-8")
    assert hashlib.sha256((output / "train.jsonl").read_bytes()).hexdigest() == FROZEN_ROWS_SHA256
    assert result["cases"] == archived["cases"]
    assert (result["selected"], result["mixed_correctness"], result["speed_gap"]) == (31, 26, 5)
    assert (output / "panel" / "panel.sha256").read_text().strip() == PANEL_SHA256


def test_released_rows_reject_changed_data_before_writing(tmp_path, release):
    changed = tmp_path / "release"
    changed.mkdir()
    for name in ("manifest.json", "selected_rl_prompts.jsonl"):
        (changed / name).write_bytes((release / name).read_bytes())
    data = changed / "selected_rl_prompts.jsonl"
    data.write_text(data.read_text(encoding="utf-8").replace("swiglu_s0p5_r0p0", "swiglu_s0p5_r0p5", 1),
                    encoding="utf-8")
    output = tmp_path / "prepared"
    with pytest.raises(RuntimeError, match="Frozen RL rows differ"):
        prepare_frozen(changed, output)
    assert not output.exists()
