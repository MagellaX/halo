"""The published eval command must score the same six-turn compiled gate as the report."""

import json
import sys

from competition.triton_frontier import eval_public


def test_public_eval_uses_six_turn_compiled_gate(tmp_path, monkeypatch, capsys):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    output = tmp_path / "scores"
    calls = []

    def fake_run(command, *, cwd, check):
        calls.append(command)
        assert cwd == eval_public.Path(__file__).resolve().parents[3]
        assert check
        output.mkdir()
        (output / "summary.json").write_text(json.dumps({"results": {"base": {
            "cases": 1, "per_seed": {"731": {"correct": 1, "fast_105": 1}}
        }}}), encoding="utf-8")

    monkeypatch.setattr(eval_public.subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["eval_public", "--model", str(model),
                                      "--output", str(output)])
    eval_public.main()
    command = calls[0]
    assert command[command.index("--turns") + 1] == "6"
    assert command[command.index("--benchmark-baseline") + 1] == "compiled"
    result = json.loads(capsys.readouterr().out.removeprefix("HALO_KERNEL_EVAL "))
    assert result["turns"] == 6 and result["benchmark_baseline"] == "compiled"


def test_public_eval_allocates_new_path_each_time(tmp_path, monkeypatch, capsys):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    paths = []

    def fake_run(command, *, cwd, check):
        output = eval_public.Path(command[command.index("--output") + 1])
        assert not output.exists() and cwd and check
        output.mkdir()
        (output / "summary.json").write_text(json.dumps({"results": {"base": {
            "cases": 1, "per_seed": {"731": {"correct": 1, "fast_105": 1}}
        }}}), encoding="utf-8")
        paths.append(output)

    monkeypatch.setattr(eval_public.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(eval_public.subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["eval_public", "--model", str(model)])
    eval_public.main()
    eval_public.main()
    assert len(set(paths)) == 2
    assert all(path.parent == tmp_path for path in paths)
    assert capsys.readouterr().out.count("HALO_KERNEL_EVAL ") == 2
