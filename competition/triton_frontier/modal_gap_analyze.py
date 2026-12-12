"""Fit the fixed policies on Modal CPUs after checking the complete archive."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import zlib

import modal

from competition.triton_frontier.modal_eval_rl import image

app = modal.App("halo-gap-fit")


def encode(data):
    return json.dumps(data, sort_keys=True, allow_nan=False).encode()


def prepare():
    from competition.triton_frontier import gap_archive as archive  # noqa: PLC0415
    from competition.triton_frontier.modal_gap_stress import probe  # noqa: PLC0415

    groups = archive.collect()
    draws = archive.records(archive.PATH)
    stress, expected, checked = [], set(), set()
    for g in groups:
        if g["kind"] == "launch":
            continue
        i = g["metadata"]["id"]
        item = archive.panel.case(i)
        if g["kind"].startswith("draw"):
            g["programs"] = archive.sources(item, draws[i])[g["kind"]]
            if g["metadata"]["split"] == "train" and len({
                s for s, q in zip(g["sources"], g["cpu_rewards"], strict=True) if q > 0
            }) >= 2:
                expected.add(i)
            if "train_ties" in g["repeats"]:
                checked.add(i)
        data = archive._single(archive.PATH, "stress", i)
        spec, ref = probe(item)
        run = data["groups"][g["kind"]]
        if (spec != data["spec"] or data["ref_sha"] != archive.panel._sha(ref)
                or run["elapsed"] <= 0 or set(run["outcomes"]) != set(g["sources"])):
            raise ValueError("Stress identity mismatch")
        results = [run["outcomes"][key] for key in g["sources"]]
        if any(type(r["passed"]) is not bool or (r["passed"] and (r["error"] or not r["interpreted_launches"]))
               for r in results):
            raise ValueError("Invalid probe")
        stress.append({**g, "cpu_s": run["elapsed"], "cpu_rewards": [0.25 if r["passed"] else 0 for r in results],
                       "diagnosis": [None] * 4})
    if expected != checked or len(checked) != 48:
        raise ValueError("Incomplete training confirmation")
    return {"groups": groups, "stress": stress, "panel": archive.PANEL_SHA}


@app.function(image=image, cpu=2, memory=8192, timeout=300, retries=0)
def fit(payload, revision):
    sys.path.insert(0, "/workspace")
    from competition.triton_frontier import gap_decisions, gap_followup, gap_ranker  # noqa: PLC0415

    command = ["python", "-m", "unittest", "discover", "-s", "competition/triton_frontier",
               "-t", ".", "-p", "test_gap*.py"]
    tests = subprocess.run(command, cwd="/workspace", text=True, capture_output=True)
    if tests.returncode:
        raise RuntimeError(tests.stderr[-1500:])
    raw = zlib.decompress(payload)
    data = json.loads(raw)
    report = gap_decisions.analyze(data["groups"])
    for key in ("groups", "stress"):
        natural = [g for g in data[key] if g["kind"].startswith("draw")]
        report[key] = gap_followup.compare(natural)
        report[key]["ranker"] = gap_ranker.analyze(natural)
    precision = [g for g in data["stress"] if g["kind"] == "precision"]
    report["stress"]["precision"] = gap_decisions._counts(precision)["confusion"]
    report["provenance"] = {"call": modal.current_function_call_id(), "revision": revision,
                            "input_sha256": hashlib.sha256(raw).hexdigest(), "panel": data["panel"],
                            "tests": tests.stderr.strip()[-220:]}
    return zlib.compress(encode(report))


@app.local_entrypoint()
def main():
    from competition.triton_frontier.modal_gap_score import PATH  # noqa: PLC0415

    raw = encode(prepare())
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    result = json.loads(zlib.decompress(fit.remote(zlib.compress(raw), rev)))
    if result["provenance"]["input_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("Report does not match inputs")
    target = PATH / "report.json"
    if target.exists():
        original = json.loads(target.read_bytes())
        if {k: v for k, v in result.items() if k != "provenance"} != {
            k: v for k, v in original.items() if k != "provenance"
        }:
            raise ValueError("Results changed on rerun")
    else:
        with target.open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    sys.stdout.write(f"Confirmed {result['provenance']}\n")
