"""Check the independent selective run against the hidden transfer labels after it completes."""

from __future__ import annotations

import hashlib

from .modal_transfer_score import DIGEST, ROOT, loads, read, selection, write


def check():
    live = ROOT / "live"
    probes = {int(i): r for i, r in read(live / "probes.json").items()}
    checks = {int(i): r for i, r in read(live / "checks.json").items()}
    draws = loads()
    plan = read(live / "plan.json")
    result = read(live / "verdicts.json")
    lock = hashlib.sha256((live / "plan.json").read_bytes()).hexdigest()
    if (lock != result["lock"] or plan != selection(draws, records=probes, arms=("stress",))["stress"]
            or set(probes) != set(draws) or set(checks) != set(plan["check"])
            or set(result["answers"]) != {str(i) for i in draws}):
        raise ValueError("Incomplete live run")
    fp = fn = total = cpu_changes = gpu_changes = 0
    for i, rows in draws.items():
        h = read(ROOT / "gpu" / f"{i:03d}.json")
        c = read(ROOT / "cpu" / f"{i:03d}.json")
        if (probes[i]["call"] == c["call"] or probes[i]["revision"] != result["revision"]
                or h["device"] != "NVIDIA H200" or h["panel"] != DIGEST):
            raise ValueError("Cannot confirm independence")
        if i in checks:
            doc = checks[i]
            if (doc["id"] != i or doc["revision"] != result["revision"] or doc["lock"] != lock
                    or not doc["call"] or doc["call"] == h["call"] or doc["device"] != "NVIDIA H200"
                    or doc["panel"] != DIGEST or set(doc["outcomes"]) != set(h["outcomes"])
                    or any(v["n_tests"] != 3 or v["all_pass"] != (v["n_pass"] == 3)
                           for v in doc["outcomes"].values())):
                raise ValueError("GPU audit mismatch")
        for row, answer in zip(rows, result["answers"][str(i)], strict=True):
            key = row["digest"]
            expected = h["outcomes"][key]["all_pass"]
            cpu = probes[i]["stress"]["outcomes"][key]["passed"]
            cpu_changes += int(cpu != c["stress"]["outcomes"][key]["passed"])
            decision = checks[i]["outcomes"][key]["all_pass"] if i in checks else cpu
            if answer != decision:
                raise ValueError("Wrong prediction")
            gpu_changes += int(i in checks and decision != expected)
            total += 1
            fp += int(answer and not expected)
            fn += int(expected and not answer)
    return {"draws": total, "cpu_prompts": len(probes), "gpu_prompts": len(checks), "fp": fp, "fn": fn,
            "same_plan": plan == read(ROOT / "selection.json")["plans"]["stress"],
            "cpu_flips": cpu_changes, "gpu_flips": gpu_changes, "client_elapsed_s": result["elapsed_s"],
            "cpu_elapsed_s": sum(p["stress"]["elapsed"] for p in probes.values()),
            "gpu_elapsed_s": sum(p["elapsed"] for p in checks.values())}


if __name__ == "__main__":
    dest = ROOT / "live/report.json"
    if not dest.exists():
        write(dest, check())
    elif read(dest) != check():
        raise ValueError("Run changed")
