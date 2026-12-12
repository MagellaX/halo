"""Verify the paired intervention archive and count original and modified successes."""

from __future__ import annotations

import json
from collections import Counter

from . import gap_panel as panel
from .gap_archive import _single
from .gap_repair import bank, repair, softmax
from .modal_gap_score import PATH, records


def analyze(root=PATH, *, logits=False):
    edit = softmax if logits else repair
    totals = {key: Counter() for key in ("all", "train", "test")}
    for i, draw in records(root).items():
        expected = bank(draw, edit)
        edited = {}
        if expected:
            run = _single(root, "logits" if logits else "remask", i)
            edited = run["outcomes"]
            if (set(expected) != set(edited) or run["elapsed"] <= 0
                    or any(r["n_tests"] != 3 or r["all_pass"] != (r["n_pass"] == 3) for r in edited.values())):
                raise ValueError("Invalid intervention group")
        cpu, gpu = [_single(root, name, i)["groups"] for name in ("cpu", "gpu")]
        split = panel.case(i)["split"]
        seen = set()
        for j, row in enumerate(draw["siblings"]):
            key = f"draw{j // 4}"
            digest = row["digest"]
            original = gpu[key]["outcomes"][digest]["all_pass"]
            accepted = cpu[key]["outcomes"][digest]["passed"]
            false_pass = accepted and not original
            change = edit(row["source"])
            for counter in (totals["all"], totals[split]):
                counter["original_false_pass"] += int(false_pass)
                if not change:
                    continue
                before = edited[digest]["all_pass"]
                after = edited[panel._sha(change)]["all_pass"]
                counter["tasks"] += int(not seen)
                counter["distinct_pairs"] += int(digest not in seen)
                counter["changed_draws"] += 1
                counter["replay_flips"] += int(before != original)
                counter["before"] += int(before)
                counter["after"] += int(after)
                counter["rescued"] += int(after and not before)
                counter["distinct_rescued"] += int(after and not before and digest not in seen)
                counter["regressions"] += int(before and not after)
                counter["false_pass_covered"] += int(false_pass)
                counter["false_pass_repaired"] += int(false_pass and not before and after)
            if change:
                seen.add(digest)
    return totals


if __name__ == "__main__":
    for name, logits in (("repair", False), ("softmax", True)):
        result = json.dumps(analyze(logits=logits), sort_keys=True, indent=2) + "\n"
        path = PATH / f"{name}.json"
        if path.is_file():
            if path.read_text(encoding="utf-8") != result:
                raise ValueError("Report differs from previous run")
            continue
        with path.open("x", encoding="utf-8", newline="\n") as out:
            out.write(result)
