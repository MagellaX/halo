"""Post hoc variance on the same observed groups under equal expected audit counts."""

import json
import sys
from collections import defaultdict

from .allocation_signal import ROOT, SEEDS, _measure, _verified_union, entries, union
from .failure_schedule import probability


def score(rows):
    # For normalized cheap and exact advantages Q and A the error is
    # (1 - I/p) * (Q - A). Its squared multiplier averages to (1-p)/p.
    n = len(rows)
    uniform = sum(p for p, _ in rows) / n
    return {
        "groups": n,
        "changed_preferences": sum(loss > 0 for _, loss in rows),
        "expected_audits": n * uniform,
        "uniform_p": uniform,
        "proxy_mse": sum(loss for _, loss in rows) / n,
        "center_mse": sum(loss * (1 - p) / p for p, loss in rows) / n,
        "uniform_mse": sum(loss * (1 - uniform) / uniform for _, loss in rows) / n,
        "center_expected_catches": sum(p for p, loss in rows if loss > 0),
        "uniform_expected_catches": sum(uniform for _, loss in rows if loss > 0),
    }


def build():
    data = defaultdict(list)
    for seed in SEEDS:
        groups = list(entries(seed))
        truth, _ = _verified_union(seed, union(groups))
        for i, g in groups:
            _, _, counts = _measure(i, g, truth[i])
            p = probability("center", g["sources"])
            for label in ("all", str(seed), g["arm"], f"bucket-{p}", f"{g['arm']}-{seed}"):
                data[label].append((p, counts["proxy_error"]))
    return {
        "scope": "Fixed observed groups only. Within each row, uniform p matches the expected center-first "
        "group count. Bucket rows describe error concentration and are not separate policies. "
        "No updates, billing or model quality are simulated.",
        "sets": {name: score(rows) for name, rows in data.items()},
    }


if __name__ == "__main__":
    dest = ROOT / "variance.json"
    dest.write_text(json.dumps(build(), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8", newline="\n")
    sys.stdout.write(f"{dest}\n")
