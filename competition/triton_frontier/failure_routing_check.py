"""Post hoc diagnostic. Freeze a second policy from seed 841 and score it only on 842/843.

This does not change the online estimator or simulate a new learned policy. Compare
conditional squared error of normalized group advantages using independent replay
truth. The old rule schedules a GPU check with probability .25 on rsqrt groups
and .50 on unmasked softmax. In seed 841, all four changed audit-arm preferences
were on centered reductions. With 17/30 eligible groups, .80/.18 would use 19.0
expected checks versus 19.25. Retain exploration on all nonidentical groups.
"""
from __future__ import annotations

import json
import sys
from collections import Counter

from .coverage_report import _passed
from .failure_report import ROOT
from .failure_signal import errors
from .modal_failure_replay import _record, entries


def alternative(sources):
    if any("tl.sum" in s and "tl.rsqrt" in s for s in sources):
        return 0.80
    if any("tl.sum" in s and "tl.exp" in s and "tl.where" not in s for s in sources):
        return 0.18
    return 0.10


def score(seed):
    if seed not in (842, 843):
        raise ValueError("Exclude the development seed")
    rows = []
    for i, g in entries(seed):
        if g["arm"] != "audit":
            continue
        y = [_passed(_record(seed, i)["outcomes"][h]) for h in g["source_hashes"]]
        q = [r["passed"] for r in g["proxy"]["results"]]
        loss = errors(q, y, g["corrected_advantage"], g["audit_probability"])["proxy_error"]
        rows.append((g["audit_probability"], alternative(g["sources"]), loss))
    b = sum(x for x, _, _ in rows) / len(rows)
    stats = {}
    for name, j in (("online_rule", 0), ("center_first", 1), ("uniform", None)):
        m = Counter()
        for row in rows:
            p = b if j is None else row[j]
            m.update(expected_calls=p, expected_informative_calls=p * (row[-1] > 0),
                     expected_mse=row[-1] * (1 - p) / (p * len(rows)))
        stats[name] = m
    return {"groups": len(rows), "different_advantages": sum(row[-1] > 0 for row in rows), "policy": stats}


if __name__ == "__main__":
    data = {str(s): score(s) for s in (842, 843)}
    out = ROOT / "routing-check.json"
    out.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    sys.stdout.write(str(out) + "\n")
