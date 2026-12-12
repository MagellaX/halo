"""Check independent training replays and compare audit allocation on the observed groups."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict

import numpy as np

from competition.audited_group_math import group_advantage
from competition.triton_frontier import failure_data as training
from competition.triton_frontier import failure_report, modal_failure_replay
from competition.triton_frontier.allocation_report import ARMS, ROOT, SEEDS, _train
from competition.triton_frontier.coverage_report import DEVICE, _passed, _read, _seconds, _sha
from competition.triton_frontier.failure_routing_check import alternative
from competition.triton_frontier.failure_schedule import probability
from competition.triton_frontier.failure_signal import errors
from competition.triton_frontier.modal_failure_replay import PANEL, union


def parse_seeds(value):
    seeds = [int(s) for s in value.split(",")]
    if len(set(seeds)) != len(seeds) or not set(seeds) <= set(SEEDS):
        raise ValueError("Expected a comma-separated subset of 841,842,843")
    return seeds


def _validate_assignment(g, seed):
    arm, sources = g["arm"], g["sources"]
    size = len(set(sources))
    p = probability(arm, sources)
    frozen = alternative(sources) if arm == "center" else 0.40
    coin = int(_sha(f"triton-frontier-audit-v1:{seed}:{g['step']}:{g['group']}:{g['case']}")[:16], 16)
    audited = coin / 2**64 < p
    if (
        arm not in ARMS
        or g["reward_objective"] != "coverage"
        or g["degenerate"] is not (size == 1)
        or g["unique_sources"] != size
        or p != (frozen if size > 1 else 0.0)
        or g["audit_probability"] != p
        or g["audited"] is not audited
        or g["full_sessions"] != int(audited)
        or g["full_calls"] != size * int(audited)
        or len(g["full"]) != 4 * int(audited)
        or sum(v["verifier_s"] for v in g["full"]) != g["full_batch_s"]
        or (g["proxy"] is not None) != (size > 1)
        or (size == 1 and g["corrected_advantage"] != [0.0] * 4)
    ):
        raise ValueError(f"Invalid assignment at {arm}-{seed}/{g['step']}/{g['group']}")


def entries(seed):
    """Match both arms against the historical prompt order before dispatching GPU work."""
    if seed not in SEEDS or training.panel_sha() != PANEL:
        raise ValueError("Unregistered training seed or panel")
    reference = _read(failure_report.ROOT / f"train-audit-{seed}.json")
    order = failure_report._train(reference, "audit", seed)
    cases = {training.case(i)["name"]: i for i in range(training.COUNT)}
    for arm in ARMS:
        doc = _read(ROOT / f"train-{arm}-{seed}.json")
        selection = doc["manifest"]["selection"]
        if (
            _train(doc, arm, seed) != order
            or selection["panel_sha256"] != PANEL
            or selection != reference["manifest"]["selection"]
        ):
            raise ValueError(f"Changed panel or prompt order at {arm}-{seed}")
        for step in doc["trace"]:
            for g in step["groups"]:
                _validate_assignment(g, seed)
                if not g["degenerate"]:
                    yield cases[g["case"]], g


def record_path(seed, i):
    return ROOT / f"replay-{seed}" / f"{i:03d}.json"


def _record(seed, i):
    record = _read(record_path(seed, i))
    outcomes, reused = record["outcomes"], record["reused_from"]
    fresh = outcomes.keys() - reused.keys()
    if (
        record["id"] != i
        or record["seed"] != seed
        or record["panel"] != PANEL
        or record["device"] != DEVICE
        or not record["revision"]
        or not outcomes
        or not reused.keys() <= outcomes.keys()
        or bool(record["call"]) != bool(fresh)
        or (not fresh and record["verifier_s"] != 0)
    ):
        raise ValueError(f"Invalid replay record at {seed}/{i}")
    if fresh:
        _seconds(record["verifier_s"])
    modal_failure_replay._check_verdicts(outcomes)
    return record


def cached_labels(seed, i):
    """Use only direct replay measurements, preserving the archive and seed of the original GPU call."""
    cache = {
        h: (f"failure-v1/replay-{origin}", verdict) for h, (origin, verdict) in modal_failure_replay._cache(i).items()
    }
    for origin in SEEDS:
        if origin == seed or not record_path(origin, i).exists():
            continue
        prior = _record(origin, i)
        for h, verdict in prior["outcomes"].items():
            if h in prior["reused_from"]:
                continue
            _, previous = cache.setdefault(h, (f"allocation-v1/replay-{origin}", verdict))
            if _passed(previous) != _passed(verdict):
                raise ValueError(f"Conflicting GPU labels at {i}/{h}")
    return cache


def _verified_union(seed, banks):
    outcomes = {}
    sources = Counter()
    elapsed = 0.0
    for i, bank in banks.items():
        record = _record(seed, i)
        outcomes[i] = record["outcomes"]
        if outcomes[i].keys() != bank.keys():
            raise ValueError(f"Wrong source union at {seed}/{i}")
        cache = cached_labels(seed, i)
        for h, origin in record["reused_from"].items():
            if cache.get(h) != (origin, outcomes[i][h]):
                raise ValueError(f"Invalid reused GPU label at {seed}/{i}/{h}")
            sources[origin] += 1
        for h in cache.keys() & bank.keys():
            if _passed(cache[h][1]) != _passed(outcomes[i][h]):
                raise ValueError(f"Conflicting GPU labels at {seed}/{i}/{h}")
        elapsed += record["verifier_s"]
    total = sum(map(len, outcomes.values()))
    return outcomes, {
        "distinct_case_source": total,
        "fresh_case_source": total - sum(sources.values()),
        "reused_case_source": sum(sources.values()),
        "reused_from": dict(sources),
        "verifier_s": elapsed,
    }


def _measure(i, g, outcomes):
    # Both allocations use the audit estimator. Recheck the online GPU labels, probe and applied advantage.
    counts = modal_failure_replay._metrics(i, {**g, "arm": "audit"}, outcomes)
    y = [_passed(outcomes[h]) for h in g["source_hashes"]]
    q = [r["passed"] for r in g["proxy"]["results"]]
    p, used = g["audit_probability"], g["corrected_advantage"]
    return (
        q,
        y,
        {
            "groups": 1,
            "draws": len(q),
            "expected_audits": p,
            "actual_audits": counts["audited"],
            "full_calls": g["full_calls"],
            "mixed": counts["mixed"],
            "proxy_pass": counts["proxy_pass"],
            "full_pass": counts["full_pass"],
            "false_accepts": counts["false_accept"],
            "false_rejects": counts["false_reject"],
            "wrong": counts["disagreements"],
            "different_labels": counts["disagreement_groups"],
            "different_advantages": counts["changed_advantage_groups"],
            "caught": counts["correction_groups"],
            "missed": counts["missed_groups"],
            "used_vs_proxy_mse": float(np.mean(np.square(used - group_advantage(q, 0.01)))),
            **errors(q, y, used, p),
        },
    )


def diagnose(seeds):
    stats, pairs, disagreements, replay = defaultdict(Counter), defaultdict(set), [], {}
    for seed in seeds:
        groups = list(entries(seed))
        outcomes, replay[str(seed)] = _verified_union(seed, union(groups))
        for i, g in groups:
            arm, family = g["arm"], training.case(i)["family"]
            kind = "softmax" if family.startswith("prob") else "center"
            q, y, counts = _measure(i, g, outcomes[i])
            for label in (
                arm,
                f"{arm}-{seed}",
                f"{arm}-{family}",
                f"{arm}-{kind}",
                f"{arm}-p{g['audit_probability']}",
            ):
                stats[label].update(counts)
                pairs[label].update((i, h) for h in g["source_hashes"])
            if q != y:
                disagreements.append(
                    {
                        "arm": arm,
                        "seed": seed,
                        "family": family,
                        "case": g["case"],
                        "step": g["step"],
                        "group": g["group"],
                        "audited": g["audited"],
                        "probability": g["audit_probability"],
                        "proxy": q,
                        "truth": y,
                        "changed_advantage": bool(counts["different_advantages"]),
                        "applied": g["corrected_advantage"],
                    }
                )
    for label, counts in stats.items():
        counts["distinct_pairs"] = len(pairs[label])
        for k in ("proxy_error", "used_error", "coin_expected_error", "used_vs_proxy_mse"):
            counts[k] /= counts["groups"]
    return {
        "panel": PANEL,
        "seeds": seeds,
        "replay": replay,
        "stats": dict(stats),
        "disagreements": disagreements,
        "combined_distinct_pairs": len(set().union(*(pairs[arm] for arm in ARMS))),
        "metric": "Per-completion mean squared error against replayed full group advantages on nonidentical "
        "groups. used_vs_proxy_mse compares applied and cheap advantages. coin_expected_error redraws "
        "only the audit coin on the observed groups. Each arm follows its own training trajectory.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    seeds = parse_seeds(parser.parse_args().seeds)
    for seed in seeds:
        if diagnose([seed]) != _read(ROOT / f"replay-{seed}.json"):
            raise ValueError(f"Replay aggregate inconsistent for seed {seed}")
    report = diagnose(seeds)
    suffix = "" if tuple(seeds) == tuple(SEEDS) else "-" + "-".join(map(str, seeds))
    out = ROOT / f"signal{suffix}.json"
    out.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    sys.stdout.write(f"{out}\n")


if __name__ == "__main__":
    main()
