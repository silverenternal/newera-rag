"""Paired cross-query reports derived from freshly authorized publications."""
from __future__ import annotations

import hashlib
from io import StringIO
from importlib.metadata import version
import random
import re
from statistics import mean

_METRICS = ("precision_at_k", "pooled_recall_at_k", "reciprocal_rank_at_k", "ndcg_at_k", "judged_at_k")
_TAG = re.compile(r"[\w -]{1,32}\Z")


def validate(body: dict) -> tuple[list[dict], int, float, float]:
    if set(body) - {"cases", "cutoff", "min_delta", "min_coverage", "external_check"}:
        raise ValueError("unknown benchmark field")
    cases, cutoff = body.get("cases"), body.get("cutoff", 10)
    min_delta, min_coverage = body.get("min_delta", 0), body.get("min_coverage", 0.8)
    if (not isinstance(cases, list) or not 1 <= len(cases) <= 12
            or type(cutoff) is not int or not 1 <= cutoff <= 25
            or type(body.get("external_check", False)) is not bool
            or type(min_delta) not in {int, float} or not -1 <= min_delta <= 1
            or type(min_coverage) not in {int, float} or not 0 <= min_coverage <= 1):
        raise ValueError("benchmark requires 1–12 cases and bounded cutoff and thresholds")
    for case in cases:
        if (not isinstance(case, dict) or set(case) - {"baseline", "candidate", "grades", "tag"}
                or any(not isinstance(case.get(key), dict) for key in ("baseline", "candidate", "grades"))
                or not isinstance(case.get("tag", "overall"), str)
                or not _TAG.fullmatch(case.get("tag", "overall"))):
            raise ValueError("benchmark case requires two publication references, grades and an optional short tag")
    return cases, cutoff, min_delta, min_coverage


def _bootstrap(values: list[float], seed: int) -> list[float] | None:
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(2000))
    return [draws[49], draws[1949]]


def _macro(cases: list[dict]) -> dict:
    result = {}
    for metric in _METRICS:
        pairs = [(row["baseline"][metric], row["candidate"][metric]) for row in cases
                 if row["baseline"][metric] is not None and row["candidate"][metric] is not None]
        if not pairs:
            result[metric] = {"baseline": None, "candidate": None, "delta": None, "cases": 0, "paired_ci95": None}
            continue
        left, right = zip(*pairs, strict=True)
        deltas = [b - a for a, b in pairs]
        seed = int.from_bytes(hashlib.sha256(metric.encode()).digest()[:8], "big")
        result[metric] = {"baseline": mean(left), "candidate": mean(right), "delta": mean(deltas),
                          "cases": len(pairs), "paired_ci95": _bootstrap(deltas, seed)}
    return result


def summarize(cases: list[dict], cutoff: int, min_delta: float, min_coverage: float) -> dict:
    """Require distinct topics and compare only scores derived from judgments."""
    if len({row["query_sha256"] for row in cases}) != len(cases):
        raise ValueError("a benchmark cannot count the same question twice")
    if len({row["snapshot_id"] for row in cases}) != 1:
        raise PermissionError("all cases must share the current snapshot")
    ordered = sorted(cases, key=lambda row: row["query_sha256"])
    aggregate = _macro(ordered)
    ndcg = aggregate["ndcg_at_k"]
    insufficient = (len(cases) < 2 or ndcg["cases"] != len(cases)
                    or any(row[side]["judged_at_k"] < min_coverage for row in cases for side in ("baseline", "candidate")))
    verdict = "insufficient_evidence" if insufficient else ("pass" if ndcg["delta"] >= min_delta else "regression")
    tags = sorted({row["tag"] for row in cases})
    trec = {key: "".join(line.replace("review ", f"review-{index} ", 1)
                         for index, row in enumerate(ordered, 1) for line in row["trec"][key].splitlines(keepends=True))
            for key in ("qrels", "baseline", "candidate")}
    return {"schema": "newera-retrieval-benchmark-v1", "case_count": len(ordered), "cutoff": cutoff,
            "snapshot_id": ordered[0]["snapshot_id"], "aggregate": aggregate,
            "slices": {tag: _macro([row for row in ordered if row["tag"] == tag]) for tag in tags},
            "gate": {"metric": "ndcg_at_k", "min_delta": min_delta, "min_coverage": min_coverage,
                     "verdict": verdict}, "trec": trec,
            "cases": [{key: value for key, value in row.items() if key != "trec"} for row in ordered]}



def external_check(report: dict) -> dict:
    """Cross-check binary and coverage metrics using a separate IR implementation."""
    import ir_measures as ir

    k = report["cutoff"]
    measures = {"precision_at_k": ir.P @ k, "reciprocal_rank_at_k": ir.RR @ k,
                "judged_at_k": ir.Judged @ k}
    trec = report["trec"]
    qrels = list(ir.read_trec_qrels(StringIO(trec["qrels"])))
    measured = {}
    for side in ("baseline", "candidate"):
        run = list(ir.read_trec_run(StringIO(trec[side])))
        aggregate = ir.calc_aggregate(list(measures.values()), qrels, run)
        measured[side] = {name: {"value": aggregate[measure], "absolute_difference": abs(
            aggregate[measure] - report["aggregate"][name][side])} for name, measure in measures.items()}
    return {"provider": "ir_measures", "version": version("ir-measures"),
            "scores": measured, "agrees": all(
                row["absolute_difference"] <= 1e-9 for side in measured.values() for row in side.values())}
