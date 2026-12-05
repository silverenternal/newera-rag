"""Metric helpers for paired, family-grouped RAG5 evaluation and complete-path timing."""
from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any


def audit_python_docstring_proxy(
    source: str, *, target_line: int, ranges: list[tuple[int, int]],
) -> dict[str, Any]:
    """Audit structural ambiguity of a docstring-derived label, without judging relevance.

    The caller must authorize and reconstruct the source before calling. Ranges
    are character offsets in that exact source; this function returns counts and
    containment flags, never source text or an authorization decision.
    """
    import ast

    if not isinstance(source, str) or not source or len(source.encode('utf-8')) > 8 * 1024 * 1024:
        raise ValueError('source must be nonempty and at most 8 MiB')
    if isinstance(target_line, bool) or not isinstance(target_line, int) or target_line < 1:
        raise ValueError('target_line must be a positive line number')
    if not isinstance(ranges, list) or len(ranges) > 512:
        raise ValueError('ranges must be a bounded list')
    for span in ranges:
        if (not isinstance(span, tuple) or len(span) != 2
                or any(isinstance(n, bool) or not isinstance(n, int) for n in span)
                or not 0 <= span[0] < span[1] <= len(source)):
            raise ValueError('invalid source character range')
    tree = ast.parse(source)
    nodes = [node for node in ast.walk(tree)
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    targets = [node for node in nodes if node.lineno == target_line]
    if len(targets) != 1:
        raise ValueError('target line must identify exactly one declaration')
    target = targets[0]
    target_doc = ast.get_docstring(target)
    if not target_doc:
        raise ValueError('target declaration has no docstring')
    sentence = ' '.join(target_doc.splitlines()[0].split())
    if not sentence:
        raise ValueError('target docstring has no first sentence')
    matches = []
    for node in nodes:
        doc = ast.get_docstring(node)
        if doc and ' '.join(doc.splitlines()[0].split()) == sentence:
            matches.append(node)
    offsets = [0]
    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    def anchor(node: Any) -> int:
        return offsets[node.lineno - 1]
    def doc_anchor(node: Any) -> int:
        return offsets[node.body[0].lineno - 1]
    return {
        'schema': 'newera-python-docstring-proxy-audit-v1',
        'same_first_line_declarations': len(matches),
        'ranges': [{
            'contains_target_declaration_line': start <= anchor(target) < end,
            'contains_target_docstring_line': start <= doc_anchor(target) < end,
            'matching_declaration_lines': sum(start <= anchor(node) < end for node in matches),
            'matching_docstring_lines': sum(start <= doc_anchor(node) < end for node in matches),
        } for start, end in ranges],
        'interpretation': 'structural proxy only; no semantic relevance or authorization verification',
    }


def paired_evidence_order_metrics(suite: dict[str, Any]) -> dict[str, Any]:
    """Compare paired within-record rankings on frozen development labels.

    The caller supplies already-authorized, independently labeled IDs. This
    function does not read source content or establish authorization/semantics.
    """
    if (not isinstance(suite, dict) or suite.get("schema") != "newera-evidence-order-paired-dev-v1"
            or suite.get("split") != "development" or not isinstance(suite.get("cases"), list)
            or not 1 <= len(suite["cases"]) <= 2000):
        raise ValueError("evidence-order evaluation requires a bounded development suite")
    case_ids: set[str] = set()
    groups: list[str] = []
    baseline_rr: list[float] = []
    candidate_rr: list[float] = []
    baseline_top: list[float] = []
    candidate_top: list[float] = []
    missing_gold = 0
    for case in suite["cases"]:
        if not isinstance(case, dict):
            raise ValueError("evaluation case must be an object")
        case_id, group = case.get("case_id"), case.get("source_group")
        if (not isinstance(case_id, str) or not case_id or len(case_id) > 256 or case_id in case_ids
                or not isinstance(group, str) or not group or len(group) > 256):
            raise ValueError("case IDs must be unique and source groups nonempty")
        case_ids.add(case_id)
        groups.append(group)
        before, after, gold = (case.get(name) for name in ("baseline", "candidate", "gold_chunks"))
        for values in (before, after, gold):
            if (not isinstance(values, list) or len(values) > 512
                    or any(not isinstance(item, str) or not item or len(item) > 512 for item in values)
                    or len(values) != len(set(values))):
                raise ValueError("rankings and labels must be bounded lists of unique chunk IDs")
        if not gold or set(before) != set(after):
            raise ValueError("each case needs nonempty labels and matching paired evidence sets")
        target = set(gold)
        missing_gold += not bool(target.intersection(before))
        def reciprocal(ranking: list[str]) -> float:
            return next((1.0 / i for i, value in enumerate(ranking, 1) if value in target), 0.0)
        left, right = reciprocal(before), reciprocal(after)
        baseline_rr.append(left)
        candidate_rr.append(right)
        baseline_top.append(float(left == 1.0))
        candidate_top.append(float(right == 1.0))
    n = len(baseline_rr)
    paired = [right - left for left, right in zip(baseline_rr, candidate_rr, strict=True)]
    top_deltas = [right - left for left, right in zip(baseline_top, candidate_top, strict=True)]
    result: dict[str, Any] = {
        "schema": "newera-evidence-order-paired-metrics-v1", "split": "development", "cases": n,
        "source_group_count": len(set(groups)), "gold_absent_from_evidence_cases": missing_gold,
        "baseline_first_hit_count": int(sum(baseline_top)), "candidate_first_hit_count": int(sum(candidate_top)),
        "first_hit_improved": sum(value > 0 for value in top_deltas),
        "first_hit_regressed": sum(value < 0 for value in top_deltas),
        "first_hit_unchanged": sum(value == 0 for value in top_deltas),
        "baseline_mrr": sum(baseline_rr) / n, "candidate_mrr": sum(candidate_rr) / n,
        "mrr_delta": sum(paired) / n,
        "evidence_set_protection": "identical_per_case",
        "interpretation": "user-supplied development labels; no authorization or semantic verification",
    }
    result["grouped_mrr_delta_interval"] = (grouped_paired_bootstrap(
        candidate_rr, baseline_rr, groups, seed=41, replicates=1000) if len(set(groups)) >= 2 else None)
    return result


def paired_partial_first_hit_bounds(suite: dict[str, Any]) -> dict[str, Any]:
    """Bound paired top-1 change, sharing each unknown judgment within a case.

    Bounds concern supplied evidence sets and judgments, not authorization or
    semantic correctness. Judgments may legitimately differ between queries.
    """
    from itertools import product

    if (not isinstance(suite, dict) or suite.get('schema') != 'newera-evidence-paired-partial-dev-v1'
            or suite.get('split') != 'development' or not isinstance(suite.get('cases'), list)
            or not 1 <= len(suite['cases']) <= 2000):
        raise ValueError('paired partial judgments require a bounded development suite')
    case_ids: set[str] = set()
    lows: list[int] = []
    highs: list[int] = []
    for case in suite['cases']:
        if not isinstance(case, dict):
            raise ValueError('case must be an object')
        case_id = case.get('case_id')
        if not isinstance(case_id, str) or not case_id or len(case_id) > 256 or case_id in case_ids:
            raise ValueError('case IDs must be unique nonempty strings')
        case_ids.add(case_id)
        before, after, positive, negative = (case.get(key) for key in
                                              ('baseline', 'candidate', 'relevant', 'irrelevant'))
        for values in (before, after, positive, negative):
            if (not isinstance(values, list) or len(values) > 512
                    or any(not isinstance(v, str) or not v or len(v) > 512 for v in values)
                    or len(values) != len(set(values))):
                raise ValueError('rankings and judgments must contain bounded unique IDs')
        if set(before) != set(after):
            raise ValueError('paired rankings must contain the same evidence set')
        positive_set, negative_set = set(positive), set(negative)
        if positive_set & negative_set:
            raise ValueError('a chunk cannot be both relevant and irrelevant')
        first_before = before[0] if before else None
        first_after = after[0] if after else None
        unknown = sorted({item for item in (first_before, first_after)
                          if item is not None and item not in positive_set and item not in negative_set})
        deltas = []
        for values in product((False, True), repeat=len(unknown)):
            assignment = dict(zip(unknown, values, strict=True))
            def relevant(item: str | None) -> int:
                return int(item in positive_set or assignment.get(item, False))
            deltas.append(relevant(first_after) - relevant(first_before))
        lows.append(min(deltas))
        highs.append(max(deltas))
    n = len(case_ids)
    return {'schema': 'newera-evidence-paired-partial-first-hit-v1', 'split': 'development',
            'cases': n, 'first_hit_delta_lower': sum(lows) / n, 'first_hit_delta_upper': sum(highs) / n,
            'proven_improved_cases': sum(low > 0 for low in lows),
            'proven_regressed_cases': sum(high < 0 for high in highs),
            'proven_unchanged_cases': sum(low == high == 0 for low, high in zip(lows, highs, strict=True)),
            'ambiguous_cases': sum(low != high for low, high in zip(lows, highs, strict=True)),
            'evidence_set_protection': 'identical_per_case',
            'interpretation': 'exact paired bounds conditional on supplied judgments; no semantic verification'}


def partial_judgment_metrics(suite: dict[str, Any], *, k: int = 5) -> dict[str, Any]:
    """Bound hit and reciprocal rank when some returned chunks lack judgments.

    Supplied judgments are not verified. Unjudged returned chunks may be relevant
    or irrelevant; absent results are not assumed to have been returned.
    """
    if (not isinstance(suite, dict) or suite.get('schema') != 'newera-evidence-partial-judgment-dev-v1'
            or suite.get('split') != 'development' or not isinstance(suite.get('cases'), list)
            or not 1 <= len(suite['cases']) <= 2000 or type(k) is not int or not 1 <= k <= 512):
        raise ValueError('partial judgments require a bounded development suite and cutoff')
    ids: set[str] = set()
    hit_lower = hit_upper = rr_lower = rr_upper = 0.0
    unjudged_cases = absent_positive = 0
    for case in suite['cases']:
        if not isinstance(case, dict):
            raise ValueError('case must be an object')
        case_id = case.get('case_id')
        if not isinstance(case_id, str) or not case_id or len(case_id) > 256 or case_id in ids:
            raise ValueError('case IDs must be unique nonempty strings')
        ids.add(case_id)
        ranking, positive, negative = (case.get(key) for key in ('ranking', 'relevant', 'irrelevant'))
        for values in (ranking, positive, negative):
            if (not isinstance(values, list) or len(values) > 512
                    or any(not isinstance(v, str) or not v or len(v) > 512 for v in values)
                    or len(values) != len(set(values))):
                raise ValueError('ranking and judgments must contain bounded unique IDs')
        positive_set, negative_set = set(positive), set(negative)
        if positive_set & negative_set:
            raise ValueError('a chunk cannot be both relevant and irrelevant')
        unjudged = set(ranking) - positive_set - negative_set
        unjudged_cases += bool(unjudged)
        absent_positive += bool(positive_set) and not bool(positive_set.intersection(ranking))
        top = ranking[:k]
        known_rank = next((i for i, item in enumerate(top, 1) if item in positive_set), None)
        possible_rank = next((i for i, item in enumerate(top, 1) if item not in negative_set), None)
        hit_lower += known_rank is not None
        hit_upper += possible_rank is not None
        rr_lower += 1 / known_rank if known_rank else 0
        rr_upper += 1 / possible_rank if possible_rank else 0
    count = len(ids)
    return {'schema': 'newera-evidence-partial-judgment-metrics-v1', 'split': 'development',
            'cases': count, 'k': k, 'cases_with_unjudged_returned': unjudged_cases,
            'cases_with_known_positive_absent': absent_positive,
            'hit_at_k_lower': hit_lower / count, 'hit_at_k_upper': hit_upper / count,
            'mrr_at_k_lower': rr_lower / count, 'mrr_at_k_upper': rr_upper / count,
            'interpretation': 'bounds conditional on supplied judgments; no authorization or semantic verification'}


def retrieval_metrics(rankings: list[list[str]], gold_sets: list[set[str]], *, k: int = 5) -> dict[str, float]:
    """Score judged queries; empty gold means unjudged, never an all-negative label.

    Duplicate result identities are invalid even outside the cutoff. Missing
    results on judged queries remain zero-scored in the denominator.
    """
    if (not isinstance(rankings, list) or not isinstance(gold_sets, list)
            or len(rankings) != len(gold_sets) or not rankings
            or isinstance(k, bool) or not isinstance(k, int) or k < 1):
        raise ValueError("retrieval evaluation requires paired nonempty rankings and gold sets")
    hits, reciprocal, ndcg, precision, recall = [], [], [], [], []
    unjudged = 0
    gold_absent = 0
    for ranking, gold in zip(rankings, gold_sets, strict=True):
        if (not isinstance(ranking, list) or not isinstance(gold, set)
                or any(not isinstance(item, str) or not item for item in ranking)
                or any(not isinstance(item, str) or not item for item in gold)
                or len(ranking) != len(set(ranking))):
            raise ValueError("rankings require unique nonempty IDs and gold labels must be sets of nonempty IDs")
        if not gold:
            unjudged += 1
            continue
        top = ranking[:k]
        relevant = [index for index, item in enumerate(top, 1) if item in gold]
        gold_absent += not bool(gold.intersection(ranking))
        hits.append(float(bool(relevant)))
        reciprocal.append(1.0 / relevant[0] if relevant else 0.0)
        dcg = sum(1.0 / math.log2(index + 1) for index in relevant)
        ideal = sum(1.0 / math.log2(index + 1) for index in range(1, min(len(gold), k) + 1))
        ndcg.append(dcg / ideal if ideal else 0.0)
        precision.append(len(relevant) / k)
        recall.append(len(relevant) / len(gold))
    if not hits:
        raise ValueError("evaluation set has no answerable retrieval tasks")
    def mean(values: list[float]) -> float:
        return sum(values) / len(values)

    return {"n": float(len(hits)), "total_queries": float(len(rankings)),
            "unjudged_queries": float(unjudged), "gold_absent_from_ranking": float(gold_absent),
            "hit_at_k": mean(hits), "mrr_at_k": mean(reciprocal),
            "ndcg_at_k": mean(ndcg), "precision_at_k": mean(precision),
            "recall_at_k": mean(recall), "k": float(k)}


def grouped_paired_bootstrap(left: list[float], right: list[float], groups: list[str], *,
                             seed: int = 41, replicates: int = 4000,
                             alpha: float = 0.05) -> dict[str, float | int]:
    if not (len(left) == len(right) == len(groups)) or not left:
        raise ValueError("paired bootstrap inputs must be same-length and nonempty")
    if replicates < 100 or not 0 < alpha < 1:
        raise ValueError("bootstrap settings are outside the registered range")
    per_group: dict[str, list[float]] = defaultdict(list)
    for lhs, rhs, group in zip(left, right, groups, strict=True):
        per_group[group].append(lhs - rhs)
    group_names = sorted(per_group)
    if len(group_names) < 2:
        raise ValueError("grouped uncertainty requires at least two independent groups")
    observed = sum(sum(values) for values in per_group.values()) / sum(map(len, per_group.values()))
    rng = random.Random(seed)
    draws = []
    for _ in range(replicates):
        sampled = [rng.choice(group_names) for _ in group_names]
        values = [item for group in sampled for item in per_group[group]]
        draws.append(sum(values) / len(values))
    draws.sort()
    low_index = max(0, math.floor((alpha / 2) * replicates))
    high_index = min(replicates - 1, math.ceil((1 - alpha / 2) * replicates) - 1)
    return {"group_count": len(group_names), "task_count": len(left),
            "mean_paired_difference": observed, "ci_low": draws[low_index],
            "ci_high": draws[high_index], "replicates": replicates, "seed": seed}


def summarize_latency(traces: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-request wall-clock quantiles from complete traces, never from divided batches."""
    if not traces:
        raise ValueError("latency summary requires request traces")
    values = []
    for trace in traces:
        total = trace.get("end_to_end_wall_ms")
        if not isinstance(total, (int, float)) or total < 0:
            raise ValueError("each trace needs a nonnegative per-request end-to-end wall time")
        values.append(float(total))
    ordered = sorted(values)
    def nearest(quantile: float) -> float:
        return ordered[max(0, math.ceil(quantile * len(ordered)) - 1)]

    return {"n": len(values), "p50_ms": nearest(0.5), "p95_ms": nearest(0.95),
            "mean_ms": sum(values) / len(values), "max_ms": ordered[-1],
            "timing_unit": "per-request measured wall clock"}


def main() -> int:
    import argparse
    import hashlib
    import json
    import os
    import re
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Evaluate a frozen paired evidence-order development suite")
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--suite-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, default=5, help="cutoff for partial-judgment suites")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{64}", args.suite_sha256):
        parser.error("--suite-sha256 must be a lowercase SHA-256")
    with args.suite.open("rb") as stream:
        raw = stream.read(8 * 1024 * 1024 + 1)
    if len(raw) > 8 * 1024 * 1024 or hashlib.sha256(raw).hexdigest() != args.suite_sha256:
        raise PermissionError("suite is oversized or differs from its frozen digest")
    suite = json.loads(raw)
    schema = suite.get('schema') if isinstance(suite, dict) else None
    if schema == 'newera-evidence-partial-judgment-dev-v1':
        report = partial_judgment_metrics(suite, k=args.k)
    elif schema == 'newera-evidence-paired-partial-dev-v1':
        report = paired_partial_first_hit_bounds(suite)
    else:
        report = paired_evidence_order_metrics(suite)
    report["suite_sha256"] = args.suite_sha256
    output = (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(output)
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps({"status": "complete", "cases": report["cases"], "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
