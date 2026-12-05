"""Bounded development evaluation of lexical versus exact-symbol record retrieval."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from ...policy.contract import Purpose, decide_access, local_reviewer_id
from ...provenance.identity import stable_id
from ...runtime.store import GovernanceStore
from ..search.dependencies import FIXED_INPUTS
from ..search.fusion import RetrievalPolicy
from ..catalog.scoped_snapshot import (RESEARCH_ONLY_PREFIX, SCHEMA, UI_STYLE_PATH, _build_current_scope_projection,
                                      build_scoped_snapshot, scoped_catalog)
from ..search.symbol import extract_symbol, is_symbol_literal, search_symbol


_PYTHON_DEFINITION = re.compile(r"(?m)^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)")
_RUST_DEFINITION = re.compile(
    r'(?m)^\s*(?:(?:pub(?:\s*\([^)]*\))?|async|unsafe|default|const|extern(?:\s+"[^"]+")?)\s+)+'
    r'(?:fn|struct|enum|trait|type|static|mod)\s+([A-Za-z_]\w*)'
)
_RUST_MACRO_DEFINITION = re.compile(r"(?m)^\s*macro_rules!\s+([A-Za-z_]\w*)")


def _load(path: Path, limit: int = 4 * 1024 * 1024) -> tuple[dict[str, Any], str]:
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("evaluation input exceeds its size limit")
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError("evaluation input must be an object")
    return value, hashlib.sha256(data).hexdigest()


def _paired_rank_metrics(rows: list[dict[str, Any]], baseline_key: str, candidate_key: str) -> dict[str, Any]:
    """Compare the same cases; a missing target has zero reciprocal rank."""
    better = worse = tied = gained_top1 = lost_top1 = 0
    reciprocal_delta = 0.0
    for row in rows:
        baseline, candidate = row[baseline_key], row[candidate_key]
        def reciprocal(rank: int | None) -> float:
            if rank is None:
                return 0.0
            if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
                raise ValueError("rank must be a positive integer or null")
            return 1.0 / rank
        before, after = reciprocal(baseline), reciprocal(candidate)
        better += after > before
        worse += after < before
        tied += after == before
        gained_top1 += baseline != 1 and candidate == 1
        lost_top1 += baseline == 1 and candidate != 1
        reciprocal_delta += after - before
    return {"denominator": len(rows), "improved": better, "regressed": worse, "unchanged": tied,
            "gained_hit_at_1": gained_top1, "lost_hit_at_1": lost_top1,
            "mean_reciprocal_rank_delta": reciprocal_delta / len(rows) if rows else None}


def _percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _multi_target_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"denominator": 0, "complete_record_evidence_at_10": None,
                "mean_record_recall_at_1": None, "mean_record_recall_at_5": None,
                "mean_record_recall_at_10": None, "mean_ndcg_at_10": None}
    return {
        "denominator": len(rows),
        "complete_record_evidence_at_10": sum(row["record_evidence_complete_at_10"] for row in rows) / len(rows),
        "complete_record_evidence_cases": sum(row["record_evidence_complete_at_10"] for row in rows),
        "mean_record_recall_at_1": sum(row["record_recall_at_1"] for row in rows) / len(rows),
        "mean_record_recall_at_5": sum(row["record_recall_at_5"] for row in rows) / len(rows),
        "mean_record_recall_at_10": sum(row["record_recall_at_10"] for row in rows) / len(rows),
        "mean_ndcg_at_10": sum(row["record_ndcg_at_10"] for row in rows) / len(rows),
    }


def _graded_relevance_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    labeled = [row for row in rows if "graded_record_ndcg_at_10" in row]
    if not labeled:
        return {"denominator": 0, "mean_ndcg_at_10": None, "judged_candidates": 0,
                "judged_candidates_returned": 0, "mean_candidate_recall": None}
    candidate_total = sum(row["judged_candidate_count"] for row in labeled)
    returned_total = sum(row["judged_candidates_returned"] for row in labeled)
    return {
        "denominator": len(labeled),
        "mean_ndcg_at_10": sum(row["graded_record_ndcg_at_10"] for row in labeled) / len(labeled),
        "judged_candidates": candidate_total,
        "judged_candidates_returned": returned_total,
        "mean_candidate_recall": sum(row["judged_candidate_recall"] for row in labeled) / len(labeled),
        "gain": "2^relevance-1; relevance grades are finite numeric values in [0, 3]",
    }


def _snapshot_scope_matches(snapshot: dict[str, Any], current: dict[str, Any]) -> bool:
    """Compare current dependencies while preserving the original full snapshot identity."""
    def core(value: dict[str, Any]) -> dict[str, Any]:
        return {key: item for key, item in value.items() if key not in {"snapshot_id", "created_at_utc"}}

    original_core, current_core = core(snapshot), core(current)
    if stable_id("snapshot", original_core) != snapshot.get("snapshot_id"):
        return False
    scoped_registry = original_core.get("registry_scope_sha256")
    if scoped_registry is not None and (original_core.get("registry_scope_contract") != "selected_datasets_and_globals_v1"
            or current_core.get("registry_scope_contract") != "selected_datasets_and_globals_v1"
            or not isinstance(scoped_registry, str)
            or not re.fullmatch(r"[0-9a-f]{64}", scoped_registry)
            or current_core.get("registry_scope_sha256") != scoped_registry):
        return False
    if scoped_registry is None:
        # Legacy snapshots retain the original full-registry fence.
        if "registry_scope_contract" in original_core:
            return False
        current_core.pop("registry_scope_sha256", None)
        current_core.pop("registry_scope_contract", None)
    for value in (original_core, current_core):
        deps = value.get("dependencies")
        if (not isinstance(deps, list) or any(not isinstance(dep, dict) or not isinstance(dep.get("path"), str)
                                              for dep in deps)):
            return False
        paths = [dep["path"] for dep in deps]
        if len(paths) != len(set(paths)):
            return False
        if scoped_registry is not None:
            registry = [dep for dep in deps if dep["path"] == FIXED_INPUTS[0]]
            if (len(registry) != 1 or registry[0].get("exists") is not True
                    or registry[0].get("sha256") != value.get("registry_sha256")):
                return False
            value.pop("registry_sha256", None)
        value["dependencies"] = [dict(dep) for dep in deps if not dep["path"].startswith(RESEARCH_ONLY_PREFIX)
                                 and not (scoped_registry is not None and dep["path"] == FIXED_INPUTS[0])]
    old_ui = next((entry for entry in original_core["dependencies"] if entry["path"] == UI_STYLE_PATH), None)
    new_ui = next((entry for entry in current_core["dependencies"] if entry["path"] == UI_STYLE_PATH), None)
    old_assets = old_ui.get("assets_fence") if old_ui else None
    old_fence = old_ui.get("style_fence") if old_ui else None
    if old_assets is not None:
        new_assets = new_ui.get("assets_fence") if new_ui else None
        def valid_assets(value: Any) -> bool:
            return (isinstance(value, dict) and set(value) == {"version", "sha256"}
                    and value["version"] == "ui-static-assets-v1" and isinstance(value["sha256"], str)
                    and bool(re.fullmatch(r"[0-9a-f]{64}", value["sha256"])))
        if (not valid_assets(old_assets) or not valid_assets(new_assets)
                or old_ui.get("exists") is not True or new_ui.get("exists") is not True):
            return False
        old_ui["sha256"], new_ui["sha256"] = old_assets["sha256"], new_assets["sha256"]
        for entry in (old_ui, new_ui):
            entry.pop("assets_fence", None)
            entry.pop("style_fence", None)
    elif old_fence is None:
        # Existing snapshots have no style proof and retain strict full-file equality.
        if new_ui is not None:
            new_ui.pop("style_fence", None)
            new_ui.pop("assets_fence", None)
    else:
        new_fence = new_ui.get("style_fence") if new_ui else None
        if new_ui is not None:
            new_ui.pop("assets_fence", None)
        def valid_fence(value: Any) -> bool:
            return (isinstance(value, dict) and set(value) == {"version", "sha256"}
                    and value["version"] == "ui-style-literal-v1" and isinstance(value["sha256"], str)
                    and bool(re.fullmatch(r"[0-9a-f]{64}", value["sha256"])))
        if not valid_fence(old_fence) or not valid_fence(new_fence) or old_ui.get("exists") is not True or new_ui.get("exists") is not True:
            return False
        old_ui["sha256"], new_ui["sha256"] = old_fence["sha256"], new_fence["sha256"]
        old_ui.pop("style_fence")
        new_ui.pop("style_fence")
    return original_core == current_core


def _scope(root: Path, database: Path, snapshot: dict[str, Any], store: GovernanceStore) -> tuple[list, list[str]]:
    scope = snapshot.get("scope", {})
    if snapshot.get("schema") != SCHEMA or scope.get("purpose") != "audit_content_review" or scope.get("split") != "train":
        raise PermissionError("symbol evaluation requires a scoped audit/train snapshot")
    datasets, record_ids = scope.get("dataset_ids"), scope.get("record_ids")
    current = _build_current_scope_projection(root, database, dataset_ids=datasets, record_ids=record_ids)
    if not _snapshot_scope_matches(snapshot, current):
        raise PermissionError("evaluation snapshot is stale")
    inventory, _ = scoped_catalog(root, datasets)
    catalog = {item["id"]: item for item in inventory["datasets"]}
    records = [row for start in range(0, len(record_ids), 100)
               for row in store.searchable_records(set(datasets), record_ids=record_ids[start:start + 100])]
    decisions = [decide_access({**row, "content_access": catalog[row["dataset_id"]]["content_access"],
                                "dataset_access_valid_until": catalog[row["dataset_id"]]["access_valid_until"]},
                               {}, Purpose.AUDIT_CONTENT_REVIEW, split="train", reviewer_id=local_reviewer_id())
                 for row in records]
    allowed = store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)
    if set(allowed) != set(record_ids) or store.generation() != snapshot["governance_database"]["generation"]:
        raise PermissionError("evaluation scope is not fully authorized or current")
    return decisions, record_ids


def build_suite(root: Path, database: Path, snapshot: dict[str, Any], *, contextual: bool = False,
                chinese_context: bool = False) -> dict[str, Any]:
    """Select unique Python and Rust definition literals in an authorized development scope."""
    if contextual and chinese_context:
        raise ValueError("choose one contextual template")
    with GovernanceStore(database, read_only=True) as store:
        decisions, record_ids = _scope(root, database, snapshot, store)
        version = int(store.connection.execute("PRAGMA data_version").fetchone()[0])
        store._set_authorized_scope(store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value))
        rows = store.connection.execute(
            "SELECT c.record_stable_id,c.content FROM chunks c "
            "JOIN governance_authorized_scope s ON s.record_id=c.record_stable_id "
            "AND s.dataset_id=c.dataset_id AND s.split=c.split WHERE c.revoked=0 ORDER BY c.record_stable_id,c.start_char,c.id"
        )
        contents: dict[str, list[str]] = defaultdict(list)
        definitions: dict[str, set[str]] = defaultdict(set)
        size = 0
        for record_id, content in rows:
            size += len(content)
            if size > 8 * 1024 * 1024:
                raise ValueError("development scope exceeds its content budget")
            contents[record_id].append(content)
            for pattern in (_PYTHON_DEFINITION, _RUST_DEFINITION, _RUST_MACRO_DEFINITION):
                for symbol in pattern.findall(content):
                    if is_symbol_literal(symbol):
                        definitions[symbol].add(record_id)
        by_record: dict[str, list[str]] = defaultdict(list)
        for symbol, owners in definitions.items():
            if len(owners) == 1 and sum(any(symbol in text for text in texts) for texts in contents.values()) == 1:
                by_record[next(iter(owners))].append(symbol)
        def explicit_target(symbol: str) -> str:
            return symbol if extract_symbol(f"find definition of {symbol}") == symbol else f"`{symbol}`"

        cases = [{"query": f"find definition of {explicit_target(symbol)}", "symbol": symbol, "target_record_id": record_id}
                 for record_id in sorted(by_record) for symbol in sorted(by_record[record_id])[:6]]
        if not cases or len(cases) > 100:
            raise ValueError("development suite needs 1-100 bounded cases")
        if contextual or chinese_context:
            enriched = []
            for case in cases:
                distractor = next((item["symbol"] for item in cases
                                   if item["target_record_id"] != case["target_record_id"]), None)
                if distractor is not None:
                    target = explicit_target(case["symbol"])
                    query = (f"在 {distractor} 的上下文中，查找 {target} 的定义" if chinese_context else
                             f"in context of {distractor}, find definition of {target}")
                    enriched.append({**case, "query": query})
            cases = enriched
            if not cases:
                raise ValueError("contextual cases require at least two target records")
        if (store.generation() != snapshot["governance_database"]["generation"]
                or int(store.connection.execute("PRAGMA data_version").fetchone()[0]) != version
                or set(store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)) != set(record_ids)):
            raise PermissionError("evaluation scope changed while constructing cases")
    if build_scoped_snapshot(root, database, dataset_ids=snapshot["scope"]["dataset_ids"],
                             record_ids=record_ids)["snapshot_id"] != snapshot["snapshot_id"]:
        raise PermissionError("evaluation snapshot changed while constructing cases")
    return {"schema": "newera-symbol-development-suite-v1", "snapshot_id": snapshot["snapshot_id"],
            "cases": cases, "scope_record_count": len(record_ids),
            "gold_method": "definition-regex; literal unique across scope records", "split": "development-only",
            "template": "chinese_context" if chinese_context else "context_before_target" if contextual else "single_symbol"}


def evaluate(root: Path, database: Path, snapshot: dict[str, Any], suite: dict[str, Any]) -> dict[str, Any]:
    """Compare FTS and exact-first rankings; no neural model is run by this experiment."""
    cases = suite.get("cases")
    if (suite.get("schema") != "newera-symbol-development-suite-v1" or suite.get("snapshot_id") != snapshot.get("snapshot_id")
            or not isinstance(cases, list) or not 1 <= len(cases) <= 100):
        raise ValueError("development suite does not match the scoped snapshot")
    with GovernanceStore(database, read_only=True) as store:
        decisions, record_ids = _scope(root, database, snapshot, store)
        version = int(store.connection.execute("PRAGMA data_version").fetchone()[0])
        results = []
        for case in cases:
            if (not isinstance(case, dict) or not isinstance(case.get("query"), str)
                    or not is_symbol_literal(case.get("symbol"))
                    or case["symbol"] not in case["query"]
                    or case.get("target_record_id") not in record_ids):
                raise ValueError("development case is outside the frozen scope")
            lexical = store.search(case["query"], decisions=decisions, purpose=Purpose.AUDIT_CONTENT_REVIEW, limit=100)
            extracted = extract_symbol(case["query"])
            exact = (search_symbol(store, extracted, decisions=decisions,
                                   purpose=Purpose.AUDIT_CONTENT_REVIEW, limit=100) if extracted else [])
            def record_order(hits):
                return list(dict.fromkeys(hit["record_stable_id"] for hit in hits))
            baseline = record_order(lexical)
            candidate = list(dict.fromkeys([*record_order(exact), *baseline]))
            target = case["target_record_id"]
            def rank(order):
                return order.index(target) + 1 if target in order else None
            results.append({"query_sha256": hashlib.sha256(case["query"].encode()).hexdigest(),
                            "baseline_rank": rank(baseline), "candidate_rank": rank(candidate)})
        if (store.generation() != snapshot["governance_database"]["generation"]
                or int(store.connection.execute("PRAGMA data_version").fetchone()[0]) != version
                or set(store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)) != set(record_ids)):
            raise PermissionError("evaluation scope changed during retrieval")
    if build_scoped_snapshot(root, database, dataset_ids=snapshot["scope"]["dataset_ids"],
                             record_ids=record_ids)["snapshot_id"] != snapshot["snapshot_id"]:
        raise PermissionError("evaluation snapshot changed during retrieval")
    def metrics(key):
        ranks = [row[key] for row in results]
        return {"hit_at_1": sum(rank == 1 for rank in ranks), "hit_at_3": sum(rank is not None and rank <= 3 for rank in ranks),
                "reciprocal_rank_sum": sum(1 / rank for rank in ranks if rank is not None), "denominator": len(ranks)}
    return {"schema": "newera-symbol-development-evaluation-v1", "snapshot_id": snapshot["snapshot_id"],
            "baseline": metrics("baseline_rank"), "exact_first": metrics("candidate_rank"), "cases": results,
            "limitations": ["development-only literal definitions; not an independent or representative relevance benchmark",
                            "FTS and exact-first only; this does not evaluate the neural hybrid ranking"]}


def evaluate_published_hybrid(root: Path, database: Path, snapshot: dict[str, Any], suite: dict[str, Any],
                              embedder: Any) -> dict[str, Any]:
    """Compare persistent scoped hybrid against lexical and exact-first baselines."""
    from .dense_check import search_scoped_hybrid_generations

    cases = suite.get("cases")
    scope = snapshot.get("scope", {})
    if (suite.get("schema") != "newera-symbol-development-suite-v1" or not isinstance(cases, list)
            or not 1 <= len(cases) <= 100 or not isinstance(scope, dict)):
        raise ValueError("a bounded frozen development suite and snapshot are required")
    metrics_by_variant: dict[str, list[dict[str, Any]]] = {"contextual": [], "single_symbol": []}
    with GovernanceStore(database, read_only=True) as store:
        decisions, record_ids = _scope(root, database, snapshot, store)
        version = int(store.connection.execute("PRAGMA data_version").fetchone()[0])
        for case in cases:
            if (not isinstance(case, dict) or not isinstance(case.get("query"), str)
                    or not is_symbol_literal(case.get("symbol"))
                    or extract_symbol(case["query"]) != case["symbol"] or case.get("target_record_id") not in record_ids):
                raise ValueError("development case is outside the scoped definition contract")
            for variant, query in (("contextual", case["query"]),
                                   ("single_symbol", f"find definition of {case['symbol']}")):
                _scope(root, database, snapshot, store)
                legacy = store.search(query, decisions=decisions, purpose=Purpose.AUDIT_CONTENT_REVIEW, limit=100)
                exact = search_symbol(store, case["symbol"], decisions=decisions,
                                      purpose=Purpose.AUDIT_CONTENT_REVIEW, limit=100)
                hybrid = search_scoped_hybrid_generations(store, snapshot, query, decisions=decisions,
                                                         embedder=embedder, limit=100,
                                                         lexical_per_record=20, dense_candidates=100)
                def order(hits):
                    return list(dict.fromkeys(hit["record_stable_id"] for hit in hits))
                lexical_ids = order(legacy)
                exact_ids = list(dict.fromkeys([*order(exact), *lexical_ids]))
                hybrid_ids = order(hybrid)
                target = case["target_record_id"]
                def rank(items):
                    return items.index(target) + 1 if target in items else None
                metrics_by_variant[variant].append({"query_sha256": hashlib.sha256(query.encode()).hexdigest(),
                    "target_record_id": target, "lexical_rank": rank(lexical_ids),
                    "exact_first_rank": rank(exact_ids), "hybrid_rank": rank(hybrid_ids)})
        if (store.generation() != snapshot["governance_database"]["generation"]
                or int(store.connection.execute("PRAGMA data_version").fetchone()[0]) != version
                or set(store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)) != set(record_ids)):
            raise PermissionError("evaluation scope changed during retrieval")
        _scope(root, database, snapshot, store)

    def metrics(rows, key):
        ranks = [row[key] for row in rows]
        return {"denominator": len(ranks), "hit_at_1": sum(rank == 1 for rank in ranks),
                "hit_at_3": sum(rank is not None and rank <= 3 for rank in ranks),
                "mrr": sum(1 / rank for rank in ranks if rank is not None) / len(ranks)}
    aggregate = {variant: {name: metrics(rows, key) for name, key in
                           (("lexical", "lexical_rank"), ("exact_first", "exact_first_rank"),
                            ("scoped_hybrid", "hybrid_rank"))}
                 for variant, rows in metrics_by_variant.items()}
    return {"schema": "newera-published-hybrid-development-v1", "status": "pass",
            "snapshot_id": snapshot["snapshot_id"], "scope_records": len(record_ids),
            "metrics": aggregate, "cases": metrics_by_variant,
            "paired_comparisons": {variant: {
                "hybrid_vs_lexical": _paired_rank_metrics(rows, "lexical_rank", "hybrid_rank"),
                "hybrid_vs_exact_first": _paired_rank_metrics(rows, "exact_first_rank", "hybrid_rank"),
            } for variant, rows in metrics_by_variant.items()},
            "status_scope": "evaluation_execution_only", "quality_qualification": "not_evaluated",
            "limitations": ["development-only template queries and record-level gold",
                            "no independent confirmation or training-effect claim"]}


def _validate_gold_chunks(store: GovernanceStore, snapshot: dict[str, Any], gold_records: list[str],
                          gold_chunks: Any) -> set[str] | None:
    """Bind optional labeled chunk IDs to the active generations of authorized gold records."""
    if gold_chunks is None:
        return None
    if (not isinstance(gold_chunks, list) or not 1 <= len(gold_chunks) <= 32
            or any(not isinstance(item, str) or not item or len(item) > 512 for item in gold_chunks)
            or len(set(gold_chunks)) != len(gold_chunks)):
        raise ValueError("gold chunk labels must contain 1-32 unique identifiers")
    generations = {entry["record_id"]: entry["generation_id"] for entry in snapshot.get("lexical_generations", [])}
    placeholders = ",".join("?" for _ in gold_chunks)
    rows = store.connection.execute(
        "SELECT c.id, g.record_id, g.id FROM product_lexical_chunks c "
        "JOIN product_lexical_generations g ON g.id=c.generation_id "
        "JOIN product_lexical_active a ON a.generation_id=g.id AND a.record_id=g.record_id "
        f"WHERE g.state='active' AND c.id IN ({placeholders})", gold_chunks).fetchall()
    valid = {row[0] for row in rows if row[1] in gold_records and generations.get(row[1]) == row[2]}
    if valid != set(gold_chunks) or len(rows) != len(valid):
        raise PermissionError("gold chunks are outside the current authorized gold generations")
    return valid


def evaluate_natural_language(root: Path, database: Path, snapshot: dict[str, Any], suite: dict[str, Any],
                              embedder: Any) -> dict[str, Any]:
    """Evaluate frozen, externally supplied development judgments in an audit/train scope."""
    from .dense_check import search_scoped_hybrid_generations

    scope = snapshot.get("scope", {})
    cases = suite.get("cases")
    profile_name = suite.get("retrieval_profile", "development_wide_v1")
    compare_reservation = suite.get("compare_lexical_reservation", False)
    compare_query_views = suite.get("compare_domain_query_view", False)
    compare_unique_alias = suite.get("compare_unique_alias_lexical", False)
    compare_first_alias = suite.get("compare_first_unique_alias", False)
    compare_han_path_hint = suite.get("compare_han_path_hint", False)
    compare_consensus = suite.get("compare_lexical_dense_consensus", False)
    compare_combined = suite.get("compare_han_consensus", False)
    compare_headers = suite.get("compare_definition_headers", False)
    compare_source_family = suite.get("compare_source_family", False)
    enable_query_view = suite.get("enable_domain_query_view", False)
    max_chunks_per_record = suite.get("max_chunks_per_record")
    prefer_definition_headers = suite.get("prefer_definition_headers", False)
    profiles = {"development_wide_v1": {"limit": 100, "lexical_per_record": 20, "dense_candidates": 100},
                "product_default_v1": {"limit": 10, "lexical_per_record": 8, "dense_candidates": 50}}
    if (suite.get("schema") != "newera-natural-retrieval-development-v1"
            or suite.get("split") != "development-only" or suite.get("scope") != scope
            or suite.get("governance_generation") != snapshot.get("governance_database", {}).get("generation")
            or not isinstance(cases, list) or not 1 <= len(cases) <= 100
            or any(not isinstance(case, dict) or case.get("case_role", "relevance") not in
                   ("relevance", "exposure_probe") for case in cases)
            or not isinstance(profile_name, str) or profile_name not in profiles
            or not isinstance(compare_reservation, bool) or not isinstance(compare_query_views, bool)
            or not isinstance(compare_unique_alias, bool) or not isinstance(compare_first_alias, bool)
            or not isinstance(compare_han_path_hint, bool)
            or not isinstance(compare_consensus, bool) or (compare_consensus and max_chunks_per_record != 1)
            or not isinstance(compare_combined, bool) or (compare_combined and max_chunks_per_record != 1)
            or not isinstance(compare_headers, bool) or (compare_headers and (max_chunks_per_record != 1 or prefer_definition_headers))
            or not isinstance(compare_source_family, bool)
            or (compare_first_alias and not compare_unique_alias)
            or not isinstance(enable_query_view, bool) or not isinstance(prefer_definition_headers, bool)
            or (prefer_definition_headers and max_chunks_per_record != 1)
            or ("max_chunks_per_record" in suite and (isinstance(max_chunks_per_record, bool)
                or not isinstance(max_chunks_per_record, int) or not 1 <= max_chunks_per_record <= 10))):
        raise ValueError("natural language suite must bind the development scope and generation")
    profile = profiles[profile_name]
    retrieval_policy = RetrievalPolicy.named_profile(
        "scoped_code", candidate_budget=profile["dense_candidates"], result_limit=profile["limit"],
        lexical_per_record_budget=profile["lexical_per_record"],
    )
    if max_chunks_per_record is not None:
        profile = {**profile, "max_chunks_per_record": max_chunks_per_record}
    if prefer_definition_headers:
        profile = {**profile, "prefer_definition_headers": True}
    results = []
    seen = set()
    with GovernanceStore(database, read_only=True) as store:
        # _scope hashes the complete dependency projection (including model and code files).
        # Keep that filesystem-wide check at the evaluation boundary; each query still rechecks
        # database generation/data_version, and the final projection prevents stale results escaping.
        decisions, record_ids = _scope(root, database, snapshot, store)
        version = int(store.connection.execute("PRAGMA data_version").fetchone()[0])
        for case in cases:
            if not isinstance(case, dict):
                raise ValueError("invalid development case")
            query, gold = case.get("query"), case.get("gold_record_ids")
            gold_relevance = case.get("gold_record_relevance")
            if gold_relevance is not None:
                if (not isinstance(gold_relevance, dict) or not 1 <= len(gold_relevance) <= 100
                        or any(not isinstance(record_id, str) or record_id not in record_ids
                               or isinstance(grade, bool) or not isinstance(grade, (int, float))
                               or not 0 <= grade <= 3 or not math.isfinite(grade)
                               for record_id, grade in gold_relevance.items())):
                    raise ValueError("graded relevance labels must bind 1-100 scoped records to finite grades 0-3")
                graded_gold = [record_id for record_id, grade in gold_relevance.items() if grade > 0]
                if gold is None:
                    gold = graded_gold
                elif (not isinstance(gold, list) or any(not isinstance(record_id, str) for record_id in gold)
                      or set(gold) != set(graded_gold)):
                    raise ValueError("binary gold IDs must match records with positive graded relevance")
            alias = case.get("retrieval_alias")
            family, provenance = case.get("task_family"), case.get("label_provenance")
            case_role = case.get("case_role", "relevance")
            source_family = case.get("source_family")
            if (not isinstance(query, str) or not query.strip() or len(query) > 4096 or query in seen
                    or ((compare_han_path_hint or compare_combined) and len(query) > 512)
                    or (alias is not None and (not isinstance(alias, str) or not alias.strip() or len(alias) > 512
                        or alias == query or enable_query_view or compare_query_views))
                    or not isinstance(gold, list) or not 1 <= len(gold) <= 16
                    or any(not isinstance(item, str) or item not in record_ids for item in gold)
                    or len(set(gold)) != len(gold) or not isinstance(family, str) or not family.strip()
                    or len(family) > 128 or not isinstance(provenance, str) or not provenance.strip()
                    or len(provenance) > 1024
                    or (compare_source_family and (not isinstance(source_family, str) or not source_family.strip()
                        or len(source_family) > 128))):
                raise ValueError("development case has invalid query, labels or provenance")
            if compare_source_family:
                for record_id in gold:
                    source_row = store.connection.execute(
                        "SELECT metadata_json FROM records WHERE id=? AND revoked=0", (record_id,)
                    ).fetchone()
                    source_metadata = json.loads(source_row["metadata_json"]) if source_row else None
                    if not isinstance(source_metadata, dict) or source_metadata.get("source_family") != source_family:
                        raise ValueError("gold records must belong to the selected source family")
            seen.add(query)
            labeled_chunks = _validate_gold_chunks(store, snapshot, gold, case.get("gold_chunk_ids"))
            legacy = store.search(query, decisions=decisions, purpose=Purpose.AUDIT_CONTENT_REVIEW, limit=profile["limit"])
            dense_candidates: list[dict[str, Any]] = []
            dense_candidate_summary: dict[str, Any] = {}
            generation_fts_trace: list[dict[str, Any]] = []
            retrieval_started = time.perf_counter()
            hybrid = search_scoped_hybrid_generations(store, snapshot, query, decisions=decisions,
                embedder=embedder, domain_query_view=enable_query_view or compare_query_views,
                _dense_candidate_trace=dense_candidates,
                _candidate_trace_summary=dense_candidate_summary,
                _generation_fts_candidate_trace=generation_fts_trace,
                retrieval_policy=retrieval_policy,
                **({"retrieval_alias": alias} if alias is not None else {}), **profile)
            retrieval_latency_ms = (time.perf_counter() - retrieval_started) * 1000
            family_filtered = (search_scoped_hybrid_generations(store, snapshot, query, decisions=decisions,
                embedder=embedder, source_family=source_family,
                domain_query_view=enable_query_view or compare_query_views, **profile)
                if compare_source_family else None)
            unique_alias = first_alias = None
            alias_durations: dict[str, float] = {}
            if compare_unique_alias and alias is not None:
                order = (["first", "multi"] if len(results) % 2 == 0 else ["multi", "first"]) if compare_first_alias else ["multi"]
                for arm in order:
                    started = time.perf_counter()
                    hits = search_scoped_hybrid_generations(store, snapshot, query, decisions=decisions,
                        embedder=embedder, retrieval_alias=alias, unique_alias_lexical=True,
                        **({"_alias_first_only": True} if arm == "first" else {}), **profile)
                    alias_durations[arm] = (time.perf_counter() - started) * 1000
                    if arm == "first":
                        first_alias = hits
                    else:
                        unique_alias = hits
            without_reservation = (search_scoped_hybrid_generations(store, snapshot, query, decisions=decisions,
                embedder=embedder, reserve_lexical=False, domain_query_view=enable_query_view or compare_query_views,
                **({"retrieval_alias": alias} if alias is not None else {}),
                **profile) if compare_reservation else None)
            without_query_view = (search_scoped_hybrid_generations(store, snapshot, query, decisions=decisions,
                embedder=embedder, domain_query_view=False, **profile) if compare_query_views else None)
            with_han_path_hint = (search_scoped_hybrid_generations(store, snapshot, query, decisions=decisions,
                embedder=embedder, domain_query_view=enable_query_view or compare_query_views, han_path_hint=True,
                **({"retrieval_alias": alias} if alias is not None else {}), **profile) if compare_han_path_hint else None)
            with_consensus = (search_scoped_hybrid_generations(store, snapshot, query, decisions=decisions,
                embedder=embedder, domain_query_view=enable_query_view or compare_query_views,
                prefer_lexical_dense_consensus=True, **({"retrieval_alias": alias} if alias is not None else {}),
                **profile) if compare_consensus else None)
            with_combined = (search_scoped_hybrid_generations(store, snapshot, query, decisions=decisions,
                embedder=embedder, domain_query_view=enable_query_view or compare_query_views, han_path_hint=True,
                prefer_lexical_dense_consensus=True, **({"retrieval_alias": alias} if alias is not None else {}),
                **profile) if compare_combined else None)
            with_headers = (search_scoped_hybrid_generations(store, snapshot, query, decisions=decisions,
                embedder=embedder, domain_query_view=enable_query_view or compare_query_views,
                prefer_definition_headers=True, **({"retrieval_alias": alias} if alias is not None else {}),
                **profile) if compare_headers else None)
            dense = sorted((hit for hit in hybrid if "dense_global" in hit["branch_ranks"]),
                           key=lambda hit: hit["branch_ranks"]["dense_global"])
            generation_fts_scores: dict[str, float] = {}
            for lexical_row in generation_fts_trace:
                generation_fts_scores[lexical_row["record_id"]] = generation_fts_scores.get(
                    lexical_row["record_id"], 0.0
                ) + 1.0 / (60 + lexical_row["within_record_rank"])
            generation_fts_ranked = sorted(generation_fts_scores,
                                           key=lambda record_id: (-generation_fts_scores[record_id], record_id))
            def rank(hits):
                ordered = list(dict.fromkeys(hit["record_stable_id"] for hit in hits))
                return next((i for i, item in enumerate(ordered, 1) if item in gold), None)
            def gold_coverage(hits):
                return len({hit["record_stable_id"] for hit in hits}.intersection(gold))
            ranked_records = list(dict.fromkeys(hit["record_stable_id"] for hit in hybrid))
            relevant_ranks = [rank_index for rank_index, record_id in enumerate(ranked_records, 1) if record_id in gold]
            def record_recall_at(k: int) -> float:
                return len(set(ranked_records[:k]).intersection(gold)) / len(gold)
            dcg_at_10 = sum(1 / math.log2(rank_index + 1) for rank_index in relevant_ranks if rank_index <= 10)
            ideal_relevant = min(len(gold), 10)
            ideal_dcg_at_10 = sum(1 / math.log2(rank_index + 1) for rank_index in range(1, ideal_relevant + 1))
            result = {"query_sha256": hashlib.sha256(query.encode()).hexdigest(), "task_family": family,
                            "case_role": case_role,
                            "legacy_lexical_rank": rank(legacy), "dense_returned_rank": rank(dense),
                            "legacy_returned_record_ids": list(dict.fromkeys(
                                hit["record_stable_id"] for hit in legacy)),
                            "generation_fts_returned_record_ids": generation_fts_ranked,
                            "generation_fts_candidate_count": len(generation_fts_trace),
                            "dense_candidate_rank": rank(dense_candidates),
                            "dense_candidates_gold_records_returned": gold_coverage(dense_candidates),
                            "dense_candidate_trace": dense_candidates,
                            "dense_candidate_summary": dense_candidate_summary,
                            "hybrid_rank": rank(hybrid), "returned_chunks": len(hybrid),
                            "returned_chunk_ids": [hit["id"] for hit in hybrid],
                            "returned_record_ids": ranked_records,
                            "gold_record_returned_chunk_ids": [hit["id"] for hit in hybrid
                                                               if hit["record_stable_id"] in gold],
                            "gold_record_count": len(gold), "hybrid_gold_records_returned": gold_coverage(hybrid),
                            "record_recall_at_1": record_recall_at(1),
                            "record_recall_at_5": record_recall_at(5),
                            "record_recall_at_10": record_recall_at(10),
                            "record_evidence_complete_at_10": set(gold).issubset(ranked_records[:10]),
                            "record_ndcg_at_10": dcg_at_10 / ideal_dcg_at_10 if ideal_dcg_at_10 else 0.0,
                            "retrieval_latency_ms": round(retrieval_latency_ms, 3),
                            "lexical_reservation_used": any(hit.get("selection_reason") ==
                                                            "lexical_only_record_reservation" for hit in hybrid)}
            if gold_relevance is not None:
                judged_ranked_records = [record_id for record_id in ranked_records if record_id in gold_relevance]
                def graded_dcg(records: list[str]) -> float:
                    return sum((2 ** gold_relevance.get(record_id, 0) - 1) / math.log2(rank_index + 1)
                               for rank_index, record_id in enumerate(records[:10], 1))
                ideal_grades = sorted(gold_relevance.values(), reverse=True)[:10]
                ideal_graded_dcg = sum((2 ** grade - 1) / math.log2(rank_index + 1)
                                       for rank_index, grade in enumerate(ideal_grades, 1))
                result.update(
                    judged_candidate_count=len(gold_relevance),
                    judged_candidates_returned=len(judged_ranked_records),
                    judged_candidate_recall=len(judged_ranked_records) / len(gold_relevance),
                    graded_record_ndcg_at_10=(graded_dcg(ranked_records) / ideal_graded_dcg
                                              if ideal_graded_dcg else 0.0),
                )
            if isinstance(source_family, str):
                result["source_family"] = source_family
            if family_filtered is not None:
                result["source_family"] = source_family
                result["source_family_rank"] = rank(family_filtered)
                result["source_family_filter_applied"] = source_family is not None
                result["source_family_returned_chunk_ids"] = [hit["id"] for hit in family_filtered]
                result["source_family_returned_record_ids"] = [hit["record_stable_id"] for hit in family_filtered]
                result["source_family_gold_records_returned"] = gold_coverage(family_filtered)
                if labeled_chunks is not None:
                    result["source_family_gold_chunks_returned"] = len(
                        labeled_chunks.intersection(hit["id"] for hit in family_filtered))
            if without_query_view is not None:
                result["without_domain_view_rank"] = rank(without_query_view)
                def candidate_trace(hits):
                    return [{"record_id": hit["record_stable_id"], "chunk_id": hit["id"],
                             "dense_score": hit.get("dense_score"), "branch_ranks": hit["branch_ranks"],
                             "rrf_score": hit.get("rrf_score"), "query_view_selection": hit.get("query_view_selection")}
                            for hit in hits]
                result["domain_view_candidates"] = candidate_trace(hybrid)
                result["original_view_candidates"] = candidate_trace(without_query_view)
            if labeled_chunks is not None:
                result["gold_chunk_count"] = len(labeled_chunks)
                result["hybrid_gold_chunks_returned"] = len(labeled_chunks.intersection(hit["id"] for hit in hybrid))
            if with_han_path_hint is not None:
                result["han_path_hint_rank"] = rank(with_han_path_hint)
                result["han_path_hint_returned_chunk_ids"] = [hit["id"] for hit in with_han_path_hint]
                result["han_path_hint_returned_record_ids"] = [hit["record_stable_id"] for hit in with_han_path_hint]
                result["han_path_hint_gold_records_returned"] = gold_coverage(with_han_path_hint)
                result["han_path_hint_used"] = any('han_path_hint' in hit for hit in with_han_path_hint)
                if labeled_chunks is not None:
                    result["han_path_hint_gold_chunks_returned"] = len(labeled_chunks.intersection(
                        hit["id"] for hit in with_han_path_hint))
            if with_consensus is not None:
                result["consensus_rank"] = rank(with_consensus)
                result["consensus_returned_chunk_ids"] = [hit["id"] for hit in with_consensus]
                result["consensus_returned_record_ids"] = [hit["record_stable_id"] for hit in with_consensus]
                result["consensus_gold_records_returned"] = gold_coverage(with_consensus)
                result["consensus_used"] = any(hit.get("selection_reason") == "lexical_dense_consensus_unverified"
                                               for hit in with_consensus)
                if labeled_chunks is not None:
                    result["consensus_gold_chunks_returned"] = len(labeled_chunks.intersection(
                        hit["id"] for hit in with_consensus))
            if with_combined is not None:
                result["combined_rank"] = rank(with_combined)
                result["combined_returned_chunk_ids"] = [hit["id"] for hit in with_combined]
                result["combined_returned_record_ids"] = [hit["record_stable_id"] for hit in with_combined]
                result["combined_gold_records_returned"] = gold_coverage(with_combined)
                if labeled_chunks is not None:
                    result["combined_gold_chunks_returned"] = len(labeled_chunks.intersection(
                        hit["id"] for hit in with_combined))
            if with_headers is not None:
                result["headers_rank"] = rank(with_headers)
                result["headers_returned_chunk_ids"] = [hit["id"] for hit in with_headers]
                result["headers_returned_record_ids"] = [hit["record_stable_id"] for hit in with_headers]
                result["headers_gold_records_returned"] = gold_coverage(with_headers)
                result["headers_cpp_textual_used"] = any(hit.get("selection_reason") ==
                    "textual_cpp_declaration_header_unverified" for hit in with_headers)
                if labeled_chunks is not None:
                    result["headers_gold_chunks_returned"] = len(labeled_chunks.intersection(hit["id"] for hit in with_headers))
            if unique_alias is not None:
                before = {hit["id"]: hit["record_stable_id"] for hit in hybrid}
                after = {hit["id"]: hit["record_stable_id"] for hit in unique_alias}
                if (len(before) != len(hybrid) or len(after) != len(unique_alias)
                        or any(before[item] != after[item] for item in before.keys() & after.keys())):
                    raise PermissionError("alias comparison has duplicate chunks or inconsistent ownership")
                result.update(unique_alias_rank=rank(unique_alias),
                    unique_alias_returned_chunk_ids=[hit["id"] for hit in unique_alias],
                    unique_alias_gold_records_returned=gold_coverage(unique_alias),
                    unique_alias_gold_record_chunks_removed=sum(before[item] in gold for item in before.keys() - after.keys()),
                    unique_alias_gold_record_chunks_added=sum(after[item] in gold for item in after.keys() - before.keys()))
                if labeled_chunks is not None:
                    result.update(unique_alias_gold_chunks_returned=len(labeled_chunks.intersection(after)),
                        unique_alias_gold_chunks_removed=len(labeled_chunks.intersection(before.keys() - after.keys())),
                        unique_alias_gold_chunks_added=len(labeled_chunks.intersection(after.keys() - before.keys())))
            if first_alias is not None:
                first = {hit["id"]: hit["record_stable_id"] for hit in first_alias}
                multi = {hit["id"]: hit["record_stable_id"] for hit in unique_alias}
                if (len(first) != len(first_alias) or len(multi) != len(unique_alias)
                        or any(first[item] != multi[item] for item in first.keys() & multi.keys())):
                    raise PermissionError("first and multi alias branches disagree on chunk ownership")
                result.update(first_alias_rank=rank(first_alias),
                    first_alias_returned_chunk_ids=[hit["id"] for hit in first_alias],
                    alias_arm_order=order, alias_arm_ms=alias_durations,
                    first_alias_gold_records_returned=gold_coverage(first_alias),
                    first_to_multi_gold_record_chunks_removed=sum(first[item] in gold for item in first.keys() - multi.keys()),
                    first_to_multi_gold_record_chunks_added=sum(multi[item] in gold for item in multi.keys() - first.keys()))
                if labeled_chunks is not None:
                    result.update(first_alias_gold_chunks_returned=len(labeled_chunks.intersection(first)),
                        first_to_multi_gold_chunks_removed=len(labeled_chunks.intersection(first.keys() - multi.keys())),
                        first_to_multi_gold_chunks_added=len(labeled_chunks.intersection(multi.keys() - first.keys())))
            if without_reservation is not None:
                result["without_reservation_rank"] = rank(without_reservation)
                result["without_reservation_gold_records_returned"] = gold_coverage(without_reservation)
                def indexed_hits(hits):
                    mapping = {hit["id"]: hit["record_stable_id"] for hit in hits}
                    if len(mapping) != len(hits):
                        raise ValueError("retrieval returned duplicate chunk identifiers")
                    return mapping
                before, after = indexed_hits(without_reservation), indexed_hits(hybrid)
                if any(before[item] != after[item] for item in before.keys() & after.keys()):
                    raise PermissionError("retrieval branches disagree on chunk ownership")
                result["gold_record_chunks_removed"] = sum(before[item] in gold for item in before.keys() - after.keys())
                result["gold_record_chunks_added"] = sum(after[item] in gold for item in after.keys() - before.keys())
                if labeled_chunks is not None:
                    result["without_reservation_gold_chunks_returned"] = len(labeled_chunks.intersection(before))
                    result["gold_chunks_removed"] = len(labeled_chunks.intersection(before.keys() - after.keys()))
                    result["gold_chunks_added"] = len(labeled_chunks.intersection(after.keys() - before.keys()))
            results.append(result)
        if (store.generation() != snapshot["governance_database"]["generation"]
                or int(store.connection.execute("PRAGMA data_version").fetchone()[0]) != version
                or set(store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)) != set(record_ids)):
            raise PermissionError("natural language evaluation scope changed")
        # Do not return any per-query results unless the full source/code/model fence is still current.
        _scope(root, database, snapshot, store)
    relevance_results = [row for row in results if row["case_role"] == "relevance"]
    exposure_results = [row for row in results if row["case_role"] == "exposure_probe"]
    def metrics(key):
        ranks = [row[key] for row in relevance_results]
        return {"denominator": len(ranks), "hit_at_1": sum(rank == 1 for rank in ranks),
                "hit_at_3": sum(rank is not None and rank <= 3 for rank in ranks),
                "mrr": sum(1 / rank for rank in ranks if rank is not None) / len(ranks) if ranks else None}
    task_family_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    source_family_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in relevance_results:
        task_family_groups[row["task_family"]].append(row)
        if isinstance(row.get("source_family"), str):
            source_family_groups[row["source_family"]].append(row)
    retrieval_latencies = [row["retrieval_latency_ms"] for row in relevance_results]
    report = {"schema": "newera-natural-retrieval-development-evaluation-v1", "status": "pass",
            "status_scope": "evaluation_execution_only", "quality_qualification": "not_evaluated",
            "snapshot_id": snapshot["snapshot_id"], "scope_records": len(record_ids),
            "retrieval_profile": profile_name, "retrieval_limits": dict(profile),
            "gold_record_coverage": {"gold_occurrences": sum(row["gold_record_count"] for row in relevance_results),
                "hybrid_returned": sum(row["hybrid_gold_records_returned"] for row in relevance_results),
                **({"without_reservation_returned": sum(row["without_reservation_gold_records_returned"] for row in relevance_results),
                    "gold_record_chunks_removed": sum(row["gold_record_chunks_removed"] for row in relevance_results),
                    "gold_record_chunks_added": sum(row["gold_record_chunks_added"] for row in relevance_results)}
                   if compare_reservation else {})},
            "gold_chunk_coverage": {"labeled_cases": sum("gold_chunk_count" in row for row in relevance_results),
                "gold_occurrences": sum(row.get("gold_chunk_count", 0) for row in relevance_results),
                "hybrid_returned": sum(row.get("hybrid_gold_chunks_returned", 0) for row in relevance_results),
                **({"without_reservation_returned": sum(row.get("without_reservation_gold_chunks_returned", 0) for row in relevance_results),
                    "gold_chunks_removed": sum(row.get("gold_chunks_removed", 0) for row in relevance_results),
                    "gold_chunks_added": sum(row.get("gold_chunks_added", 0) for row in relevance_results)}
                   if compare_reservation else {})},
            "metrics": {key: metrics(key) for key in ("legacy_lexical_rank", "dense_returned_rank",
                                                       "dense_candidate_rank", "hybrid_rank")}
                       | ({"source_family_rank": metrics("source_family_rank")} if compare_source_family else {}),
            "multi_target_metrics": {
                "overall": _multi_target_metrics(relevance_results),
                "by_task_family": {name: _multi_target_metrics(rows) for name, rows in sorted(task_family_groups.items())},
                "by_source_family": {name: _multi_target_metrics(rows) for name, rows in sorted(source_family_groups.items())},
                "definition": "record-level complete-evidence and recall use all labeled gold record IDs; nDCG uses binary record relevance",
            },
            "graded_relevance_metrics": {
                "overall": _graded_relevance_metrics(relevance_results),
                "by_task_family": {name: _graded_relevance_metrics(rows)
                                   for name, rows in sorted(task_family_groups.items())},
                "by_source_family": {name: _graded_relevance_metrics(rows)
                                     for name, rows in sorted(source_family_groups.items())},
                "definition": "per-query nDCG@10 uses 2^grade-1 gain at original retrieval ranks; unjudged records contribute zero gain and judged-candidate coverage is reported",
            },
            "retrieval_latency_ms": {
                "stage": "search_scoped_hybrid_generations only; excludes scope authorization, snapshot construction, publication and result readback",
                "denominator": len(retrieval_latencies),
                "p50": _percentile(retrieval_latencies, 0.50),
                "p95": _percentile(retrieval_latencies, 0.95),
            },
            **({"source_family_filter_comparison": {"source_family_filter_vs_hybrid": _paired_rank_metrics(
                [row for row in results if row["case_role"] == "relevance"], "hybrid_rank", "source_family_rank")}}
               if compare_source_family else {}),
            **({"unique_alias_comparison": {
                "eligible_cases": sum("unique_alias_rank" in row for row in relevance_results),
                "no_alias_cases_excluded": sum("unique_alias_rank" not in row for row in relevance_results),
                "labeled_cases": sum("unique_alias_gold_chunks_returned" in row for row in relevance_results),
                "gold_chunks_before": sum(row.get("hybrid_gold_chunks_returned", 0) for row in relevance_results
                                          if "unique_alias_rank" in row),
                "gold_chunks_after": sum(row.get("unique_alias_gold_chunks_returned", 0) for row in relevance_results),
                "gold_chunks_removed": sum(row.get("unique_alias_gold_chunks_removed", 0) for row in relevance_results),
                "gold_chunks_added": sum(row.get("unique_alias_gold_chunks_added", 0) for row in relevance_results),
                "gold_record_chunks_removed": sum(row.get("unique_alias_gold_record_chunks_removed", 0) for row in relevance_results),
                "gold_record_chunks_added": sum(row.get("unique_alias_gold_record_chunks_added", 0) for row in relevance_results),
            }} if compare_unique_alias else {}),
            "paired_comparisons": {
                "hybrid_vs_legacy": _paired_rank_metrics(relevance_results, "legacy_lexical_rank", "hybrid_rank"),
                "hybrid_vs_dense_returned": _paired_rank_metrics(relevance_results, "dense_returned_rank", "hybrid_rank"),
                "hybrid_vs_dense_candidate": _paired_rank_metrics(relevance_results, "dense_candidate_rank", "hybrid_rank"),
                **({"han_path_hint_vs_baseline": _paired_rank_metrics(relevance_results, "hybrid_rank", "han_path_hint_rank")}
                   if compare_han_path_hint else {}),
                **({"consensus_vs_baseline": _paired_rank_metrics(relevance_results, "hybrid_rank", "consensus_rank")}
                   if compare_consensus else {}),
                **({"combined_vs_baseline": _paired_rank_metrics(relevance_results, "hybrid_rank", "combined_rank")}
                   if compare_combined else {}),
                **({"headers_vs_baseline": _paired_rank_metrics(relevance_results, "hybrid_rank", "headers_rank")}
                   if compare_headers else {}),
                **({"domain_view_vs_original": _paired_rank_metrics(relevance_results, "without_domain_view_rank", "hybrid_rank")}
                   if compare_query_views else {}),
                **({"unique_alias_vs_alias_dense": _paired_rank_metrics(
                    [row for row in relevance_results if "unique_alias_rank" in row], "hybrid_rank", "unique_alias_rank")}
                   if compare_unique_alias else {}),
                **({"multi_alias_vs_first": _paired_rank_metrics(
                    [row for row in relevance_results if "first_alias_rank" in row], "first_alias_rank", "unique_alias_rank")}
                   if compare_first_alias else {}),
                **({"reservation_vs_none": _paired_rank_metrics(relevance_results, "without_reservation_rank", "hybrid_rank")}
                   if compare_reservation else {})},
            "exposure_probes": {"denominator": len(exposure_results),
                "target_record_occurrences": sum(row["gold_record_count"] for row in exposure_results),
                "baseline_target_record_exposures": sum(row["hybrid_gold_records_returned"] for row in exposure_results),
                **({"han_hint_target_record_exposures": sum(row["han_path_hint_gold_records_returned"] for row in exposure_results),
                    "han_hint_used_cases": sum(row["han_path_hint_used"] for row in exposure_results)} if compare_han_path_hint else {}),
                **({"consensus_target_record_exposures": sum(row["consensus_gold_records_returned"] for row in exposure_results)}
                   if compare_consensus else {}),
                **({"combined_target_record_exposures": sum(row["combined_gold_records_returned"] for row in exposure_results)}
                   if compare_combined else {}),
                **({"headers_target_record_exposures": sum(row["headers_gold_records_returned"] for row in exposure_results)}
                   if compare_headers else {})},
            "cases": results,
            "limitations": ["development-only externally supplied labels are not independently verified",
                            "exposure probe target IDs are not relevance labels and are excluded from relevance metrics",
                            "rank metrics apply to returned chunks; dense projection is not full dense-only recall",
                            "dense candidate rank uses the top limit chunks before fusion, then deduplicates records; it is not exhaustive relevance recall",
                            "gold record coverage counts records, not relevant spans or semantic support",
                            "gold chunk labels are supplied by the suite and may be incomplete or inaccurate",
                            "changed gold-record chunks are exposure proxies, not labeled evidence relevance",
                            "legacy and hybrid use different lexical indexes"]}
    effective_config = {
        "retrieval_profile": profile_name,
        "retrieval_limits": dict(profile),
        "retrieval_policy": retrieval_policy.to_dict(),
        "retrieval_policy_sha256": retrieval_policy.sha256,
        "domain_query_view": enable_query_view or compare_query_views,
        "prefer_definition_headers": prefer_definition_headers,
        "max_chunks_per_record": max_chunks_per_record,
        "compare_lexical_reservation": compare_reservation,
        "compare_unique_alias": compare_unique_alias,
        "compare_han_path_hint": compare_han_path_hint,
        "compare_lexical_dense_consensus": compare_consensus,
        "compare_source_family": compare_source_family,
        "embedding_model_revision": getattr(embedder, "model_revision", None),
    }
    binding = {
        "route_id": "governed_product_scoped_hybrid_natural_retrieval_v1",
        "effective_config": effective_config,
        "index_kind": "scoped_generation_fts_plus_dense_with_legacy_fts_baseline",
        "corpus_scope": {
            "snapshot_id": snapshot["snapshot_id"],
            "record_count": len(record_ids),
            "record_ids_sha256": hashlib.sha256(json.dumps(
                sorted(record_ids), separators=(",", ":"), ensure_ascii=False,
            ).encode("utf-8")).hexdigest(),
            "catalog_generation": snapshot["governance_database"]["generation"],
        },
        "aggregation_kind": "chunk_branch_fusion_then_record_dedup_and_rank_metrics",
        "product_entrypoint": "product.index.symbol_eval.evaluate_natural_language",
        "qrels_filtering": "frozen_suite_query_inventory; judged positives remain scope-bound; unknowns are not negatives",
    }
    bound_report = {**report, **binding}
    bound_report["implementation_binding_sha256"] = hashlib.sha256(json.dumps(
        bound_report, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()
    return bound_report


def evaluate_ast_collisions(root: Path, database: Path, snapshot: dict[str, Any],
                            discovery_snapshot: dict[str, Any], suite: dict[str, Any], embedder: Any) -> dict[str, Any]:
    """Compare syntax preference on frozen real same-name definition/call candidates."""
    from unittest.mock import patch
    from ..search import symbol as symbol_module
    from .dense_check import search_scoped_hybrid_generations

    scope = snapshot.get("scope", {})
    discovered_scope = discovery_snapshot.get("scope", {})
    cases = suite.get("cases")
    if (suite.get("schema") != "newera-ast-collision-development-v1"
            or suite.get("snapshot_id") != discovery_snapshot.get("snapshot_id")
            or scope != discovered_scope or snapshot.get("governance_database") != discovery_snapshot.get("governance_database")
            or not isinstance(cases, list) or not 1 <= len(cases) <= 32):
        raise PermissionError("collision suite does not match the frozen source scope")
    outcomes: dict[str, list[dict[str, Any]]] = {"definition": [], "ordinary_symbol": []}
    with GovernanceStore(database, read_only=True) as store:
        decisions, record_ids = _scope(root, database, snapshot, store)
        version = int(store.connection.execute("PRAGMA data_version").fetchone()[0])
        for case in cases:
            symbol, target, caller = case.get("symbol"), case.get("target_record_id"), case.get("caller_record_id")
            expected_query = f"find definition of {symbol}"
            if suite.get("template") == "caller_context":
                caller_symbol = case.get("caller_symbol")
                if (not is_symbol_literal(caller_symbol)
                        or caller_symbol == symbol):
                    raise ValueError("caller context is invalid")
                expected_query = f"in context of {caller_symbol}, find definition of {symbol}"
            if (not is_symbol_literal(symbol) or target not in record_ids
                    or caller not in record_ids or caller == target or case.get("query") != expected_query
                    or extract_symbol(expected_query) != symbol):
                raise ValueError("collision case is outside its frozen scope")
            for variant, query in (("definition", case["query"]), ("ordinary_symbol", f"find {symbol}")):
                _scope(root, database, snapshot, store)
                with patch.object(symbol_module, "definition_candidates", return_value=[]):
                    baseline = search_scoped_hybrid_generations(store, snapshot, query, decisions=decisions,
                        embedder=embedder, limit=100, lexical_per_record=20, dense_candidates=100)
                candidate = search_scoped_hybrid_generations(store, snapshot, query, decisions=decisions,
                    embedder=embedder, limit=100, lexical_per_record=20, dense_candidates=100)
                def rank(hits, record_id):
                    order = list(dict.fromkeys(hit["record_stable_id"] for hit in hits))
                    return order.index(record_id) + 1 if record_id in order else None
                outcomes[variant].append({"query_sha256": hashlib.sha256(query.encode()).hexdigest(),
                    "target_record_id": target, "caller_record_id": caller,
                    "baseline_rank": rank(baseline, target), "candidate_rank": rank(candidate, target),
                    "baseline_caller_rank": rank(baseline, caller), "candidate_caller_rank": rank(candidate, caller),
                    "definition_branch_returned": sum("symbol_definition" in hit["branch_ranks"] for hit in candidate)})
        if (store.generation() != snapshot["governance_database"]["generation"]
                or int(store.connection.execute("PRAGMA data_version").fetchone()[0]) != version
                or set(store._authorized_record_ids(decisions, Purpose.AUDIT_CONTENT_REVIEW.value)) != set(record_ids)):
            raise PermissionError("collision evaluation scope changed")
        _scope(root, database, snapshot, store)
    def metrics(rows, key):
        ranks = [row[key] for row in rows]
        return {"denominator": len(ranks), "hit_at_1": sum(rank == 1 for rank in ranks),
                "hit_at_3": sum(rank is not None and rank <= 3 for rank in ranks),
                "mrr": sum(1 / rank for rank in ranks if rank is not None) / len(ranks)}
    summary = {variant: {name: metrics(rows, key) for name, key in
                         (("without_definition", "baseline_rank"), ("with_definition", "candidate_rank"))}
               for variant, rows in outcomes.items()}
    return {"schema": "newera-ast-collision-evaluation-v1", "status": "pass", "snapshot_id": snapshot["snapshot_id"],
            "scope_records": len(record_ids), "metrics": summary, "cases": outcomes,
            "paired_comparisons": {variant: {
                "target": _paired_rank_metrics(rows, "baseline_rank", "candidate_rank"),
                "caller": _paired_rank_metrics(rows, "baseline_caller_rank", "candidate_caller_rank"),
            } for variant, rows in outcomes.items()},
            "status_scope": "evaluation_execution_only", "quality_qualification": "not_evaluated",
            "limitations": ["same-name AST call does not prove runtime binding to the target definition",
                            "development discovery, not independent confirmation", "record-level gold",
                            "caller paired improvement means a higher caller rank, not necessarily a desirable outcome"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "evaluate"))
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--suite", type=Path)
    parser.add_argument("--suite-sha256")
    parser.add_argument("--contextual", action="store_true", help="build queries with a preceding symbol distractor")
    parser.add_argument("--chinese-context", action="store_true", help="build Chinese queries with a preceding distractor")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    snapshot, snapshot_hash = _load(args.snapshot)
    if args.mode == "build":
        if args.suite or args.suite_sha256:
            parser.error("build does not accept an existing suite")
        result = build_suite(args.project_root, args.database, snapshot, contextual=args.contextual,
                             chinese_context=args.chinese_context)
    else:
        if not args.suite or not args.suite_sha256 or args.contextual or args.chinese_context:
            parser.error("evaluation requires a frozen suite and SHA-256")
        suite, digest = _load(args.suite)
        if digest != args.suite_sha256:
            raise PermissionError("development suite digest changed")
        result = evaluate(args.project_root, args.database, snapshot, suite)
        result["suite_sha256"] = digest
    result["snapshot_sha256"] = snapshot_hash
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps({"schema": result["schema"], "status": "complete", "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
