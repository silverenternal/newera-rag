"""Compile typed graph evidence and live RAG windows into code-teaching bundles."""
from __future__ import annotations

import ast
import hashlib
import math
import re
from typing import Any

from .program_oracle import evaluate_python_window_task_support, registered_python_task_functions
from .....provenance.identity import canonical_json, stable_id


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_DEMAND_KEY = re.compile(r"[A-Za-z0-9_.:-]{1,128}\Z")


def _digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _typed_bundle_body(bundle: dict[str, Any]) -> dict[str, Any]:
    body = {key: value for key, value in bundle.items() if key not in {"bundle_id", "bundle_sha256"}}
    if (bundle.get("schema") != "newera-typed-evidence-bundle-v1"
            or bundle.get("bundle_sha256") != _digest(body)
            or bundle.get("bundle_id") != stable_id("typed-evidence-bundle", body)):
        raise PermissionError("typed graph evidence bundle failed its content identity check")
    return body


def _ast_dotted_name(node: ast.AST) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _replay_relation(source_text: str, target_text: str, source_symbol: str, target_symbol: str) -> bool:
    """Recheck a narrow cross-file Python import/call relation without execution."""
    if "." not in source_symbol or "." not in target_symbol:
        return False
    source_owner = source_symbol.rsplit(".", 1)[-1]
    target_module, target_name = target_symbol.rsplit(".", 1)
    try:
        source_tree, target_tree = ast.parse(source_text), ast.parse(target_text)
    except (SyntaxError, ValueError):
        return False
    target_definitions = [node for node in target_tree.body
                          if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                          and node.name == target_name]
    source_definitions = [node for node in source_tree.body
                          if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                          and node.name == source_owner]
    if len(target_definitions) != 1 or len(source_definitions) != 1:
        return False
    local_names = set()
    for node in source_tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == target_module:
            local_names.update(alias.asname or alias.name for alias in node.names if alias.name == target_name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported_module = alias.name
                if imported_module == target_module:
                    if alias.asname:
                        local_names.add(alias.asname + "." + target_name)
                    else:
                        local_names.add(imported_module.split(".", 1)[0] + "."
                                        + ".".join(target_module.split(".")[1:] + [target_name]))
    if not local_names:
        return False
    call_count = 0
    for node in ast.walk(source_definitions[0]):
        if not isinstance(node, ast.Call):
            continue
        called = _ast_dotted_name(node.func)
        if called in local_names or called == target_name and target_name in local_names:
            call_count += 1
    return call_count > 0


def assemble_graph_teaching_inputs(
    loader: Any,
    evidence_bundle: dict[str, Any],
    *,
    demand_contracts: dict[str, dict[str, str]],
    demand_weights: dict[str, float],
    max_windows: int = 4096,
) -> dict[str, Any]:
    """Build definition/usage candidates from exact graph spans and live train windows.

    Only unique, claim-supported syntactic relations can create role bundles. A
    relation proposes structure; a registered program oracle must independently
    verify task support against a live source window before it affects selection.
    """
    body = _typed_bundle_body(evidence_bundle)
    if isinstance(max_windows, bool) or not isinstance(max_windows, int) or not 1 <= max_windows <= 4096:
        raise ValueError("graph teaching assembly window cap must be in 1..4096")
    snapshot = getattr(loader, "snapshot", None)
    store = getattr(loader, "store", None)
    training_text = getattr(store, "training_text", None)
    if (not isinstance(snapshot, dict) or not callable(training_text)
            or not callable(getattr(loader, "compile_evidence_window_refs", None))):
        raise TypeError("graph-guided assembly requires a live governed training loader")
    if (snapshot.get("purpose") not in {"causal_pretraining", "training_selection"}
            or any(row.get("split") != "train" for row in snapshot.get("records", []) if isinstance(row, dict))):
        raise PermissionError("graph-guided teaching accepts only a governed train snapshot")
    if (not isinstance(demand_contracts, dict) or not demand_contracts
            or set(demand_contracts) != set(demand_weights)
            or any(not isinstance(key, str) or _DEMAND_KEY.fullmatch(key) is None
                   for key in demand_contracts)):
        raise ValueError("registered demand contracts and weights must have the same stable demand keys")
    for key, contract in demand_contracts.items():
        if (not isinstance(contract, dict) or set(contract) != {"function_name", "api_version"}
                or not isinstance(contract["function_name"], str) or not contract["function_name"]
                or contract["function_name"] not in registered_python_task_functions()
                or not isinstance(contract["api_version"], str) or not contract["api_version"]):
            raise ValueError(f"demand contract {key!r} requires function_name and api_version")
        weight = demand_weights[key]
        if (isinstance(weight, bool) or not isinstance(weight, (int, float))
                or not math.isfinite(float(weight)) or weight <= 0):
            raise ValueError("demand weights must be positive finite values")

    records = body.get("records")
    spans = body.get("verified_spans")
    relations = body.get("syntactic_relations")
    claims = body.get("claims")
    if (any(not isinstance(value, list) for value in (records, spans, relations, claims))
            or len(records) > 10 or len(spans) > 50 or len(relations) > 50 or len(claims) > 50):
        raise ValueError("typed graph bundle lacks records, verified spans, relations, or claims")
    graph_records = {}
    for row in records:
        if (not isinstance(row, dict) or not isinstance(row.get("record_stable_id"), str)
                or row["record_stable_id"] in graph_records
                or not isinstance(row.get("record_sha256"), str)
                or _SHA256.fullmatch(row["record_sha256"]) is None):
            raise ValueError("typed graph bundle contains malformed or duplicate records")
        graph_records[row["record_stable_id"]] = row

    live_snapshot_records = {row.get("id"): row for row in snapshot.get("records", [])
                             if isinstance(row, dict)}
    authorized_graph_records = set()
    for record_id, graph_record in graph_records.items():
        live = live_snapshot_records.get(record_id)
        if (live is not None and live.get("split") == "train"
                and live.get("content_sha256") == graph_record["record_sha256"]
                and live.get("upstream_revision") == graph_record.get("upstream_revision")):
            authorized_graph_records.add(record_id)

    ranking = snapshot.get("selection_trace", {}).get("rag_ranking") or {}
    ranked_records = {row.get("record_id"): row for row in ranking.get("ranked_records", [])
                      if isinstance(row, dict)}
    spans_by_record: dict[str, list[dict[str, Any]]] = {}
    source_cache: dict[str, tuple[dict[str, Any], str]] = {}
    for span in spans:
        if (not isinstance(span, dict) or span.get("status") != "verified_exact"
                or span.get("semantic_support") != "not_evaluated"
                or span.get("record_stable_id") not in graph_records
                or span.get("record_sha256") != graph_records[span["record_stable_id"]]["record_sha256"]
                or not isinstance(span.get("chunk_id"), str)
                or not isinstance(span.get("span_sha256"), str)
                or _SHA256.fullmatch(span["span_sha256"]) is None
                or not isinstance(span.get("source_char_range"), list)
                or len(span["source_char_range"]) != 2
                or any(isinstance(value, bool) or not isinstance(value, int) for value in span["source_char_range"])
                or span["source_char_range"][0] < 0
                or span["source_char_range"][1] <= span["source_char_range"][0]):
            continue
        record_id = span["record_stable_id"]
        if record_id not in authorized_graph_records:
            continue
        if record_id not in source_cache:
            metadata, source_text = training_text(
                getattr(loader, "snapshot_id", None), record_id,
                current_snapshot_id=getattr(loader, "current_snapshot_id", None),
            )
            source_cache[record_id] = (metadata, source_text)
        metadata, source_text = source_cache[record_id]
        start, end = span["source_char_range"]
        if (metadata.get("content_sha256") != graph_records[record_id]["record_sha256"]
                or metadata.get("upstream_revision") != graph_records[record_id].get("upstream_revision")
                or end > len(source_text)
                or hashlib.sha256(source_text[start:end].encode("utf-8")).hexdigest() != span["span_sha256"]):
            continue
        ranked = ranked_records.get(record_id, {})
        current_chunk_ranges = [
            row for row in ranked.get("evidence_spans", [])
            if isinstance(row, dict) and row.get("chunk_id") == span["chunk_id"]
            and isinstance(row.get("source_char_start"), int)
            and isinstance(row.get("source_char_end"), int)
            and row["source_char_start"] <= start and end <= row["source_char_end"]
        ]
        if current_chunk_ranges:
            spans_by_record.setdefault(record_id, []).append(span)

    relation_by_index = {row.get("relation_index"): row for row in relations if isinstance(row, dict)}
    supported_relations: dict[tuple[str, str, str], dict[str, Any]] = {}
    for claim in claims:
        if (not isinstance(claim, dict) or claim.get("kind") != "syntactic_relation"
                or claim.get("status") != "supports" or claim.get("basis") != "registered_syntax_relation"):
            continue
        for evidence in claim.get("evidence", []):
            if not isinstance(evidence, dict):
                continue
            relation_id = evidence.get("relation_index")
            relation = relation_by_index.get(relation_id)
            if (relation is None or evidence != relation
                    or relation.get("status") != "unique_syntactic_candidate"
                    or relation.get("semantic_support") != "not_evaluated"):
                continue
            source_id, target_id = relation.get("source_record_id"), relation.get("target_record_id")
            target_symbol = relation.get("target_symbol")
            if (source_id not in authorized_graph_records or target_id not in authorized_graph_records
                    or source_id == target_id or not isinstance(target_symbol, str)):
                continue
            claim_records = claim.get("required_record_ids")
            if (not isinstance(claim_records, list) or len(claim_records) != 2
                    or set(claim_records) != {source_id, target_id}
                    or relation.get("source_definition_count") != 1
                    or relation.get("target_definition_count") != 1):
                continue
            relation_texts = []
            for record_id in (source_id, target_id):
                if record_id not in source_cache:
                    metadata, source_text = training_text(
                        getattr(loader, "snapshot_id", None), record_id,
                        current_snapshot_id=getattr(loader, "current_snapshot_id", None),
                    )
                    live_record = live_snapshot_records[record_id]
                    if (metadata.get("content_sha256") != live_record.get("content_sha256")
                            or metadata.get("upstream_revision") != live_record.get("upstream_revision")):
                        raise PermissionError("graph relation source differs from the live train record")
                    source_cache[record_id] = (metadata, source_text)
                relation_texts.append(source_cache[record_id][1])
            if not _replay_relation(
                    relation_texts[0], relation_texts[1],
                    relation.get("source_symbol"), relation.get("target_symbol")):
                continue
            function_name = target_symbol.rsplit(".", 1)[-1].rsplit("::", 1)[-1]
            matching_demands = [key for key, contract in demand_contracts.items()
                                if contract["function_name"] == function_name]
            for demand_key in matching_demands:
                supported_relations[(demand_key, source_id, target_id)] = (relation, claim["claim_id"])

    if not supported_relations:
        return {
            "schema_version": "newera-graph-teaching-assembly-v1",
            "candidate_evidence": [], "bundles": [], "demand_weights": demand_weights,
            "demand_alias_to_cluster": {}, "diagnostics": {
                "status": "no_live_claim_supported_relation",
                "matched_train_record_count": len(authorized_graph_records),
                "verified_span_count": sum(len(rows) for rows in spans_by_record.values()),
                "supported_relation_count": 0,
            },
        }

    live_refs = loader.compile_evidence_window_refs()
    if not isinstance(live_refs, list) or len(live_refs) > max_windows:
        raise ValueError("live training-window inventory is malformed or exceeds its configured cap")
    snapshot_id = getattr(loader, "snapshot_id", None)
    current_snapshot_id = getattr(loader, "current_snapshot_id", None)
    refs_by_record: dict[str, list[dict[str, Any]]] = {}
    window_chunks: dict[str, set[str]] = {}
    seen_window_ids: set[str] = set()
    for ref in live_refs:
        if (not isinstance(ref, dict) or not isinstance(ref.get("window_id"), str)
                or ref["window_id"] in seen_window_ids):
            raise PermissionError("live training-window inventory has malformed or duplicate identities")
        seen_window_ids.add(ref["window_id"])
        record_id = ref.get("record_id")
        ranked = ranked_records.get(record_id, {})
        chunk_by_span = {item.get("span_id"): item.get("chunk_id")
                         for item in ranked.get("evidence_spans", []) if isinstance(item, dict)}
        chunks = {chunk_by_span.get(span_id) for span_id in ref.get("evidence_span_ids", [])}
        chunks.discard(None)
        if not chunks:
            continue
        ref = dict(ref)
        refs_by_record.setdefault(record_id, []).append(ref)
        window_chunks[ref["window_id"]] = chunks

    text_cache = source_cache
    annotations: dict[str, dict[str, Any]] = {}
    bundles = []
    bundle_lineage = []
    for (demand_key, source_id, target_id), (relation, claim_id) in sorted(supported_relations.items()):
        contract = demand_contracts[demand_key]
        role_windows: dict[str, list[dict[str, Any]]] = {"definition": [], "usage": []}
        for role, record_id in (("usage", source_id), ("definition", target_id)):
            record_spans = spans_by_record.get(record_id, [])
            chunks = {row["chunk_id"] for row in record_spans}
            if not chunks:
                continue
            ranges = [row["source_char_range"] for row in record_spans]
            for ref in refs_by_record.get(record_id, []):
                if not (window_chunks.get(ref["window_id"], set()) & chunks):
                    continue
                window_range = [ref.get("source_char_start"), ref.get("source_char_end")]
                if not all(isinstance(value, int) for value in window_range):
                    continue
                if not any(window_range[0] <= item[0] and item[1] <= window_range[1] for item in ranges):
                    continue
                role_windows[role].append(ref)
        for role in role_windows:
            role_windows[role] = sorted(role_windows[role], key=lambda row: row["window_id"])[:8]
        if not role_windows["definition"] or not role_windows["usage"]:
            continue

        for ref in (*role_windows["definition"], *role_windows["usage"]):
            window_id = ref["window_id"]
            annotation = annotations.setdefault(window_id, {
                "window_id": window_id,
                "api_version": contract["api_version"],
                "demand_support": [],
                "task_support_receipts": [],
            })
            if annotation["api_version"] != contract["api_version"]:
                raise ValueError("one live window cannot be assigned to conflicting API-version contracts")
            ranked = ranked_records[ref["record_id"]]
            chunk_ids = window_chunks[window_id]
            for supported in ranked.get("supported_demands", []):
                if (not isinstance(supported, dict) or supported.get("evidence_chunk_id") not in chunk_ids):
                    continue
                key = f"{supported.get('capability_id')}::{supported.get('metric_id')}"
                if key in demand_weights and key not in annotation["demand_support"]:
                    annotation["demand_support"].append(key)
            if demand_key not in annotation["demand_support"]:
                continue
            if ref["record_id"] not in text_cache:
                metadata, text = training_text(snapshot_id, ref["record_id"],
                                                current_snapshot_id=current_snapshot_id)
                if (metadata.get("content_sha256") != ref.get("content_sha256")
                        or metadata.get("upstream_revision") != ref.get("revision")):
                    raise PermissionError("graph assembly source changed since live training windows were compiled")
                text_cache[ref["record_id"]] = (metadata, text)
            metadata, source_text = text_cache[ref["record_id"]]
            target_identity = {
                "content_sha256": metadata["content_sha256"],
                "tokenizer_sha256": snapshot["tokenizer_sha256"],
                "preprocessing_sha256": snapshot["preprocessing_sha256"],
                "target_token_start": ref.get("token_start"),
                "target_token_end": ref.get("token_end"),
            }
            try:
                receipt = evaluate_python_window_task_support(
                    source_text,
                    source_char_start=ref["source_char_start"],
                    source_char_end=ref["source_char_end"],
                    function_name=contract["function_name"],
                    demand_key=demand_key,
                    record_id=ref["record_id"],
                    upstream_revision=str(metadata.get("upstream_revision") or "unknown"),
                    content_sha256=metadata["content_sha256"],
                    tokenizer_sha256=snapshot["tokenizer_sha256"],
                    preprocessing_sha256=snapshot["preprocessing_sha256"],
                    window_id=window_id,
                    target_signature_sha256=_digest(target_identity),
                )
            except (KeyError, TypeError, ValueError):
                continue
            if (receipt.get("status") == "verified"
                    and all(item.get("demand_key") != demand_key for item in annotation["task_support_receipts"])):
                annotation["task_support_receipts"].append(receipt)

        for definition in role_windows["definition"]:
            for usage in role_windows["usage"]:
                if definition["window_id"] == usage["window_id"]:
                    continue
                target_record = live_snapshot_records[target_id]
                source_record = live_snapshot_records[source_id]
                if ((target_record.get("source_family") or target_record.get("dataset_id"))
                        != (source_record.get("source_family") or source_record.get("dataset_id"))
                        or target_record.get("upstream_revision") != source_record.get("upstream_revision")):
                    continue
                bundle_key = {
                    "graph_bundle_id": evidence_bundle["bundle_id"],
                    "relation_index": relation["relation_index"],
                    "demand_key": demand_key,
                    "definition_window_id": definition["window_id"],
                    "usage_window_id": usage["window_id"],
                }
                bundle_id = stable_id("graph_teaching_bundle", bundle_key)
                bundles.append({
                    "bundle_id": bundle_id,
                    "components": [
                        {"window_id": definition["window_id"], "role": "definition"},
                        {"window_id": usage["window_id"], "role": "usage"},
                    ],
                    "required_roles": ["definition", "usage"],
                })
                bundle_lineage.append({
                    "bundle_id": bundle_id,
                    "claim_id": claim_id,
                    "relation_index": relation["relation_index"],
                    "demand_key": demand_key,
                    "source_record_id": source_id,
                    "target_record_id": target_id,
                    "definition_window_id": definition["window_id"],
                    "usage_window_id": usage["window_id"],
                    "roles": ["definition", "usage"],
                    "semantic_support": "not_evaluated",
                })
                if len(bundles) > 4096:
                    raise ValueError("graph teaching bundle assembly exceeds its 4096-bundle bound")

    return {
        "schema_version": "newera-graph-teaching-assembly-v1",
        "candidate_evidence": sorted(annotations.values(), key=lambda row: row["window_id"]),
        "bundles": bundles,
        "bundle_lineage": bundle_lineage,
        "demand_weights": demand_weights,
        "demand_alias_to_cluster": {},
        "diagnostics": {
            "status": "assembled" if bundles else "no_complete_live_role_pair",
            "evidence_bundle_id": evidence_bundle["bundle_id"],
            "evidence_bundle_sha256": evidence_bundle["bundle_sha256"],
            "matched_train_record_count": len(authorized_graph_records),
            "verified_span_count": sum(len(rows) for rows in spans_by_record.values()),
            "supported_relation_count": len(supported_relations),
            "candidate_window_count": len(annotations),
            "complete_bundle_candidate_count": len(bundles),
            "relation_revalidation": "live_python_import_call_ast_without_execution",
            "task_support_revalidation": "registered_exact_python_function_ast_contract",
            "semantic_support": "not_evaluated",
            "source_payload_included": False,
            "test_split_used": False,
            "validation_split_used": False,
        },
    }


__all__ = ["assemble_graph_teaching_inputs"]
