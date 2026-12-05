"""Bounded, read-only governance inventory; counts do not grant access."""

from __future__ import annotations

import json
import sqlite3
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any



def inspect_dataset(
    dataset: dict[str, Any], verify_hashes: bool, *, hash_splits: set[str] | None = None,
    repo_path: Callable[..., Path], is_file: Callable[[Path], bool], sha256_file: Callable[[Path], str],
    read_json: Callable[[Path], Any], manifest_artifacts: Callable[..., Any],
    inspect_artifacts: Callable[..., Any], check_evidence: Callable[..., Any],
) -> dict[str, Any]:
    """Inspect one dataset using caller-provided filesystem and validation functions."""
    manifest_path = repo_path(dataset["manifest"], context="manifest path")
    manifest_info: dict[str, Any] = {"path": dataset["manifest"], "exists": is_file(manifest_path)}
    manifest: Any = None
    manifest_error = None
    if is_file(manifest_path):
        manifest_info["sha256"] = sha256_file(manifest_path)
        try:
            manifest = read_json(manifest_path)
            if isinstance(manifest, dict):
                manifest_info["version"] = manifest.get("version", manifest.get("schema_version"))
                manifest_info["status"] = manifest.get("status")
                manifest_info["upstream_revision"] = manifest.get("revision")
            elif isinstance(manifest, list):
                manifest_info["entries"] = len(manifest)
        except (OSError, json.JSONDecodeError) as error:
            manifest_error = str(error)
    else:
        manifest_error = "manifest is not materialized yet"
    declared_paths = dataset.get("artifact_paths", [])
    artifacts, split_summary = manifest_artifacts(manifest, declared_paths) if manifest is not None else (
        [{"path": item, "split": "embedded", "manifest_pointer": None, "expected_bytes": None, "expected_sha256": None} for item in declared_paths],
        {},
    )
    has_approved_route = any(state in {"approved", "evaluation_only"} for state in dataset.get("routes", {}).values())
    inspected, artifact_problems = inspect_artifacts(
        artifacts, verify_hashes or has_approved_route, hash_splits=hash_splits,
    )
    evidence_checks, evidence_problems = check_evidence(dataset)
    contract_info = None
    contract_path_text = dataset.get("source_contract")
    if contract_path_text:
        contract_path = repo_path(contract_path_text, context="source contract path")
        contract_info = {
            "path": contract_path_text,
            "exists": is_file(contract_path),
            "sha256": sha256_file(contract_path) if is_file(contract_path) else None,
        }
    return {
        "id": dataset["id"],
        "domain": dataset["domain"],
        "layer": dataset["layer"],
        "task": dataset["task"],
        "manifest": manifest_info,
        "manifest_error": manifest_error,
        "split_summary": split_summary,
        "artifacts": inspected,
        "artifact_problems": artifact_problems,
        "gates": dataset["gates"],
        "gate_evidence": evidence_checks,
        "evidence_problems_by_gate": evidence_problems,
        "routes": dataset["routes"],
        "content_access": dataset.get("content_access"),
        "access_valid_until": dataset.get("access_valid_until"),
        "local_review_grant": dataset.get("local_review_grant"),
        "audit_source_manifest": dataset.get("audit_source_manifest"),
        "route_approval": dataset.get("route_approval"),
        "redistribution": dataset.get("redistribution"),
        "limitations": dataset.get("limitations", []),
        "source_contract": contract_info,
    }



def route_dataset_reasons(
    dataset: dict[str, Any], inspected: dict[str, Any], route_id: str,
    route_policy: dict[str, Any], registry: dict[str, Any], *,
    local_authorized: bool = False, repo_path: Callable[..., Path], relative_path: Callable[[Path], str],
    read_json: Callable[[Path], Any], approval_policy_path: Path, verify_route_approval: Callable[..., Any],
) -> list[str]:
    """Evaluate route holds using explicitly supplied policy and filesystem dependencies."""
    route_state = dataset.get("routes", {}).get(route_id, "excluded")
    if route_state == "excluded":
        return ["route is explicitly excluded"]
    reasons = []
    if route_state == "candidate":
        reasons.append("candidate is not approved for this route")
    elif route_state not in {"approved", "evaluation_only"}:
        reasons.append(f"unsupported route state: {route_state}")
    training_routes = {
        "causal_pretraining", "tokenizer_fitting", "instruction_sft",
        "defensive_security_sft", "structured_generation_training", "neural_task_training",
    }
    if route_state == "approved" and route_id in training_routes and not local_authorized:
        approval_ref = dataset.get("route_approval")
        try:
            approval_policy = read_json(approval_policy_path)
            approval_path_text = approval_ref.get("path") if isinstance(approval_ref, dict) else None
            if approval_policy.get("status") != "trusted_key_configured":
                reasons.append("trusted Ed25519 route-approval key is not configured")
            if not isinstance(approval_path_text, str):
                reasons.append("approved route has no signed route_approval.path")
            else:
                approval_path = repo_path(approval_path_text, context="route approval path")
                key_path = repo_path(approval_policy["trusted_public_key_path"],
                                     context="route approval public key")
                qualification_evidence = next(
                    (item for item in inspected["gate_evidence"]
                     if item.get("gate") == "qualification" and item.get("status") == "pass"),
                    None,
                )
                verification = verify_route_approval(
                    approval_path,
                    trusted_public_key_path=key_path,
                    trusted_public_key_sha256=approval_policy.get("trusted_public_key_sha256"),
                    expected_dataset_id=dataset["id"],
                    expected_route=route_id,
                    expected_manifest_sha256=str(inspected["manifest"].get("sha256") or ""),
                    expected_source_contract_sha256=(inspected.get("source_contract") or {}).get("sha256"),
                    expected_review_package_sha256=(qualification_evidence or {}).get("sha256"),
                    max_validity_days=approval_policy.get("approval_validity_days_max", 90),
                )
                if verification.get("status") != "pass":
                    reasons.extend(verification.get("errors", ["signed route approval failed verification"]))
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            reasons.append(f"route approval verification failed closed: {error}")
    if not inspected["manifest"]["exists"]:
        reasons.append(inspected["manifest_error"] or "manifest missing")
    contract = inspected.get("source_contract")
    if contract is not None and not contract["exists"]:
        reasons.append(f"source contract missing: {contract['path']}")
    if inspected["manifest_error"] and inspected["manifest"]["exists"]:
        reasons.append(f"manifest unreadable: {inspected['manifest_error']}")
    reasons.extend(inspected["artifact_problems"])
    split_paths: dict[Path, list[dict[str, Any]]] = {}
    for artifact in inspected["artifacts"]:
        split = artifact.get("split")
        if not isinstance(split, str) or split == "embedded":
            continue
        try:
            path = repo_path(artifact["path"], context="dataset artifact path")
        except ValueError:
            continue
        split_paths.setdefault(path, []).append(artifact)
    for path, artifacts in split_paths.items():
        splits = {str(item.get("split")) for item in artifacts}
        if len(splits) > 1:
            split_selectors = {item.get("split_selector") for item in artifacts}
            manifest_pointers = {str(item.get("manifest_pointer", "")) for item in artifacts}
            shared_container_is_partitioned = (
                path.suffix.lower() in {".h5", ".hdf5"}
                and split_selectors == splits
                and len(manifest_pointers) == len(artifacts)
                and all(
                    f"/{item['split']}/" in str(item.get("manifest_pointer", ""))
                    for item in artifacts
                )
            )
            if shared_container_is_partitioned:
                continue
            reasons.append(
                "one artifact is assigned to multiple splits "
                f"({', '.join(sorted(splits))}): {relative_path(path)}"
            )
    accepted = set(registry["accepted_gate_states"])
    evidenced_gates = {item["gate"] for item in inspected["gate_evidence"] if item.get("status") == "pass"}
    for gate in route_policy["required_gates"]:
        state = dataset.get("gates", {}).get(gate, "missing")
        if state not in accepted:
            reasons.append(f"gate {gate} is {state}")
        elif route_state in {"approved", "evaluation_only"} and gate not in evidenced_gates:
            reasons.append(f"gate {gate} has no passing evidence reference")
        reasons.extend(inspected["evidence_problems_by_gate"].get(gate, []))
    tokenizer_artifact_only = local_authorized and route_id == "tokenizer_fitting"
    if tokenizer_artifact_only:
        try:
            tokenizer_manifest = read_json(repo_path(dataset["manifest"], context="tokenizer report"))
            if tokenizer_manifest.get("fit_split") != "train":
                reasons.append("local tokenizer artifact was not fitted from train-only rows")
            if not any(item.get("split") == "embedded" and item.get("exists")
                       and item.get("actual_sha256") for item in inspected["artifacts"]):
                reasons.append("local tokenizer artifact has no hashed materialized output")
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
            reasons.append(f"local tokenizer artifact report cannot be verified: {error}")
    if route_id == "evaluation_only":
        manifest = read_json(repo_path(dataset["manifest"], context="manifest path")) if inspected["manifest"]["exists"] and not inspected["manifest_error"] else None
        benchmark_items = manifest if isinstance(manifest, list) else manifest.get("benchmarks") if isinstance(manifest, dict) else None
        if not isinstance(benchmark_items, list) or not benchmark_items:
            reasons.append("evaluation route requires a non-empty benchmark manifest list")
        elif any(item.get("usage") != "evaluation_only" or item.get("split") != "test" for item in benchmark_items):
            reasons.append("benchmark manifest contains an item not marked test/evaluation_only")
        if isinstance(manifest, dict) and manifest.get("training_use") != "forbidden":
            reasons.append("materialized benchmark manifest does not forbid training use")
        contract_path = dataset.get("source_contract")
        contract_data = read_json(repo_path(contract_path, context="source contract path")) if contract_path and contract is not None and contract["exists"] else None
        contract_items = contract_data.get("benchmarks") if isinstance(contract_data, dict) else None
        if not isinstance(contract_data, dict) or contract_data.get("training_use") != "forbidden":
            reasons.append("tracked benchmark contract does not forbid training use")
        elif isinstance(benchmark_items, list) and isinstance(contract_items, list):
            expected_by_id = {item.get("id"): item for item in contract_items if isinstance(item, dict)}
            if len(expected_by_id) != len(benchmark_items):
                reasons.append("benchmark manifest and tracked contract have different item counts")
            for item in benchmark_items:
                expected = expected_by_id.get(item.get("id"))
                if expected is None:
                    reasons.append(f"benchmark is absent from tracked contract: {item.get('id')}")
                    continue
                for field in ("dataset", "dataset_revision", "split", "usage"):
                    if item.get(field) != expected.get(field):
                        reasons.append(f"benchmark contract mismatch for {item.get('id')}: {field}")
                if not isinstance(expected.get("license"), str) or not expected["license"].strip():
                    reasons.append(f"benchmark has no recorded license: {item.get('id')}")
    split_names = {artifact["split"] for artifact in inspected["artifacts"]}
    if route_id != "evaluation_only" and not tokenizer_artifact_only and route_state in {"approved", "evaluation_only"}:
        if route_policy.get("train_split") and route_policy["train_split"] not in split_names:
            reasons.append(f"manifest has no {route_policy['train_split']} training artifacts")
        if route_policy.get("validation_split") and route_policy["validation_split"] not in split_names:
            reasons.append(f"manifest has no {route_policy['validation_split']} validation artifacts")
        if route_policy.get("test_split") and route_policy["test_split"] not in split_names:
            reasons.append(f"manifest has no {route_policy['test_split']} test artifacts")
    if route_state == "approved" and dataset.get("layer") == "evaluation_only" and route_id != "evaluation_only":
        reasons.append("evaluation-only layer cannot enter a training route")
    return reasons



def build_catalog(
    registry_path: Path, verify_hashes: bool, *, local_authorization_profile: Path | None = None,
    root: Path, read_json: Callable[..., Any], verify_local_research_profile: Callable[..., Any],
    inspect_dataset: Callable[..., Any], make_route: Callable[..., Any], sha256_file: Callable[..., str],
    relative_path: Callable[..., str], discover_training_specs: Callable[..., Any], now_utc: Callable[..., Any],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[str]]:
    """Assemble the catalog with explicit data, policy and clock dependencies."""
    registry = read_json(registry_path)
    errors: list[str] = []
    if registry.get("version") != "training-data-registry-v1":
        errors.append("unsupported training data registry version")
    datasets = registry.get("datasets")
    if not isinstance(datasets, list):
        raise ValueError("registry.datasets must be a list")
    ids = [item.get("id") for item in datasets]
    if len(ids) != len(set(ids)):
        errors.append("dataset IDs must be unique")
    route_ids = set(registry.get("routes", {}))
    for dataset in datasets:
        for required in ("id", "domain", "layer", "task", "manifest", "routes", "gates"):
            if required not in dataset:
                errors.append(f"{dataset.get('id', '<unknown>')}: missing field {required}")
        for route_id, state in dataset.get("routes", {}).items():
            if route_id not in route_ids:
                errors.append(f"{dataset.get('id')}: unknown route {route_id}")
            if state not in {"approved", "candidate", "evaluation_only", "excluded"}:
                errors.append(f"{dataset.get('id')}: invalid route state {state}")
        for route_id, route_policy in registry.get("routes", {}).items():
            state = dataset.get("routes", {}).get(route_id)
            if state in {"approved", "evaluation_only"}:
                missing = set(route_policy["required_gates"]) - set(dataset.get("gates", {}))
                if missing:
                    errors.append(f"{dataset.get('id')} [{route_id}]: missing required gates {sorted(missing)}")

    local_profile = None
    if local_authorization_profile is not None:
        profile_path = (local_authorization_profile if local_authorization_profile.is_absolute()
                        else root / local_authorization_profile).resolve()
        local_profile = verify_local_research_profile(profile_path)
        if local_profile.get("status") != "pass":
            raise PermissionError("local authorization profile failed: "
                                  + "; ".join(local_profile.get("errors", [])))
        if local_profile.get("preparation_only") or local_profile.get("paired_comparison"):
            binding = local_profile["bindings"]["registry"]
            if ((root / binding["path"]).resolve() != registry_path.resolve()
                    or sha256_file(registry_path) != binding["sha256"]):
                raise PermissionError("catalog registry differs from the exact local replay profile")
    local_dataset_ids = set()
    if local_profile is not None:
        local_scope = local_profile["scope"]
        local_dataset_ids = {local_scope["dataset_id"], local_scope.get("tokenizer_dataset_id")}
    inspected_by_id = {}
    for dataset in datasets:
        dataset_id = dataset["id"]
        is_local = dataset_id in local_dataset_ids and not verify_hashes
        hash_splits = None
        if is_local:
            hash_splits = ({"embedded"} if dataset_id == local_profile["scope"].get("tokenizer_dataset_id")
                           else {"train", "validation", "embedded"})
        inspected_by_id[dataset_id] = inspect_dataset(
            dataset, verify_hashes or is_local, hash_splits=hash_splits,
        )
    route_catalog = {}
    for route_id, route_policy in registry["routes"].items():
        route, route_errors = make_route(
            route_id, route_policy, registry, inspected_by_id, local_profile=local_profile
        )
        route_catalog[route_id] = route
        errors.extend(route_errors)
    registry_digest = sha256_file(registry_path)
    for route in route_catalog.values():
        route["registry"] = relative_path(registry_path)
        route["registry_sha256"] = registry_digest
        route["catalog_status"] = "pass" if not errors else "fail"
    training_specs = discover_training_specs(
        route_catalog,
        datasets,
        inspected_by_id,
        str(registry.get("output_root", ".data/training_data_catalog")),
    )
    warnings = []
    route_bound_specs = training_specs["counts_by_binding_status"].get("route_bound", 0)
    explicit_blocked_specs = training_specs["counts_by_binding_status"].get("explicitly_blocked", 0)
    not_route_bound = training_specs["total"] - route_bound_specs - explicit_blocked_specs
    if not_route_bound:
        warnings.append(f"{not_route_bound} tracked experiment specs are not route-bound")
    inventory = {
        "version": "training-data-catalog-v1",
        "built_at": now_utc().isoformat(timespec="seconds"),
        "registry": relative_path(registry_path),
        "registry_sha256": registry_digest,
        "hash_verification": (
            "all_materialized_artifacts" if verify_hashes else
            "locally_authorized_train_validation_embedded_and_approved_route_artifacts_hash_verified; final_test_hashes_deferred"
            if local_profile else
            "approved_route_artifacts_and_evidence_hashes; candidate_artifact_sizes_only"
        ),
        "dataset_count": len(datasets),
        "route_count": len(route_catalog),
        "training_spec_count": training_specs["total"],
        "status": "pass" if not errors else "fail",
        "errors": errors,
        "warnings": warnings,
        "training_specs": training_specs,
        "datasets": [inspected_by_id[item["id"]] for item in datasets],
        "routes": route_catalog,
        "local_authorization": (
            {key: local_profile.get(key) for key in (
                "authorization_kind", "profile_path", "profile_sha256", "operator_id",
                "authorized_at_utc", "valid_until_utc", "scope",
            )} if local_profile else None
        ),
        "evidence_boundary": "Catalog integrity and routing audit only; it does not qualify a model, grant legal rights, or replace source-specific content audits.",
    }
    return inventory, route_catalog, errors



def inspect_artifacts(
    artifacts: list[dict[str, Any]], verify_hashes: bool, *, hash_splits: set[str] | None = None,
    repo_path: Callable[..., Path], is_file: Callable[[Path], bool], file_size: Callable[[Path], int],
    sha256_file: Callable[[Path], str],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Inspect artifacts with explicit path, filesystem and digest dependencies."""
    inspected = []
    problems = []
    hashes_by_path: dict[Path, str] = {}
    for artifact in artifacts:
        record = dict(artifact)
        # Measurements must come from this inspection, never manifest-provided fields.
        record.pop("actual_sha256", None)
        record.pop("actual_bytes", None)
        record["hash_status"] = "not_verified"
        try:
            path = repo_path(artifact["path"], context="dataset artifact path")
        except ValueError as error:
            record["integrity"] = "invalid_path"
            record["exists"] = False
            problems.append(str(error))
            inspected.append(record)
            continue
        if not is_file(path):
            record["integrity"] = "missing"
            record["exists"] = False
            problems.append(f"missing artifact: {artifact['path']}")
            inspected.append(record)
            continue
        record["exists"] = True
        actual_bytes = file_size(path)
        record["actual_bytes"] = actual_bytes
        if artifact.get("expected_bytes") is not None and actual_bytes != artifact["expected_bytes"]:
            record["integrity"] = "size_mismatch"
            problems.append(
                f"artifact size mismatch for {artifact['path']}: "
                f"{actual_bytes} != {artifact['expected_bytes']}"
            )
            inspected.append(record)
            continue
        should_hash = verify_hashes and (hash_splits is None or artifact.get("split") in hash_splits)
        if should_hash and artifact.get("expected_sha256"):
            if path not in hashes_by_path:
                hashes_by_path[path] = sha256_file(path)
            actual_hash = hashes_by_path[path]
            record["actual_sha256"] = actual_hash
            if actual_hash != artifact["expected_sha256"]:
                record["hash_status"] = "mismatch"
                record["integrity"] = "hash_mismatch"
                problems.append(f"artifact SHA-256 mismatch: {artifact['path']}")
                inspected.append(record)
                continue
            record["hash_status"] = "verified"
        record["integrity"] = "verified_hash" if record.get("actual_sha256") else "present_size_checked"
        inspected.append(record)
    return inspected, problems


def audit_index_coverage(store: Any, *, decisions: list[Any], purpose: str, record_ids: list[str],
                         model_revision: str, max_chunks: int = 10000) -> dict[str, Any]:
    """Count blank and indexed chunks only for explicitly authorized audit records.

    This reads chunk content to apply the same Python whitespace rule used by
    embedding_candidates; it is not the metadata-only whole-catalog scanner.
    Caller must own the connection and recheck at the publication boundary.
    """
    if purpose != "audit_content_review":
        raise PermissionError("content coverage is restricted to audit review")
    if (not isinstance(record_ids, list) or not 1 <= len(record_ids) <= 100
            or any(not isinstance(item, str) or not item for item in record_ids)
            or len(set(record_ids)) != len(record_ids)
            or not isinstance(model_revision, str) or not model_revision
            or isinstance(max_chunks, bool) or not isinstance(max_chunks, int) or not 1 <= max_chunks <= 10000):
        raise ValueError("coverage requires 1-100 distinct records, a model revision and a bounded chunk limit")
    version = store.connection.execute("PRAGMA data_version").fetchone()[0]
    generation = store.generation()
    allowed = store._authorized_record_ids(decisions, purpose)
    requested = set(record_ids)
    if not requested.issubset(allowed):
        raise PermissionError("coverage scope is not fully authorized")
    store._set_authorized_scope({key: allowed[key] for key in requested})
    placeholders = ",".join("?" for _ in record_ids)
    sql = ("SELECT c.content, e.chunk_id FROM chunks c JOIN records r ON r.id=c.record_stable_id "
           "JOIN governance_authorized_scope s ON s.record_id=c.record_stable_id "
           "AND s.dataset_id=c.dataset_id AND s.split=c.split "
           "LEFT JOIN chunk_embeddings e ON e.chunk_id=c.id AND e.model_revision=? "
           f"WHERE c.record_stable_id IN ({placeholders}) AND c.revoked=0 AND r.revoked=0 LIMIT ?")
    counts = {"indexed_nonblank": 0, "unindexed_nonblank": 0, "indexed_blank": 0, "unindexed_blank": 0}
    for index, row in enumerate(store.connection.execute(sql, [model_revision, *record_ids, max_chunks + 1])):
        if index >= max_chunks:
            raise ValueError("coverage exceeds its chunk limit")
        content, embedding_id = row
        if not isinstance(content, str):
            raise ValueError("coverage encountered invalid chunk content")
        key = ("indexed" if embedding_id is not None else "unindexed") + ("_nonblank" if content.strip() else "_blank")
        counts[key] += 1
    latest = store._authorized_record_ids(decisions, purpose)
    if (store.generation() != generation or store.connection.execute("PRAGMA data_version").fetchone()[0] != version
            or any(latest.get(key) != allowed[key] for key in requested)):
        raise PermissionError("coverage scope or database changed during inspection")
    return {"scope": "explicit_authorized_audit_records", "record_count": len(requested),
            "model_revision": model_revision, "generation": generation,
            "blank_rule": "python-str-strip", "chunk_counts": counts,
            "eligibility": "not_evaluated", "vector_integrity": "not_evaluated"}


def scan_page(
    database: Path | str,
    *,
    cursor: str | None = None,
    limit: int = 100,
    expected_generation: str | None = None,
    timeout_seconds: float = 2.0,
    cancelled: Callable[[], bool] | None = None,
    include_content_sha256: bool = False,
) -> dict[str, Any]:
    """Read a keyset page and index counts under one read-only SQLite snapshot.

    The generation binds pages only to mutations that update store_meta. A
    same-connection data-version check additionally detects external commits
    during each page. Neither is a tamper-proof snapshot or authorization
    decision. Interrupted or changed pages never return partial counts.
    """
    if cursor is not None and (not isinstance(cursor, str) or not cursor):
        raise ValueError("cursor must be a nonempty record ID or None")
    if cursor is not None and (not isinstance(expected_generation, str) or not expected_generation):
        raise ValueError("resuming a cursor requires its expected generation")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
        raise ValueError("limit must be an integer in [1, 500]")
    if not isinstance(include_content_sha256, bool):
        raise ValueError("include_content_sha256 must be a boolean")
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not 0 < timeout_seconds <= 60:
        raise ValueError("timeout_seconds must be in (0, 60]")
    deadline = time.monotonic() + timeout_seconds
    conn = None
    try:
        conn = sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True,
                               timeout=min(timeout_seconds, 1.0), isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        conn.set_progress_handler(lambda: int(time.monotonic() >= deadline or bool(cancelled and cancelled())), 1000)
        if time.monotonic() >= deadline or (cancelled and cancelled()):
            return {"status": "partial", "next_cursor": cursor, "reason": "cancelled_or_timeout"}
        data_version = int(conn.execute("PRAGMA data_version").fetchone()[0])
        conn.execute("BEGIN")
        row = conn.execute("SELECT value FROM store_meta WHERE key='generation'").fetchone()
        if row is None:
            raise ValueError("governance generation is missing")
        generation = str(row[0])
        if expected_generation is not None and generation != expected_generation:
            return {"status": "stale", "next_cursor": cursor, "generation": generation}
        sql = ("SELECT id,dataset_id,split,upstream_revision,revoked"
               + (",content_sha256" if include_content_sha256 else "") + " FROM records ")
        sql += "WHERE id>? ORDER BY id LIMIT ?" if cursor is not None else "ORDER BY id LIMIT ?"
        parameters = (cursor, limit + 1) if cursor is not None else (limit + 1,)
        records = [dict(row) for row in conn.execute(sql, parameters)]
        more = len(records) > limit
        records = records[:limit]
        ids = [record["id"] for record in records]
        chunks: list[dict[str, Any]] = []
        embeddings: list[dict[str, Any]] = []
        if ids:
            placeholders = ",".join("?" for _ in ids)
            chunks = [dict(row) for row in conn.execute(
                "SELECT c.record_stable_id,c.revoked,COUNT(*) AS count FROM chunks c "
                f"WHERE c.record_stable_id IN ({placeholders}) GROUP BY c.record_stable_id,c.revoked", ids
            )]
            embeddings = [dict(row) for row in conn.execute(
                "SELECT c.record_stable_id,c.revoked,e.model_revision,COUNT(*) AS count "
                "FROM chunks c JOIN chunk_embeddings e ON e.chunk_id=c.id "
                f"WHERE c.record_stable_id IN ({placeholders}) "
                "GROUP BY c.record_stable_id,c.revoked,e.model_revision", ids
            )]
        if time.monotonic() >= deadline or (cancelled and cancelled()):
            return {"status": "partial", "next_cursor": cursor, "reason": "cancelled_or_timeout"}
        conn.execute("ROLLBACK")
        if int(conn.execute("PRAGMA data_version").fetchone()[0]) != data_version:
            current = conn.execute("SELECT value FROM store_meta WHERE key='generation'").fetchone()
            return {"status": "stale", "next_cursor": cursor, "reason": "database_changed_during_page",
                    "generation": str(current[0]) if current is not None else generation}
        return {"status": "partial" if more else "complete", "generation": generation,
                "next_cursor": records[-1]["id"] if more else None, "records": records,
                "chunks": chunks, "embeddings": embeddings}
    except sqlite3.OperationalError as exc:
        if "interrupt" in str(exc).lower():
            return {"status": "partial", "next_cursor": cursor, "reason": "cancelled_or_timeout"}
        return {"status": "failed", "next_cursor": cursor, "reason": str(exc)}
    finally:
        if conn is not None:
            conn.close()


def summarize_index_coverage(page: dict[str, Any], registered_revisions: Sequence[str]) -> dict[str, Any]:
    """Summarize one completed page without claiming authorization or training eligibility."""
    if "records" not in page:
        raise ValueError("page has no complete record data")
    revisions = set(registered_revisions)
    if not revisions or any(not isinstance(revision, str) or not revision for revision in revisions):
        raise ValueError("at least one registered model revision is required")
    records = {record["id"]: record for record in page["records"]}
    record_counts: Counter[tuple[str, str, str]] = Counter()
    chunk_counts: Counter[tuple[str, str, str]] = Counter()
    embedding_counts: Counter[tuple[str, str, str, str, str]] = Counter()
    for record in records.values():
        status = "revoked" if record["revoked"] else "authorization_unassessed"
        record_counts[(record["dataset_id"], record["split"], status)] += 1
    for item in page["chunks"]:
        record = records[item["record_stable_id"]]
        status = "revoked" if record["revoked"] or item["revoked"] else "authorization_unassessed"
        chunk_counts[(record["dataset_id"], record["split"], status)] += item["count"]
    for item in page["embeddings"]:
        record = records[item["record_stable_id"]]
        status = "revoked" if record["revoked"] or item["revoked"] else "authorization_unassessed"
        revision = item["model_revision"]
        registration = "registered" if revision in revisions else "unregistered"
        embedding_counts[(record["dataset_id"], record["split"], status, revision, registration)] += item["count"]
    def rows(counter: Counter, names: tuple[str, ...]) -> list[dict[str, Any]]:
        return [dict(zip((*names, "count"), (*key, value), strict=True)) for key, value in sorted(counter.items())]
    return {"generation": page.get("generation"), "status": page["status"],
            "next_cursor": page["next_cursor"], "eligibility": "not_evaluated",
            "records": rows(record_counts, ("dataset_id", "split", "status")),
            "chunks": rows(chunk_counts, ("dataset_id", "split", "status")),
            "embeddings": rows(embedding_counts,
                               ("dataset_id", "split", "status", "model_revision", "model_registration"))}
