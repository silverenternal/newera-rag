"""Canonical, content-addressed contracts connecting evidence to training updates."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from typing import Any

from ..policy.contract import Purpose, ROUTE_BY_PURPOSE

TRAINING_PURPOSES = frozenset({Purpose.CAUSAL_PRETRAINING, Purpose.INSTRUCTION_SFT,
                               Purpose.DEFENSIVE_SECURITY_SFT, Purpose.STRUCTURED_GENERATION})


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256(value: Any) -> str:
    payload = value if isinstance(value, bytes) else canonical_json(value)
    return hashlib.sha256(payload).hexdigest()


def _utc(value: str, label: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be an ISO-8601 timestamp")
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{label} must be an ISO-8601 timestamp") from error
    if result.tzinfo is None:
        raise ValueError(f"{label} must include a timezone")
    return result.astimezone(UTC)


def _versions(value: dict[str, str]) -> dict[str, str]:
    if not isinstance(value, dict) or not value:
        raise ValueError("a delivery contract needs at least one versioned dependency")
    output = {}
    for key, version in value.items():
        if not isinstance(key, str) or not key.strip() or not isinstance(version, str) or not version:
            raise ValueError("dependency keys and versions must be nonempty strings")
        output[key] = version
    return dict(sorted(output.items()))


def make_evidence_bundle(*, query: str, purpose: str, split: str,
                         dependencies: dict[str, str], evidence: list[dict[str, Any]],
                         selected_record_ids: list[str], exclusions: list[dict[str, str]],
                         token_budget: int, observed_store_generation: int,
                         created_at_utc: str | None = None) -> dict[str, Any]:
    """Bind a query, evidence citations, scope, and exact dependency versions."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("evidence bundle query must be nonempty")
    if purpose not in TRAINING_PURPOSES or split != "train":
        raise PermissionError("training evidence bundles require an explicit purpose and train split")
    if not isinstance(token_budget, int) or isinstance(token_budget, bool) or token_budget < 1:
        raise ValueError("token budget must be a positive integer")
    if (not isinstance(observed_store_generation, int) or isinstance(observed_store_generation, bool)
            or observed_store_generation < 0):
        raise ValueError("observed store generation must be nonnegative")
    records = list(selected_record_ids)
    if any(not isinstance(item, str) or not item for item in records) or len(records) != len(set(records)):
        raise ValueError("selected record IDs must be unique nonempty strings")
    citations = []
    seen: set[str] = set()
    for item in evidence:
        if not isinstance(item, dict):
            raise TypeError("evidence citations must be objects")
        citation = dict(item)
        record_id = citation.get("record_id")
        chunk_id = citation.get("chunk_id")
        digest = citation.get("content_sha256")
        if (not isinstance(record_id, str) or record_id not in records
                or not isinstance(chunk_id, str) or not chunk_id
                or not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None):
            raise ValueError("evidence citation must bind a selected record and a content digest")
        if chunk_id in seen:
            raise ValueError("evidence chunk IDs must be unique")
        if any(key in citation for key in ("content", "text", "body", "payload")):
            raise ValueError("evidence bundles store citations and hashes, not copied source text")
        seen.add(chunk_id)
        citations.append(citation)
    if records and not citations:
        raise ValueError("a positive evidence bundle requires at least one exact citation")
    if {citation["record_id"] for citation in citations} != set(records):
        raise ValueError("every selected record requires its own exact citation")
    if not records and not exclusions:
        raise ValueError("an empty evidence bundle must explain its exclusions")
    excluded = []
    for item in exclusions:
        if (not isinstance(item, dict) or not isinstance(item.get("candidate_id"), str)
                or not isinstance(item.get("reason"), str) or not item["reason"]):
            raise ValueError("exclusions require a candidate ID and a deterministic reason")
        excluded.append({"candidate_id": item["candidate_id"], "reason": item["reason"]})
    body = {
        "schema_version": "newera-rag5-evidence-bundle-v1",
        "query_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
        "purpose": purpose,
        "split": split,
        "dependencies": _versions(dependencies),
        "selected_record_ids": sorted(records),
        "evidence": sorted(citations, key=lambda row: (row["record_id"], row["chunk_id"])),
        "exclusions": sorted(excluded, key=lambda row: (row["candidate_id"], row["reason"])),
        "token_budget": token_budget,
        "observed_store_generation": observed_store_generation,
        "created_at_utc": created_at_utc or datetime.now(UTC).isoformat(timespec="seconds"),
    }
    _utc(body["created_at_utc"], "created_at_utc")
    body["bundle_id"] = "urn:newera:rag5:evidence:" + sha256(body)
    return body


def validate_evidence_bundle(bundle: dict[str, Any]) -> None:
    if not isinstance(bundle, dict) or bundle.get("schema_version") != "newera-rag5-evidence-bundle-v1":
        raise ValueError("unsupported evidence bundle schema")
    identity = {key: value for key, value in bundle.items() if key != "bundle_id"}
    expected = "urn:newera:rag5:evidence:" + sha256(identity)
    if bundle.get("bundle_id") != expected:
        raise ValueError("evidence bundle identity hash mismatch")
    if bundle.get("split") != "train":
        raise PermissionError("evidence bundle is not train-only")
    _versions(bundle.get("dependencies"))
    _utc(bundle.get("created_at_utc"), "created_at_utc")
    if not re.fullmatch(r"[0-9a-f]{64}", str(bundle.get("query_sha256", ""))):
        raise ValueError("evidence bundle query digest is malformed")
    rebuilt = make_evidence_bundle(
        query="semantic-validation", purpose=bundle.get("purpose"), split=bundle.get("split"),
        dependencies=bundle.get("dependencies"), evidence=bundle.get("evidence"),
        selected_record_ids=bundle.get("selected_record_ids"), exclusions=bundle.get("exclusions"),
        token_budget=bundle.get("token_budget"), observed_store_generation=bundle.get("observed_store_generation"),
        created_at_utc=bundle.get("created_at_utc"),
    )
    expected_body = {key: value for key, value in rebuilt.items() if key not in {"bundle_id", "query_sha256"}}
    actual_body = {key: value for key, value in bundle.items() if key not in {"bundle_id", "query_sha256"}}
    if actual_body != expected_body:
        raise ValueError("evidence bundle fields are malformed or noncanonical")


def make_training_plan(*, bundle: dict[str, Any], route: str, snapshot_id: str,
                       record_ids: list[str], tokenizer_sha256: str,
                       preprocessing_sha256: str, seed: int, max_tokens: int,
                       batches: list[dict[str, Any]], valid_until_utc: str,
                       policy_sha256: str) -> dict[str, Any]:
    validate_evidence_bundle(bundle)
    if ROUTE_BY_PURPOSE.get(bundle["purpose"]) != route:
        raise PermissionError("training plan route does not match its evidence purpose")
    if not route or not snapshot_id or not re.fullmatch(r"[0-9a-f]{64}", tokenizer_sha256):
        raise ValueError("plan requires a route, snapshot, and tokenizer digest")
    if not re.fullmatch(r"[0-9a-f]{64}", preprocessing_sha256) or not re.fullmatch(
            r"[0-9a-f]{64}", policy_sha256):
        raise ValueError("plan requires preprocessing and policy digests")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("plan seed must be a nonnegative integer")
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
        raise ValueError("plan token limit must be positive")
    if max_tokens > bundle["token_budget"]:
        raise PermissionError("training plan exceeds the evidence bundle token budget")
    _utc(valid_until_utc, "valid_until_utc")
    record_set = set(record_ids)
    if not record_set or len(record_set) != len(record_ids) or record_set != set(bundle["selected_record_ids"]):
        raise PermissionError("plan records must exactly equal the evidence bundle selection")
    if not isinstance(batches, list) or not batches:
        raise ValueError("plan must contain at least one delivery batch")
    seen_batches: set[str] = set()
    seen_records: set[str] = set()
    normalized_batches = []
    for batch in batches:
        batch_id = batch.get("batch_id") if isinstance(batch, dict) else None
        batch_records = batch.get("record_ids") if isinstance(batch, dict) else None
        if (not isinstance(batch_id, str) or not batch_id or batch_id in seen_batches
                or not isinstance(batch_records, list) or not batch_records):
            raise ValueError("batch plan requires unique IDs and nonempty record sets")
        if (len(batch_records) != len(set(batch_records)) or not set(batch_records) <= record_set
                or seen_records.intersection(batch_records)):
            raise ValueError("plan batches must partition selected records exactly once")
        seen_batches.add(batch_id)
        seen_records.update(batch_records)
        normalized_batches.append({"batch_id": batch_id, "record_ids": sorted(batch_records)})
    if seen_records != record_set:
        raise ValueError("plan batches do not cover every selected record")
    body = {
        "schema_version": "newera-rag5-training-plan-v1",
        "bundle_id": bundle["bundle_id"],
        "bundle_sha256": sha256(bundle),
        "route": route,
        "snapshot_id": snapshot_id,
        "record_ids": sorted(record_set),
        "dependencies": {
            **dict(bundle["dependencies"]),
            "object:" + bundle["bundle_id"]: sha256(bundle),
        },
        "observed_store_generation": bundle["observed_store_generation"],
        "tokenizer_sha256": tokenizer_sha256,
        "preprocessing_sha256": preprocessing_sha256,
        "policy_sha256": policy_sha256,
        "seed": seed,
        "max_tokens": max_tokens,
        "batches": sorted(normalized_batches, key=lambda row: row["batch_id"]),
        "valid_until_utc": _utc(valid_until_utc, "valid_until_utc").isoformat(timespec="seconds"),
    }
    body["plan_id"] = "urn:newera:rag5:plan:" + sha256(body)
    return body


def validate_training_plan(plan: dict[str, Any], bundle: dict[str, Any], *,
                           now_utc: str | None = None) -> None:
    if not isinstance(plan, dict) or plan.get("schema_version") != "newera-rag5-training-plan-v1":
        raise ValueError("unsupported training plan schema")
    validate_evidence_bundle(bundle)
    identity = {key: value for key, value in plan.items() if key != "plan_id"}
    if plan.get("plan_id") != "urn:newera:rag5:plan:" + sha256(identity):
        raise ValueError("training plan identity hash mismatch")
    if plan.get("bundle_id") != bundle.get("bundle_id") or plan.get("bundle_sha256") != sha256(bundle):
        raise PermissionError("training plan is detached from its evidence bundle")
    if any(plan.get("dependencies", {}).get(key) != value
           for key, value in bundle.get("dependencies", {}).items()):
        raise PermissionError("training plan dependency vector differs from evidence")
    if plan.get("dependencies", {}).get("object:" + bundle["bundle_id"]) != sha256(bundle):
        raise PermissionError("training plan does not depend on the exact evidence bundle")
    rebuilt = make_training_plan(
        bundle=bundle, route=plan.get("route"), snapshot_id=plan.get("snapshot_id"),
        record_ids=plan.get("record_ids"), tokenizer_sha256=plan.get("tokenizer_sha256"),
        preprocessing_sha256=plan.get("preprocessing_sha256"), seed=plan.get("seed"),
        max_tokens=plan.get("max_tokens"), batches=plan.get("batches"),
        valid_until_utc=plan.get("valid_until_utc"), policy_sha256=plan.get("policy_sha256"),
    )
    if plan != rebuilt:
        raise ValueError("training plan fields are malformed or noncanonical")
    expiry = _utc(plan.get("valid_until_utc"), "valid_until_utc")
    comparison_time = _utc(now_utc, "now_utc") if now_utc else datetime.now(UTC)
    if expiry <= comparison_time:
        raise PermissionError("training plan has expired")


def make_update_receipt(*, plan: dict[str, Any], batch_id: str, state: str,
                        record_ids: list[str], effective_targets: int,
                        actual_device: str, model_sha256: str | None = None,
                        optimizer_sha256: str | None = None, rng_sha256: str | None = None,
                        checkpoint_sha256: str | None = None, step: int | None = None,
                        parent_checkpoint_sha256: str | None = None,
                        created_at_utc: str | None = None) -> dict[str, Any]:
    allowed = {"reserved", "read", "update_started", "update_committed", "checkpoint_saved",
               "released", "uncertain", "recovered"}
    if state not in allowed:
        raise ValueError("unknown RAG5 update receipt state")
    planned = next((item for item in plan.get("batches", []) if item.get("batch_id") == batch_id), None)
    if planned is None or sorted(record_ids) != planned["record_ids"]:
        raise PermissionError("receipt records must exactly match the planned batch")
    if not isinstance(effective_targets, int) or isinstance(effective_targets, bool) or effective_targets < 0:
        raise ValueError("effective target count must be nonnegative")
    if state in {"update_committed", "checkpoint_saved"}:
        if actual_device != "cuda:0" or any(
                not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
                for value in (model_sha256, optimizer_sha256, rng_sha256, checkpoint_sha256)):
            raise PermissionError("committed GPU receipt requires cuda:0 and parameter/optimizer/RNG/checkpoint hashes")
    if step is not None and (not isinstance(step, int) or isinstance(step, bool) or step < 0):
        raise ValueError("receipt step must be nonnegative")
    if state in {"update_committed", "checkpoint_saved"} and step is not None and step > 1 \
            and parent_checkpoint_sha256 is None:
        raise ValueError("multi-step checkpoint receipt requires its parent checkpoint SHA-256")
    if parent_checkpoint_sha256 is not None:
        if state not in {"update_committed", "checkpoint_saved"}:
            raise ValueError("checkpoint parent is valid only for committed update/checkpoint receipts")
        if not isinstance(parent_checkpoint_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", parent_checkpoint_sha256) is None:
            raise ValueError("parent checkpoint digest must be a lowercase SHA-256")
        if parent_checkpoint_sha256 == checkpoint_sha256:
            raise ValueError("checkpoint cannot be its own parent")
    body = {
        "schema_version": (
            "newera-rag5-update-receipt-v2"
            if parent_checkpoint_sha256 is not None
            else "newera-rag5-update-receipt-v1"
        ),
        "plan_id": plan["plan_id"],
        "batch_id": batch_id,
        "state": state,
        "record_ids": sorted(record_ids),
        "effective_targets": effective_targets,
        "actual_device": actual_device,
        "model_sha256": model_sha256,
        "optimizer_sha256": optimizer_sha256,
        "rng_sha256": rng_sha256,
        "checkpoint_sha256": checkpoint_sha256,
        "step": step,
        "created_at_utc": created_at_utc or datetime.now(UTC).isoformat(timespec="seconds"),
    }
    if parent_checkpoint_sha256 is not None:
        body["parent_checkpoint_sha256"] = parent_checkpoint_sha256
    _utc(body["created_at_utc"], "created_at_utc")
    body["receipt_id"] = "urn:newera:rag5:receipt:" + sha256(body)
    return body
