"""Adapt evidence-window deliveries to the existing RAG5 transactional ledger."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

from ...policy.contract import _policy_version
from ...provenance.identity import stable_id
from ...rag5.contracts import make_evidence_bundle, make_training_plan, sha256
from ...rag5.ledger import RAG5Ledger
from ...runtime.context import current_runtime_context
from ...runtime.training_snapshot import artifact_sha256
from .delivery import verify_train_delivery


@dataclass(frozen=True)
class RAG5WindowLease:
    """One reserved/read RAG5 batch whose tensors came from a train delivery."""

    plan: dict[str, Any]
    bundle: dict[str, Any]
    batch_id: str
    delivery: dict[str, Any]
    examples: list[dict[str, Any]]
    read_receipt: dict[str, Any]


def _artifact_dependencies(loader: Any) -> dict[str, str]:
    output: dict[str, str] = {}
    repository_root = _workspace_root()
    for label, path_value in (("tokenizer", loader.tokenizer_path),
                              ("preprocessing", loader.preprocessing_path)):
        supplied = Path(path_value)
        if supplied.is_symlink():
            raise PermissionError(f"RAG5-bound {label} artifact cannot be a symlink")
        path = supplied.resolve(strict=True)
        try:
            path.relative_to(repository_root)
        except ValueError as error:
            raise PermissionError("RAG5-bound tokenizer and preprocessing artifacts must be repository-local") from error
        dependencies = [path] if path.is_file() else sorted(item for item in path.rglob("*") if item.is_file())
        if not dependencies or any(item.is_symlink() or not item.resolve().is_relative_to(path)
                                   for item in dependencies):
            raise PermissionError(f"RAG5-bound {label} directory is empty or contains an unsafe file")
        for dependency in dependencies:
            relative = dependency.relative_to(repository_root).as_posix()
            key, digest = RAG5Ledger.external_file_dependency(relative)
            output[key] = digest
        expected = loader.snapshot[f"{label}_sha256"]
        if artifact_sha256(path) != expected:
            raise PermissionError(f"{label} artifact changed from the governed training snapshot")
    return output


def _workspace_root() -> Path:
    return current_runtime_context().require_project_root()


def _parse_utc(value: str, label: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError(f"{label} must be an ISO-8601 timestamp") from error
    if parsed.tzinfo is None:
        raise ValueError(f"{label} must include a timezone")
    return parsed.astimezone(UTC)


def _citations_for_delivery(snapshot: dict[str, Any], delivery: dict[str, Any]) -> list[dict[str, Any]]:
    ranking = snapshot.get("selection_trace", {}).get("rag_ranking") or {}
    ranked_rows = ranking.get("ranked_records", [])
    rank_by_id = {row.get("record_id"): row for row in ranked_rows if isinstance(row, dict)}
    citations: list[dict[str, Any]] = []
    for record_ref in delivery["record_refs"]:
        record_id = record_ref["record_id"]
        ranked = rank_by_id.get(record_id)
        if not isinstance(ranked, dict):
            raise PermissionError("every selected training record must retain its exact ranked source evidence")
        span_by_id = {
            span.get("span_id"): span for span in ranked.get("evidence_spans", [])
            if isinstance(span, dict) and isinstance(span.get("span_id"), str)
        }
        windows = [ref for ref in delivery["window_refs"] if ref["record_id"] == record_id]
        selected_span_ids = {span_id for ref in windows for span_id in ref.get("evidence_span_ids", [])}
        if not selected_span_ids or not selected_span_ids <= span_by_id.keys():
            raise PermissionError("training windows are detached from frozen retrieval evidence spans")
        chunk_spans: dict[str, set[str]] = {}
        chunk_digests: dict[str, str] = {}
        for span_id in selected_span_ids:
            span = span_by_id[span_id]
            chunk_id, chunk_sha256 = span.get("chunk_id"), span.get("chunk_sha256")
            if (not isinstance(chunk_id, str) or not chunk_id
                    or not isinstance(chunk_sha256, str) or len(chunk_sha256) != 64):
                raise PermissionError("retrieval span lacks a content-addressed source chunk")
            previous = chunk_digests.get(chunk_id)
            if previous is not None and previous != chunk_sha256:
                raise PermissionError("one retrieved chunk identity has conflicting content digests")
            chunk_digests[chunk_id] = chunk_sha256
            chunk_spans.setdefault(chunk_id, set()).add(span_id)
        for chunk_id in sorted(chunk_spans):
            window_ids = sorted(
                ref["window_id"] for ref in windows
                if chunk_spans[chunk_id].intersection(ref.get("evidence_span_ids", []))
            )
            if not window_ids:
                raise PermissionError("RAG5 chunk citation does not support any selected training window")
            citations.append({
                "record_id": record_id,
                "chunk_id": chunk_id,
                "content_sha256": chunk_digests[chunk_id],
                "window_manifest_id": delivery["delivery_id"],
                "window_ids_sha256": hashlib.sha256(json.dumps(
                    window_ids, separators=(",", ":"),
                ).encode("utf-8")).hexdigest(),
            })
    return sorted(citations, key=lambda row: (row["record_id"], row["chunk_id"]))


def _load_state_conditioned_parent_plan(
    ledger: RAG5Ledger,
    plan_id: str,
    *,
    snapshot: dict[str, Any],
    record_ids: list[str],
) -> dict[str, Any]:
    """Require a current RAG7 v3 state plan before registering its window child."""
    if not isinstance(plan_id, str) or not plan_id:
        raise ValueError("state-conditioned parent plan ID must be nonempty")
    parent, _bundle = ledger.load_plan(plan_id)
    if (parent.get("plan_id") != plan_id
            or parent.get("snapshot_id") != snapshot.get("snapshot_id")
            or parent.get("route") != snapshot.get("route")
            or not set(record_ids) <= set(parent.get("record_ids", []))):
        raise PermissionError("state-conditioned parent plan does not cover this snapshot and delivery scope")

    need_plan = None
    state_binding = None
    dependencies = parent.get("dependencies", {})
    for dependency_key in dependencies:
        prefix, separator, object_id = dependency_key.partition(":")
        if prefix != "object" or not separator:
            continue
        row = ledger.connection.execute(
            "SELECT object_kind,payload_json,payload_sha256,status FROM rag5_objects WHERE object_id=?",
            (object_id,),
        ).fetchone()
        if row is None or row["status"] != "current" or dependencies[dependency_key] != row["payload_sha256"]:
            continue
        payload = json.loads(row["payload_json"])
        if row["object_kind"] == "rag7_training_need_plan":
            need_plan = payload
        elif row["object_kind"] == "rag7_demand_snapshot_binding":
            state_binding = payload

    if not isinstance(need_plan, dict) or not isinstance(state_binding, dict):
        raise PermissionError("state-conditioned parent plan lacks its RAG7 need and snapshot-binding objects")
    from ...rag7.core.training_demand.compiler import verify_training_need_plan

    if (state_binding.get("schema_version") != "newera-rag7-rag5-demand-snapshot-binding-v3"
            or not verify_training_need_plan(need_plan)
            or state_binding.get("training_need_plan_sha256") != need_plan.get("plan_sha256")):
        raise PermissionError("parent plan is not bound to an integrity-checked RAG7 v3 state receipt")
    state_body = {key: value for key, value in state_binding.items() if key != "binding_sha256"}
    state_plan = state_binding.get("state_plan_binding")
    state_validation = state_binding.get("state_history_validation")
    evaluation = need_plan.get("evaluation_binding")
    if (not isinstance(state_plan, dict) or not isinstance(state_validation, dict)
            or not isinstance(evaluation, dict)):
        raise PermissionError("parent state receipt is missing freshness or state-plan binding")
    state_plan_body = {key: value for key, value in state_plan.items() if key != "binding_sha256"}
    event_binding = {
        "state_event_id": evaluation.get("evaluation_event_id"),
        "ledger_event_sha256": evaluation.get("evaluation_event_sha256"),
        "checkpoint_sha256": evaluation.get("checkpoint_sha256"),
        "checkpoint_step": evaluation.get("checkpoint_step"),
        "dev_suite_id": evaluation.get("suite_id"),
        "dev_suite_sha256": evaluation.get("suite_sha256"),
        "observed_at_utc": evaluation.get("observed_at_utc"),
        "split": evaluation.get("evaluation_split"),
    }
    if (state_binding.get("binding_sha256") != sha256(state_body)
            or state_plan.get("binding_sha256") != sha256(state_plan_body)
            or state_plan.get("plan_sha256") != need_plan.get("plan_sha256")
            or any(state_plan.get(key) != value for key, value in event_binding.items())
            or state_validation.get("status") != "fresh"
            or state_validation.get("proposal_allowed") is not True
            or state_validation.get("latest_event_id") != state_plan.get("state_event_id")
            or state_validation.get("latest_event_sha256") != state_plan.get("state_event_sha256")
            or state_validation.get("latest_step") != state_plan.get("checkpoint_step")
            or state_validation.get("latest_checkpoint_sha256") != state_plan.get("checkpoint_sha256")
            or state_validation.get("development_suite_id") != state_plan.get("dev_suite_id")
            or state_validation.get("development_suite_sha256") != state_plan.get("dev_suite_sha256")
            or state_validation.get("latest_observed_at_utc") != state_plan.get("observed_at_utc")):
        raise PermissionError("parent RAG7 state receipt is stale or detached from its learner event")
    return parent


class RAG5WindowDelivery:
    """Register, reserve, read, and fence window manifests through one RAG5 ledger.

    RAG5 ``reserved`` is the lease state. The adapter relies on its existing
    immutable plan, source dependency vector, receipt transitions, live store
    authorizer, and optimizer fence; it does not create a parallel queue ledger.
    """

    def __init__(self, loader: Any, ledger: RAG5Ledger, *, lease_seconds: int = 900):
        if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, int) or not 30 <= lease_seconds <= 3600:
            raise ValueError("RAG5 window lease must be bounded between 30 and 3600 seconds")
        store = getattr(loader, "store", None)
        if (store is None or getattr(store, "connection", None) is not ledger.connection
                or getattr(store, "rag5", None) is not ledger or ledger.live_batch_authorizer is None):
            raise PermissionError("window delivery requires the store's authoritative RAG5 ledger and live authorizer")
        self.loader = loader
        self.ledger = ledger
        self.lease_seconds = lease_seconds

    def register(
        self,
        delivery: dict[str, Any],
        *,
        state_conditioned_plan_id: str | None = None,
    ) -> dict[str, Any]:
        """Publish the exact window manifest, RAG5 evidence bundle, and one-batch plan."""
        snapshot = self.loader.snapshot
        verify_train_delivery(snapshot, delivery)
        if (self.loader.current_snapshot_id != snapshot.get("governance_snapshot_id")
                or snapshot.get("route") != "causal_pretraining"
                or snapshot.get("purpose") != "causal_pretraining"):
            raise PermissionError("RAG5 window delivery requires a current causal-pretraining snapshot")
        record_refs = delivery["record_refs"]
        record_ids = [row["record_id"] for row in record_refs]
        state_parent = None
        if state_conditioned_plan_id is not None:
            state_parent = _load_state_conditioned_parent_plan(
                self.ledger, state_conditioned_plan_id, snapshot=snapshot, record_ids=record_ids,
            )
        artifacts = _artifact_dependencies(self.loader)
        dependencies = self.ledger.capture_record_versions(record_ids, purpose=delivery["purpose"])
        dependencies["policy:access"] = _policy_version()
        dependencies.update(artifacts)
        if state_parent is not None:
            dependencies["object:" + state_parent["plan_id"]] = sha256(state_parent)
        snapshot_object_id = stable_id("governed_training_snapshot_binding", {
            "snapshot_id": snapshot["snapshot_id"],
        })
        delivery_object_id = delivery["delivery_id"]
        snapshot_dependencies = dict(dependencies)
        delivery_dependencies = {**dependencies, "object:" + snapshot_object_id: sha256(snapshot)}
        registration_id = stable_id("governed_train_delivery_registration", {
            "delivery_id": delivery_object_id,
        })
        existing = self.ledger.connection.execute(
            "SELECT object_kind,payload_json,status FROM rag5_objects WHERE object_id=?",
            (registration_id,),
        ).fetchone()
        if existing is not None:
            if existing["object_kind"] != "governed_train_delivery_registration" or existing["status"] != "current":
                raise PermissionError("existing RAG5 window registration is invalidated")
            receipt = json.loads(existing["payload_json"])
            if receipt.get("delivery_id") != delivery_object_id:
                raise PermissionError("RAG5 registration object is detached from the window manifest")
            plan, bundle = self.ledger.load_plan(receipt["plan_id"])
            if (receipt.get("schema_version") != "newera-rag5-window-registration-v1"
                    or receipt.get("snapshot_id") != delivery["snapshot_id"]
                    or receipt.get("state_conditioned_plan_id") != state_conditioned_plan_id
                    or receipt.get("target_count") != delivery["target_count"]
                    or receipt.get("window_count") != delivery["window_count"]
                    or bundle.get("evidence") != _citations_for_delivery(snapshot, delivery)
                    or "object:" + delivery_object_id not in plan.get("dependencies", {})):
                raise PermissionError("existing RAG5 plan is detached from the current window manifest")
            return {**receipt, "plan": plan, "bundle": bundle}

        ranking = snapshot.get("selection_trace", {}).get("rag_ranking") or {}
        observed_generation = ranking.get("store_generation")
        if isinstance(observed_generation, bool) or not isinstance(observed_generation, int):
            raise PermissionError("frozen retrieval ranking lacks its governed store generation")
        citations = _citations_for_delivery(snapshot, delivery)

        now = datetime.now(UTC)
        expiry = now + timedelta(seconds=self.lease_seconds)
        for row in record_refs:
            purpose_expiry = row.get("purpose_valid_until")
            if purpose_expiry:
                expiry = min(expiry, _parse_utc(purpose_expiry, "source purpose validity"))
        if expiry <= now:
            raise PermissionError("a selected record's training-purpose grant has expired")
        if state_parent is not None:
            parent_expiry = _parse_utc(state_parent["valid_until_utc"], "state-conditioned parent plan validity")
            expiry = min(expiry, parent_expiry)
        if expiry <= now:
            raise PermissionError("state-conditioned plan expires before its window delivery can be registered")
        timestamp = now.isoformat(timespec="seconds")
        try:
            self.ledger.connection.execute("BEGIN IMMEDIATE")
            self.ledger.put_object(snapshot_object_id, "governed_training_snapshot", snapshot,
                                   snapshot_dependencies)
            self.ledger.put_object(delivery_object_id, "governed_train_delivery", delivery,
                                   delivery_dependencies)
            bundle_dependencies = {
                **delivery_dependencies,
                "object:" + delivery_object_id: sha256(delivery),
            }
            bundle = make_evidence_bundle(
                query="governed train window delivery " + delivery_object_id,
                purpose=delivery["purpose"], split="train", dependencies=bundle_dependencies,
                evidence=citations, selected_record_ids=record_ids, exclusions=[],
                token_budget=delivery["target_count"],
                observed_store_generation=observed_generation, created_at_utc=timestamp,
            )
            batch_id = "rag5-window:" + hashlib.sha256(delivery_object_id.encode("utf-8")).hexdigest()[:24]
            plan = make_training_plan(
                bundle=bundle, route=delivery["route"], snapshot_id=delivery["snapshot_id"],
                record_ids=record_ids, tokenizer_sha256=delivery["tokenizer_sha256"],
                preprocessing_sha256=delivery["preprocessing_sha256"],
                seed=delivery["selection_policy"]["seed"], max_tokens=delivery["target_count"],
                batches=[{"batch_id": batch_id, "record_ids": record_ids}],
                valid_until_utc=expiry.isoformat(timespec="seconds"),
                policy_sha256=_policy_version().rsplit(":", 1)[-1],
            )
            self.ledger.register_delivery(bundle, plan)
            receipt = {
                "schema_version": "newera-rag5-window-registration-v1",
                "delivery_id": delivery_object_id,
                "snapshot_id": delivery["snapshot_id"],
                "state_conditioned_plan_id": state_conditioned_plan_id,
                "plan_id": plan["plan_id"],
                "bundle_id": bundle["bundle_id"],
                "batch_id": batch_id,
                "target_count": delivery["target_count"],
                "window_count": delivery["window_count"],
                "valid_until_utc": expiry.isoformat(timespec="seconds"),
                "created_at_utc": timestamp,
            }
            registration_dependencies = {"object:" + plan["plan_id"]: sha256(plan)}
            self.ledger.put_object(registration_id, "governed_train_delivery_registration", receipt,
                                   registration_dependencies)
            self.ledger.connection.commit()
        except BaseException:
            self.ledger.connection.rollback()
            raise
        return {**receipt, "plan": plan, "bundle": bundle}

    def lease(self, delivery: dict[str, Any], plan: dict[str, Any]) -> RAG5WindowLease:
        """Reserve, materialize under live checks, and record one exact RAG5 read."""
        verify_train_delivery(self.loader.snapshot, delivery)
        if self.loader.current_snapshot_id != self.loader.snapshot.get("governance_snapshot_id"):
            raise PermissionError("window delivery is not attached to the loader's current governance snapshot")
        current_plan, bundle = self.ledger.load_plan(plan.get("plan_id", ""))
        if (current_plan != plan or current_plan.get("snapshot_id") != delivery["snapshot_id"]
                or "object:" + delivery["delivery_id"] not in current_plan["dependencies"]
                or bundle["token_budget"] != delivery["target_count"]
                or bundle.get("evidence") != _citations_for_delivery(self.loader.snapshot, delivery)):
            raise PermissionError("RAG5 plan is detached from the exact train delivery manifest")
        registration = self.ledger.connection.execute(
            "SELECT 1 FROM rag5_objects WHERE object_id=? AND object_kind='governed_train_delivery' "
            "AND status='current'", (delivery["delivery_id"],),
        ).fetchone()
        if registration is None:
            raise PermissionError("RAG5 train delivery manifest is absent or invalidated")
        registration_id = stable_id("governed_train_delivery_registration", {
            "delivery_id": delivery["delivery_id"],
        })
        registration_row = self.ledger.connection.execute(
            "SELECT payload_json,status FROM rag5_objects WHERE object_id=? "
            "AND object_kind='governed_train_delivery_registration'", (registration_id,),
        ).fetchone()
        if registration_row is None or registration_row["status"] != "current":
            raise PermissionError("RAG5 window registration is absent or invalidated")
        registration_payload = json.loads(registration_row["payload_json"])
        if (registration_payload.get("plan_id") != plan["plan_id"]
                or registration_payload.get("bundle_id") != bundle["bundle_id"]
                or registration_payload.get("delivery_id") != delivery["delivery_id"]):
            raise PermissionError("RAG5 registration receipt is detached from its plan or evidence bundle")
        batch_id = next(row["batch_id"] for row in plan["batches"] if row["record_ids"] == sorted(
            ref["record_id"] for ref in delivery["record_refs"]
        ))
        self.ledger.reserve_batch(plan, batch_id)
        try:
            examples = self.loader.load_train_delivery(delivery)
            actual_targets = sum(int(example["effective_tokens"]) for example in examples)
            if actual_targets != delivery["target_count"]:
                raise PermissionError("materialized targets differ from the registered RAG5 window budget")
            read_receipt = self.ledger.mark_batch_read(plan, batch_id, effective_targets=actual_targets)
        except BaseException:
            self.ledger.recover_uncommitted_read(plan, batch_id)
            raise
        return RAG5WindowLease(plan, bundle, batch_id, delivery, examples, read_receipt)

    @contextmanager
    def optimizer_fence(self, lease: RAG5WindowLease, **kwargs: Any) -> Iterator[Any]:
        """Delegate the exact read to the authoritative RAG5 optimizer fence."""
        latest = self.ledger.last_receipt(lease.plan["plan_id"], lease.batch_id)
        if (latest is None or latest.get("state") != "read"
                or latest.get("receipt_id") != lease.read_receipt.get("receipt_id")
                or latest.get("effective_targets") != lease.delivery["target_count"]):
            raise PermissionError("window batch is no longer in its exact reserved/read state")
        with self.ledger.optimizer_fence(
            lease.plan,
            batch_id=lease.batch_id,
            expected_versions=lease.plan["dependencies"],
            **kwargs,
        ) as fence:
            yield fence


__all__ = ["RAG5WindowDelivery", "RAG5WindowLease"]
