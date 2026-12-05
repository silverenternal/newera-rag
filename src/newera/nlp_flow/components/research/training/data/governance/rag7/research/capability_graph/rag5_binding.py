"""Read-only adapter from exact RAG5 plans to environment probe arms."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import torch

from ....rag5.ledger import RAG5Ledger
from ..ablation.randomized_pilot import eligible_record_set_sha256
from .transport_probe_v2 import compile_environment_robust_probe
from ....runtime.gpu import require_rocm_cuda0


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_SPEC_FIELDS = {
    "arm_id", "plan_id", "batch_id", "governance_snapshot_id", "pool_id",
    "initial_state_sha256", "candidate_record_bindings", "protected_lcb", "gpu_seconds_per_unit",
}


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _valid_sha(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _load_current_plan_without_persisting_staleness(
    ledger: RAG5Ledger, plan_id: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Use RAG5's validator under a savepoint and roll back its read-time bookkeeping."""
    savepoint = "rag7_environment_probe_plan_read"
    ledger.connection.execute(f"SAVEPOINT {savepoint}")
    try:
        plan, bundle = ledger.load_plan(plan_id)
    except BaseException:
        ledger.connection.execute(f"ROLLBACK TO {savepoint}")
        ledger.connection.execute(f"RELEASE {savepoint}")
        raise
    ledger.connection.execute(f"ROLLBACK TO {savepoint}")
    ledger.connection.execute(f"RELEASE {savepoint}")
    return plan, bundle


def _run_live_authorizer_without_persisting(
    ledger: RAG5Ledger,
    authorizer: Any,
    plan: Mapping[str, Any],
    bundle: Mapping[str, Any],
    record_ids: Sequence[str],
) -> None:
    """Run the installed governance authorizer under a rollback-only savepoint."""
    savepoint = "rag7_environment_probe_authorization_read"
    ledger.connection.execute(f"SAVEPOINT {savepoint}")
    try:
        authorizer(dict(plan), dict(bundle), list(record_ids), None)
    except BaseException:
        ledger.connection.execute(f"ROLLBACK TO {savepoint}")
        ledger.connection.execute(f"RELEASE {savepoint}")
        raise
    ledger.connection.execute(f"ROLLBACK TO {savepoint}")
    ledger.connection.execute(f"RELEASE {savepoint}")


def _installed_store_authorizer(ledger: RAG5Ledger) -> Any:
    """Reject caller-authored callbacks; require the exact GovernanceStore gate."""
    from ....runtime.store import GovernanceStore

    authorizer = ledger.live_batch_authorizer
    owner = getattr(authorizer, "__self__", None)
    function = getattr(authorizer, "__func__", None)
    if (owner is None or not isinstance(owner, GovernanceStore)
            or owner.connection is not ledger.connection
            or function is not GovernanceStore._authorize_rag5_batch):
        raise PermissionError("live environment binding requires the installed GovernanceStore RAG5 authorizer")
    return authorizer


def _bind_live_rag5_environment_arms(
    *,
    ledger: RAG5Ledger,
    arm_specifications: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Bind probe arms to current train batches and an exact live RAG5 recheck.

    Each specification names one persisted RAG5 plan/batch and a content-free
    list of record IDs and content digests. RAG5
    validates the plan and dependencies; the installed GovernanceStore
    authorizer freshly checks that exact batch immediately before compilation.
    The resulting `pass` is only a planning observation: assignment, source read,
    and optimizer commit must still pass their own RAG5 fences.
    """
    if not isinstance(ledger, RAG5Ledger):
        raise TypeError("a live RAG5Ledger instance is required")
    authorizer = _installed_store_authorizer(ledger)
    if (not isinstance(arm_specifications, Sequence)
            or isinstance(arm_specifications, (str, bytes))
            or not 2 <= len(arm_specifications) <= 8):
        raise ValueError("two to eight RAG5 environment arms are required")
    table = ledger.connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='records'",
    ).fetchone()
    if table is None:
        raise PermissionError("synthetic or isolated receipt-only ledgers cannot establish live source eligibility")

    arms = []
    authorization_bindings = []
    seen_arm_ids: set[str] = set()
    for raw_spec in arm_specifications:
        if not isinstance(raw_spec, Mapping) or set(raw_spec) != _SPEC_FIELDS:
            raise ValueError("RAG5 arm specification fields do not match the frozen contract")
        spec = dict(raw_spec)
        arm_id = spec["arm_id"]
        if not isinstance(arm_id, str) or not arm_id.strip() or arm_id in seen_arm_ids:
            raise ValueError("RAG5 arm IDs must be unique nonempty strings")
        seen_arm_ids.add(arm_id)
        if any(not isinstance(spec[field], str) or not spec[field].strip() for field in (
            "plan_id", "batch_id", "governance_snapshot_id", "pool_id",
        )):
            raise ValueError("RAG5 plan, batch, snapshot, and pool identities are required")
        if not _valid_sha(spec["initial_state_sha256"]):
            raise ValueError("RAG5 arm requires the common frozen initial-state digest")
        protected_lcb_hint = spec["protected_lcb"]
        gpu_cost = spec["gpu_seconds_per_unit"]
        if (isinstance(protected_lcb_hint, bool)
                or not isinstance(protected_lcb_hint, (int, float))
                or not math.isfinite(float(protected_lcb_hint))
                or not 0 <= protected_lcb_hint <= 1
                or isinstance(gpu_cost, bool) or not isinstance(gpu_cost, (int, float))
                or not math.isfinite(float(gpu_cost)) or gpu_cost <= 0):
            raise ValueError("untrusted protected-LCB hint or GPU cost is malformed")

        plan, bundle = _load_current_plan_without_persisting_staleness(ledger, spec["plan_id"])
        if (plan.get("plan_id") != spec["plan_id"]
                or plan.get("snapshot_id") != spec["governance_snapshot_id"]
                or bundle.get("split") != "train"
                or bundle.get("observed_store_generation") != ledger._generation()):
            raise PermissionError("RAG5 plan is not current, train-only, or bound to the requested snapshot")
        batch = next((row for row in plan.get("batches", [])
                      if row.get("batch_id") == spec["batch_id"]), None)
        if batch is None:
            raise PermissionError("requested probe arm is not a persisted RAG5 batch")
        if ledger.last_receipt(plan["plan_id"], spec["batch_id"]) is not None:
            raise PermissionError("RAG5 batch already has lifecycle receipts and cannot be replayed")

        raw_records = spec["candidate_record_bindings"]
        if (not isinstance(raw_records, Sequence) or isinstance(raw_records, (str, bytes))
                or not raw_records):
            raise ValueError("RAG5 source pool must contain content-free record bindings")
        records = []
        record_ids = []
        for item in raw_records:
            if not isinstance(item, Mapping) or set(item) != {"record_id", "content_sha256"}:
                raise ValueError("RAG5 record binding must contain only identity and content digest")
            record_id = item["record_id"]
            content_hash = item["content_sha256"]
            if (not isinstance(record_id, str) or not record_id or record_id in record_ids
                    or not _valid_sha(content_hash)):
                raise ValueError("RAG5 record identity or content digest is invalid")
            record_ids.append(record_id)
            records.append({"record_id": record_id, "content_sha256": content_hash})
        if sorted(record_ids) != sorted(batch.get("record_ids", [])):
            raise PermissionError("probe source pool does not equal the exact registered RAG5 batch")

        required_dependencies = {
            dependency
            for record_id in record_ids
            for dependency in (
                f"record_content:{record_id}",
                f"record_use:{plan['route']}:{record_id}",
                f"record_quality:{record_id}",
            )
        }
        if not required_dependencies <= plan["dependencies"].keys():
            raise PermissionError("RAG5 plan lacks source content/use/quality dependency bindings")
        current_revisions = ledger._source_revision_bindings(record_ids)
        revision_by_id = {row["record_id"]: row for row in current_revisions or []}
        if set(revision_by_id) != set(record_ids):
            raise PermissionError("RAG5 plan cannot resolve every record to a current source revision")
        for record in records:
            source = revision_by_id[record["record_id"]]
            if (source["split"] != "train" or source["content_sha256"] != record["content_sha256"]):
                raise PermissionError("RAG5 source revision differs from the proposed train batch binding")

        pool_hash = eligible_record_set_sha256(records)
        request = {
            "arm_id": arm_id,
            "plan_id": plan["plan_id"],
            "plan_sha256": _digest(plan),
            "batch_id": spec["batch_id"],
            "route": plan["route"],
            "purpose": bundle["purpose"],
            "split": bundle["split"],
            "governance_snapshot_id": spec["governance_snapshot_id"],
            "store_generation": ledger._generation(),
            "pool_id": spec["pool_id"],
            "eligible_record_set_sha256": pool_hash,
            "initial_state_sha256": spec["initial_state_sha256"],
            "candidate_record_bindings": records,
        }
        _run_live_authorizer_without_persisting(ledger, authorizer, plan, bundle, record_ids)
        checked_at = datetime.now(UTC).isoformat(timespec="microseconds")
        binding_hash = _digest({
            "schema_version": "newera-rag7-live-rag5-authorization-observation-v1",
            "request": request,
            "authorizer": (
                "newera.nlp_flow.components.research.training.data.governance.runtime.store."
                "GovernanceStore._authorize_rag5_batch"
            ),
            "checked_at_utc": checked_at,
        })
        checked_at_value = datetime.fromisoformat(checked_at)
        now = datetime.now(UTC)
        if (checked_at_value.tzinfo is None
                or checked_at_value.astimezone(UTC) < now - timedelta(seconds=60)
                or checked_at_value.astimezone(UTC) > now + timedelta(seconds=5)
                or ledger._generation() != bundle.get("observed_store_generation")
                or not _valid_sha(binding_hash)):
            raise PermissionError("live RAG5 authorization observation is stale or not bound to this generation")
        arms.append({
            "arm_id": arm_id,
            "authorization_status": "pass",
            "split": "train",
            "record_pool_sha256": pool_hash,
            "snapshot_id": spec["governance_snapshot_id"],
            "store_generation": ledger._generation(),
            # A caller-supplied token count is not an authoritative tokenization receipt.
            # Charge the full frozen RAG5 batch cap until a governed loader supplies exact counts.
            "token_cost": plan["max_tokens"],
            "gpu_seconds_per_unit": float(gpu_cost),
            # No live confidence-bound evidence is wired into this adapter yet.
            # Zero forces every positive safety floor to abstain.
            "protected_lcb": 0.0,
        })
        authorization_bindings.append({
            "arm_id": arm_id,
            "plan_id": plan["plan_id"],
            "plan_sha256": request["plan_sha256"],
            "batch_id": spec["batch_id"],
            "pool_id": spec["pool_id"],
            "eligible_record_set_sha256": pool_hash,
            "governance_snapshot_id": spec["governance_snapshot_id"],
            "store_generation": ledger._generation(),
            "token_cost_upper_bound": plan["max_tokens"],
            "authorization_binding_sha256": binding_hash,
            "checked_at_utc": checked_at,
            "initial_state_sha256": spec["initial_state_sha256"],
            "source_revision_bindings": [revision_by_id[key] for key in sorted(revision_by_id)],
            "source_payload_read_by_authorizer_for_integrity": True,
            "source_payload_exposed_to_probe": False,
        })

    arms.sort(key=lambda item: item["arm_id"])
    authorization_bindings.sort(key=lambda item: item["arm_id"])
    manifest = {
        "schema_version": "newera-rag7-live-rag5-environment-arm-manifest-v1",
        "authorization_scope": "pre_assignment_pool_eligibility_only; RAG5 must recheck before read and optimizer commit",
        "source_payload_read_by_authorizer_for_integrity": True,
        "source_payload_exposed_to_probe": False,
        "protected_lcb_evidence": "unavailable; zero lower bound forces fail-closed design rejection",
        "authorization_bindings": authorization_bindings,
    }
    return {
        "arms": arms,
        "authorization_manifest": manifest,
        "authorization_manifest_sha256": _digest(manifest),
        "source_payload_read_by_authorizer_for_integrity": True,
        "source_payload_exposed_to_probe": False,
    }


def bind_live_rag5_environment_arms(
    *,
    ledger: RAG5Ledger,
    arm_specifications: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Bind arms in one SQLite read snapshot and commit no governance mutations."""
    if not isinstance(ledger, RAG5Ledger):
        raise TypeError("a live RAG5Ledger instance is required")
    if ledger.connection.in_transaction:
        raise RuntimeError("environment arm binding requires a top-level SQLite read snapshot")
    ledger.connection.execute("BEGIN")
    try:
        result = _bind_live_rag5_environment_arms(
            ledger=ledger,
            arm_specifications=arm_specifications,
        )
        ledger.connection.commit()
        return result
    except BaseException:
        ledger.connection.rollback()
        raise


def compile_live_environment_robust_probe(
    *,
    ledger: RAG5Ledger,
    arm_specifications: Sequence[Mapping[str, Any]],
    **probe_kwargs: Any,
) -> dict[str, Any]:
    """Join a fresh RAG5 arm manifest to the GPU-only environment probe proposal."""
    if "arms" in probe_kwargs:
        raise ValueError("probe arms must be derived from current RAG5 plans, never caller-authored")
    device = require_rocm_cuda0(torch, "cuda:0")
    protected_floor = probe_kwargs.get("protected_floor")
    protected_bounds = probe_kwargs.get("protected_lcb_by_environment")
    if (isinstance(protected_floor, bool) or not isinstance(protected_floor, (int, float))
            or not math.isfinite(float(protected_floor)) or protected_floor <= 0
            or not isinstance(protected_bounds, torch.Tensor)
            or protected_bounds.device != device
            or not protected_bounds.is_floating_point()
            or not bool(torch.isfinite(protected_bounds).all().item())
            or bool((protected_bounds != 0).any().item())):
        raise PermissionError(
            "live probe has no verified protected-outcome intervals; use zero bounds and a positive floor to abstain"
        )
    binding = bind_live_rag5_environment_arms(
        ledger=ledger,
        arm_specifications=arm_specifications,
    )
    result = compile_environment_robust_probe(arms=binding["arms"], **probe_kwargs)
    proposal_binding = {
        "probe_evidence_digest": result["evidence_digest"],
        "authorization_manifest_sha256": binding["authorization_manifest_sha256"],
    }
    return {
        "result": result,
        "authorization_manifest": binding["authorization_manifest"],
        "authorization_manifest_sha256": binding["authorization_manifest_sha256"],
        "proposal_binding_sha256": _digest(proposal_binding),
        "source_payload_read_by_authorizer_for_integrity": True,
        "source_payload_exposed_to_probe": False,
        "authorization_mutated": False,
        "assignment_performed": False,
        "training_started": False,
        "kgraph_written": False,
    }


__all__ = ["bind_live_rag5_environment_arms", "compile_live_environment_robust_probe"]
