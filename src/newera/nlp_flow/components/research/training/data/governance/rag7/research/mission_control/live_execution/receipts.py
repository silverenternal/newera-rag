"""Validate a persisted RAG5 GPU update receipt chain for a mission transition.

This contract verifies receipt identity and ordering only. A caller must separately
revalidate current authorization, the governed-loader result, checkpoint bytes, and
the live store snapshot before claiming an execution is independently verified.
"""
from __future__ import annotations

import re
from typing import Any

from .....rag5.contracts import sha256

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_RECEIPT_PREFIX = "urn:newera:rag5:receipt:"
_REQUIRED_STATES = (
    "reserved",
    "read",
    "update_started",
    "update_committed",
    "checkpoint_saved",
)


def validate_gpu_receipt_chain(
    receipts: list[dict[str, Any]],
    *,
    plan_id: str,
    batch_id: str,
    record_ids: list[str],
    checkpoint_sha256: str,
    step: int,
    payload_sha256s: list[str],
) -> dict[str, Any]:
    """Require one complete, ordered, content-addressed RAG5 GPU commit chain.

    ``receipts`` must be the exact payloads read from the authoritative RAG5 ledger,
    ordered by receipt sequence. This function deliberately does not establish that
    a plan is currently authorized or that its source belongs to the train split.
    """
    if not isinstance(receipts, list) or len(receipts) != len(_REQUIRED_STATES):
        raise ValueError("a committed GPU batch requires exactly five RAG5 receipts")
    if not isinstance(plan_id, str) or not plan_id or not isinstance(batch_id, str) or not batch_id:
        raise ValueError("plan and batch identities must be nonempty strings")
    if (not isinstance(record_ids, list) or not record_ids
            or any(not isinstance(item, str) or not item for item in record_ids)
            or len(record_ids) != len(set(record_ids))):
        raise ValueError("record_ids must be a nonempty unique list of strings")
    if record_ids != sorted(record_ids):
        raise ValueError("record_ids must use the canonical sorted order")
    if not isinstance(checkpoint_sha256, str) or _SHA256.fullmatch(checkpoint_sha256) is None:
        raise ValueError("checkpoint_sha256 must be a lowercase SHA-256 digest")
    if not isinstance(step, int) or isinstance(step, bool) or step < 1:
        raise ValueError("step must be a positive integer")

    if not isinstance(payload_sha256s, list) or len(payload_sha256s) != len(receipts):
        raise ValueError("persisted payload hashes must accompany every receipt")
    receipt_digests: list[str] = []
    for expected_sequence, (receipt, expected_state) in enumerate(
        zip(receipts, _REQUIRED_STATES, strict=True), start=1,
    ):
        if not isinstance(receipt, dict):
            raise ValueError("RAG5 receipt payload must be an object")
        identity = receipt.get("receipt_id")
        # RAG5's append path adds sequence and then re-addresses the receipt,
        # retaining the constructor's pre-sequence digest as an inner field.
        base_body = {key: value for key, value in receipt.items() if key not in {"receipt_id", "sequence"}}
        inner_identity = _RECEIPT_PREFIX + sha256(base_body)
        addressed_body = {**base_body, "sequence": receipt.get("sequence"), "receipt_id": inner_identity}
        expected_identity = _RECEIPT_PREFIX + sha256(addressed_body)
        if (receipt.get("schema_version") not in {
                "newera-rag5-update-receipt-v1", "newera-rag5-update-receipt-v2",
            }
                or identity != expected_identity
                or receipt.get("plan_id") != plan_id
                or receipt.get("batch_id") != batch_id
                or receipt.get("record_ids") != record_ids
                or receipt.get("sequence") != expected_sequence
                or receipt.get("state") != expected_state
                or not isinstance(payload_sha256s[expected_sequence - 1], str)
                or _SHA256.fullmatch(payload_sha256s[expected_sequence - 1]) is None
                or payload_sha256s[expected_sequence - 1] != sha256(receipt)):
            raise ValueError("RAG5 receipt identity, batch binding, or transition order is invalid")
        if expected_state in {"update_committed", "checkpoint_saved"}:
            for key in ("model_sha256", "optimizer_sha256", "rng_sha256", "checkpoint_sha256"):
                value = receipt.get(key)
                if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
                    raise ValueError(f"committed RAG5 receipt has invalid {key}")
            if receipt.get("actual_device") != "cuda:0" or receipt.get("step") != step:
                raise PermissionError("committed receipt is not bound to the requested ROCm GPU step")
            if receipt.get("checkpoint_sha256") != checkpoint_sha256:
                raise ValueError("committed receipt checkpoint differs from the mission transition")
            parent = receipt.get("parent_checkpoint_sha256")
            if step > 1 and (not isinstance(parent, str) or _SHA256.fullmatch(parent) is None):
                raise ValueError("multi-step committed receipt lacks a parent checkpoint digest")
            if step == 1 and parent is not None:
                raise ValueError("first-step committed receipt must not claim a parent checkpoint")
        receipt_digests.append(payload_sha256s[expected_sequence - 1])

    return {
        "schema_version": "newera-rag7-live-gpu-receipt-chain-v1",
        "plan_id": plan_id,
        "batch_id": batch_id,
        "record_ids": list(record_ids),
        "step": step,
        "device": "cuda:0",
        "checkpoint_sha256": checkpoint_sha256,
        "receipt_ids": [receipt["receipt_id"] for receipt in receipts],
        "receipt_payload_sha256": receipt_digests,
        "receipt_chain_sha256": sha256(receipt_digests),
        "validation_scope": "receipt_identity_order_and_gpu_commit_binding_only",
        "authorization_revalidated": False,
        "loader_revalidated": False,
        "checkpoint_bytes_revalidated": False,
    }
