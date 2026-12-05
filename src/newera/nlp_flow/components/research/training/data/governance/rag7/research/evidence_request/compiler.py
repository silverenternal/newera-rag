"""Exact small-pool planning for minimum authoritative evidence requests.

The compiler selects which evidence packets would be valuable to request. It
does not send requests, infer an owner's answer, grant access, or change route
eligibility. Every proposed unlock remains contingent on receiving and
independently validating the authoritative evidence.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Mapping


SCHEMA_VERSION = "newera-rag7-minimal-evidence-request-plan-v1"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_BINDING_FIELDS = {
    "demand_plan_sha256", "evaluation_event_sha256", "capability_state_sha256",
    "governance_snapshot_id", "train_pool_sha256", "score_artifact_sha256",
    "split", "evaluation_split",
}
_OBLIGATION_FIELDS = {"obligation_id", "authority_id", "evidence_kind"}
_PACKET_FIELDS = {"packet_id", "authority_id", "obligation_ids", "effort_units"}
_OPPORTUNITY_FIELDS = {
    "record_id", "content_sha256", "source_family", "target_capability_ids",
    "required_obligation_ids", "opportunity_weight",
}


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _is_sha(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _normalize_inputs(
    *,
    request_binding: Mapping[str, Any],
    obligations: list[Mapping[str, Any]],
    request_packets: list[Mapping[str, Any]],
    candidate_opportunities: list[Mapping[str, Any]],
    effort_budget: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if not isinstance(request_binding, Mapping) or set(request_binding) != _BINDING_FIELDS:
        raise ValueError("evidence-request plan requires the frozen demand/evaluation/pool binding")
    binding = dict(request_binding)
    for field in (
        "demand_plan_sha256", "evaluation_event_sha256", "capability_state_sha256",
        "train_pool_sha256", "score_artifact_sha256",
    ):
        if not _is_sha(binding.get(field)):
            raise ValueError(f"evidence-request binding requires a SHA-256 {field}")
    if (not isinstance(binding["governance_snapshot_id"], str) or not binding["governance_snapshot_id"]
            or binding["split"] != "train"
            or binding["evaluation_split"] not in {"development", "validation"}):
        raise PermissionError("evidence-request planning is limited to a current train pool and open evaluation state")
    if not isinstance(effort_budget, int) or isinstance(effort_budget, bool) or effort_budget < 1:
        raise ValueError("human-request effort budget must be a positive integer")
    if not isinstance(obligations, list) or not obligations or len(obligations) > 128:
        raise ValueError("evidence-request planning requires 1..128 unresolved obligations")
    normalized_obligations = []
    for obligation in obligations:
        if not isinstance(obligation, Mapping) or set(obligation) != _OBLIGATION_FIELDS:
            raise ValueError("unresolved obligations must identify an authority and evidence kind")
        row = dict(obligation)
        if any(not isinstance(row[key], str) or not row[key] for key in _OBLIGATION_FIELDS):
            raise ValueError("obligation identity, authority, and evidence kind must be nonempty strings")
        normalized_obligations.append(row)
    obligation_ids = [row["obligation_id"] for row in normalized_obligations]
    if len(obligation_ids) != len(set(obligation_ids)):
        raise ValueError("evidence obligation IDs must be unique")
    obligation_by_id = {row["obligation_id"]: row for row in normalized_obligations}

    if not isinstance(request_packets, list) or not request_packets or len(request_packets) > 18:
        raise ValueError("exact request selection supports 1..18 content-free packets")
    normalized_packets = []
    for packet in request_packets:
        if not isinstance(packet, Mapping) or set(packet) != _PACKET_FIELDS:
            raise ValueError("request packets must identify authority, covered obligations, and effort cost")
        row = dict(packet)
        if (not isinstance(row["packet_id"], str) or not row["packet_id"]
                or not isinstance(row["authority_id"], str) or not row["authority_id"]
                or not isinstance(row["obligation_ids"], list) or not row["obligation_ids"]
                or any(not isinstance(item, str) or not item for item in row["obligation_ids"])
                or len(row["obligation_ids"]) != len(set(row["obligation_ids"]))
                or not isinstance(row["effort_units"], int) or isinstance(row["effort_units"], bool)
                or row["effort_units"] < 1):
            raise ValueError("request packet identity, scope, and effort cost are invalid")
        row["obligation_ids"] = sorted(row["obligation_ids"])
        for obligation_id in row["obligation_ids"]:
            obligation = obligation_by_id.get(obligation_id)
            if obligation is None or obligation["authority_id"] != row["authority_id"]:
                raise PermissionError("a request packet can only ask its named authority for its own evidence")
        normalized_packets.append(row)
    packet_ids = [row["packet_id"] for row in normalized_packets]
    if len(packet_ids) != len(set(packet_ids)):
        raise ValueError("request packet IDs must be unique")

    if not isinstance(candidate_opportunities, list) or not candidate_opportunities or len(candidate_opportunities) > 4096:
        raise ValueError("evidence-request planning requires 1..4096 content-free candidate opportunities")
    normalized_opportunities = []
    for opportunity in candidate_opportunities:
        if not isinstance(opportunity, Mapping) or set(opportunity) != _OPPORTUNITY_FIELDS:
            raise ValueError("candidate opportunities must be content-free and carry exact unresolved obligations")
        row = dict(opportunity)
        weight = row["opportunity_weight"]
        if (not isinstance(row["record_id"], str) or not row["record_id"]
                or not _is_sha(row["content_sha256"])
                or not isinstance(row["source_family"], str) or not row["source_family"]
                or not isinstance(row["target_capability_ids"], list) or not row["target_capability_ids"]
                or any(not isinstance(item, str) or not item for item in row["target_capability_ids"])
                or len(row["target_capability_ids"]) != len(set(row["target_capability_ids"]))
                or not isinstance(row["required_obligation_ids"], list) or not row["required_obligation_ids"]
                or any(item not in obligation_by_id for item in row["required_obligation_ids"])
                or len(row["required_obligation_ids"]) != len(set(row["required_obligation_ids"]))
                or isinstance(weight, bool) or not isinstance(weight, (int, float))
                or not math.isfinite(float(weight)) or weight < 0):
            raise ValueError("candidate opportunity identity, target, blockers, or weight are invalid")
        row["target_capability_ids"] = sorted(row["target_capability_ids"])
        row["required_obligation_ids"] = sorted(row["required_obligation_ids"])
        row["opportunity_weight"] = float(weight)
        normalized_opportunities.append(row)
    record_ids = [row["record_id"] for row in normalized_opportunities]
    if len(record_ids) != len(set(record_ids)):
        raise ValueError("candidate opportunity record IDs must be unique")
    packet_obligations = {item for row in normalized_packets for item in row["obligation_ids"]}
    if any(not set(row["required_obligation_ids"]) <= packet_obligations for row in normalized_opportunities):
        raise ValueError("every opportunity obligation must have at least one requestable evidence packet")
    return binding, normalized_obligations, normalized_packets, normalized_opportunities


def _exact_select(
    *, packets: list[dict[str, Any]], opportunities: list[dict[str, Any]], effort_budget: int,
) -> dict[str, Any]:
    obligation_bits = {
        obligation_id: 1 << index
        for index, obligation_id in enumerate(sorted({
            obligation_id for row in opportunities for obligation_id in row["required_obligation_ids"]
        }))
    }
    required_masks = [
        sum(obligation_bits[item] for item in row["required_obligation_ids"])
        for row in opportunities
    ]
    packet_masks = [
        sum(obligation_bits.get(item, 0) for item in row["obligation_ids"])
        for row in packets
    ]
    size = 1 << len(packets)
    effort = [0] * size
    covered = [0] * size
    best_value = -math.inf
    best_effort = 0
    best_ids: tuple[str, ...] | None = None
    best_candidates: list[str] = []
    enumerated = 0
    for mask in range(size):
        enumerated += 1
        if mask:
            bit = mask & -mask
            index = bit.bit_length() - 1
            previous = mask ^ bit
            effort[mask] = effort[previous] + packets[index]["effort_units"]
            covered[mask] = covered[previous] | packet_masks[index]
        if effort[mask] > effort_budget:
            continue
        selected_ids = tuple(sorted(
            packets[index]["packet_id"] for index in range(len(packets)) if mask & (1 << index)
        ))
        candidates = [
            row["record_id"] for row, required in zip(opportunities, required_masks, strict=True)
            if required & covered[mask] == required
        ]
        value = math.fsum(
            row["opportunity_weight"]
            for row, required in zip(opportunities, required_masks, strict=True)
            if required & covered[mask] == required
        )
        better = value > best_value and not math.isclose(value, best_value, rel_tol=1e-12, abs_tol=1e-12)
        tied = math.isclose(value, best_value, rel_tol=1e-12, abs_tol=1e-12)
        if (better or (tied and (best_ids is None or effort[mask] < best_effort
                                 or (effort[mask] == best_effort and selected_ids < best_ids)))):
            best_value = value
            best_effort = effort[mask]
            best_ids = selected_ids
            best_candidates = sorted(candidates)
    if best_ids is None:
        raise RuntimeError("empty request set must always be a feasible evidence-request plan")
    selected_packets = [row for row in packets if row["packet_id"] in set(best_ids)]
    resolved = sorted({item for row in selected_packets for item in row["obligation_ids"]})
    all_obligations = sorted({item for row in opportunities for item in row["required_obligation_ids"]})
    return {
        "selected_packet_ids": list(best_ids),
        "selected_effort_units": best_effort,
        "potentially_unblocked_record_ids": best_candidates,
        "potential_opportunity_weight": best_value,
        "obligations_in_selected_packets": resolved,
        "still_unrequested_obligation_ids": sorted(set(all_obligations) - set(resolved)),
        "enumerated_request_subsets": enumerated,
    }


def compile_minimal_evidence_request_plan(
    *,
    request_binding: Mapping[str, Any],
    obligations: list[Mapping[str, Any]],
    request_packets: list[Mapping[str, Any]],
    candidate_opportunities: list[Mapping[str, Any]],
    effort_budget: int,
) -> dict[str, Any]:
    """Select a high-value bounded set of authoritative evidence request packets."""
    binding, normalized_obligations, packets, opportunities = _normalize_inputs(
        request_binding=request_binding,
        obligations=obligations,
        request_packets=request_packets,
        candidate_opportunities=candidate_opportunities,
        effort_budget=effort_budget,
    )
    selection = _exact_select(packets=packets, opportunities=opportunities, effort_budget=effort_budget)
    body = {
        "schema_version": SCHEMA_VERSION,
        "plan_type": "minimum_authoritative_evidence_request_proposal",
        "status": "proposal_only",
        "request_binding": binding,
        "effort_budget_units": effort_budget,
        "obligations": normalized_obligations,
        "request_packets": packets,
        "candidate_opportunities": opportunities,
        **selection,
        "potential_route_status": "awaiting_evidence_receipt_and_full_route_revalidation",
        "requests_sent": False,
        "route_eligibility_changed": False,
        "authorization_granted": False,
        "source_payload_read": False,
        "training_plan_registered": False,
    }
    return {**body, "plan_sha256": _digest(body)}


def verify_evidence_request_plan(plan: Mapping[str, Any]) -> bool:
    """Check the content-free plan digest and proposal-only execution boundary."""
    if not isinstance(plan, Mapping):
        return False
    digest = plan.get("plan_sha256")
    if not _is_sha(digest):
        return False
    body = dict(plan)
    body.pop("plan_sha256")
    if _digest(body) != digest:
        return False
    return (
        body.get("schema_version") == SCHEMA_VERSION
        and body.get("plan_type") == "minimum_authoritative_evidence_request_proposal"
        and body.get("status") == "proposal_only"
        and body.get("potential_route_status") == "awaiting_evidence_receipt_and_full_route_revalidation"
        and body.get("requests_sent") is False
        and body.get("route_eligibility_changed") is False
        and body.get("authorization_granted") is False
        and body.get("source_payload_read") is False
        and body.get("training_plan_registered") is False
    )


__all__ = ["compile_minimal_evidence_request_plan", "verify_evidence_request_plan"]
