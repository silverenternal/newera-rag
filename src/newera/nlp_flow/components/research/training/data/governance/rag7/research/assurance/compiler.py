"""Select minimal policy probes covering frozen typed-lifecycle transitions.

Transition mappings are explicit audit contracts. They are not inferred from a
model and do not claim to discover or fully represent the live KGraph schema.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Mapping


SCHEMA_VERSION = "newera-rag7-graph-directed-assurance-suite-v1"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_TRANSITION_FIELDS = {"transition_id", "edge", "weight", "contract_refs"}
_CASE_FIELDS = {"fault_type", "mutation", "denial_stage", "transition_ids"}


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _is_sha(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def compile_graph_directed_assurance_suite(
    *,
    protocol_sha256: str,
    fault_registry_sha256: str,
    contract_catalog_sha256: str,
    critical_transitions: list[Mapping[str, Any]],
    representative_faults: list[Mapping[str, Any]],
    test_budget: int,
) -> dict[str, Any]:
    """Compile a deterministic minimum suite over up to eighteen fault types."""
    if (not _is_sha(protocol_sha256) or not _is_sha(fault_registry_sha256)
            or not _is_sha(contract_catalog_sha256)):
        raise ValueError("assurance suite must bind its frozen protocol, fault registry, and contract catalog")
    if not isinstance(critical_transitions, list) or not critical_transitions or len(critical_transitions) > 64:
        raise ValueError("assurance suite requires 1..64 critical lifecycle transitions")
    transitions = []
    for transition in critical_transitions:
        if not isinstance(transition, Mapping) or set(transition) != _TRANSITION_FIELDS:
            raise ValueError("critical transition requires an ID, typed edge, and positive weight")
        row = dict(transition)
        if (not isinstance(row["transition_id"], str) or not row["transition_id"]
                or not isinstance(row["edge"], str) or not row["edge"]
                or isinstance(row["weight"], bool) or not isinstance(row["weight"], int)
                or row["weight"] < 1
                or not isinstance(row["contract_refs"], list) or not row["contract_refs"]
                or any(not isinstance(ref, str) or not ref for ref in row["contract_refs"])
                or row["contract_refs"] != sorted(set(row["contract_refs"]))):
            raise ValueError("critical transition identity/edge/weight/contract references are invalid")
        transitions.append(row)
    transition_ids = [row["transition_id"] for row in transitions]
    if len(transition_ids) != len(set(transition_ids)):
        raise ValueError("critical transition IDs must be unique")
    weights = {row["transition_id"]: row["weight"] for row in transitions}

    if not isinstance(representative_faults, list) or not representative_faults or len(representative_faults) > 18:
        raise ValueError("exact assurance-suite selection accepts 1..18 representative fault types")
    cases = []
    for fault in representative_faults:
        if not isinstance(fault, Mapping) or set(fault) != _CASE_FIELDS:
            raise ValueError("registered fault requires mutation, denial boundary, and transition coverage")
        row = dict(fault)
        if (any(not isinstance(row[key], str) or not row[key] for key in ("fault_type", "mutation", "denial_stage"))
                or not isinstance(row["transition_ids"], list) or not row["transition_ids"]
                or any(item not in weights for item in row["transition_ids"])
                or len(row["transition_ids"]) != len(set(row["transition_ids"]))):
            raise ValueError("registered fault metadata is invalid or names an unknown transition")
        row["transition_ids"] = sorted(row["transition_ids"])
        cases.append(row)
    fault_ids = [row["fault_type"] for row in cases]
    if len(fault_ids) != len(set(fault_ids)):
        raise ValueError("representative fault types must be unique")
    if not isinstance(test_budget, int) or isinstance(test_budget, bool) or test_budget < 1:
        raise ValueError("assurance test budget must be a positive integer")

    if len(cases) > 18:
        raise ValueError("exact assurance-suite oracle supports at most 18 fault types")
    size = 1 << len(cases)
    best_mask = 0
    best_coverage: set[str] = set()
    best_weight = 0
    best_faults: tuple[str, ...] = ()
    enumerated = 0
    coverage_masks = [set(row["transition_ids"]) for row in cases]
    for mask in range(size):
        enumerated += 1
        selected_indexes = [index for index in range(len(cases)) if mask & (1 << index)]
        if len(selected_indexes) > test_budget:
            continue
        covered = set().union(*(coverage_masks[index] for index in selected_indexes)) if selected_indexes else set()
        value = sum(weights[item] for item in covered)
        fault_types = tuple(sorted(cases[index]["fault_type"] for index in selected_indexes))
        if (value > best_weight
                or value == best_weight and (len(selected_indexes) < best_mask.bit_count()
                    or len(selected_indexes) == best_mask.bit_count() and fault_types < best_faults)):
            best_mask = mask
            best_coverage = covered
            best_weight = value
            best_faults = fault_types
    selected_faults = [cases[index] for index in range(len(cases)) if best_mask & (1 << index)]
    missing = sorted(set(transition_ids) - best_coverage)
    body = {
        "schema_version": SCHEMA_VERSION,
        "plan_type": "graph_directed_governance_assurance_suite",
        "status": "proposal_only",
        "protocol_sha256": protocol_sha256,
        "fault_registry_sha256": fault_registry_sha256,
        "contract_catalog_sha256": contract_catalog_sha256,
        "critical_transitions": transitions,
        "representative_faults": cases,
        "test_budget": test_budget,
        "selected_fault_types": sorted(row["fault_type"] for row in selected_faults),
        "selected_test_count": len(selected_faults),
        "selected_probes": selected_faults,
        "covered_transition_ids": sorted(best_coverage),
        "uncovered_transition_ids": missing,
        "covered_transition_weight": best_weight,
        "total_transition_weight": sum(weights.values()),
        "weighted_transition_coverage": best_weight / sum(weights.values()),
        "enumerated_fault_subsets": enumerated,
        "execution": "plan_only; runner must revalidate with registered local validators",
        "validator_execution_authorized": False,
        "source_payload_read": False,
        "model_mutation_allowed": False,
        "route_eligibility_changed": False,
    }
    return {**body, "plan_sha256": _digest(body)}


def verify_assurance_suite_plan(plan: Mapping[str, Any]) -> bool:
    """Check the plan digest and no-execution/no-state-change guarantees."""
    if not isinstance(plan, Mapping) or not _is_sha(plan.get("plan_sha256")):
        return False
    body = dict(plan)
    digest = body.pop("plan_sha256")
    if _digest(body) != digest:
        return False
    return (
        body.get("schema_version") == SCHEMA_VERSION
        and body.get("plan_type") == "graph_directed_governance_assurance_suite"
        and body.get("status") == "proposal_only"
        and body.get("execution") == "plan_only; runner must revalidate with registered local validators"
        and body.get("validator_execution_authorized") is False
        and body.get("source_payload_read") is False
        and body.get("model_mutation_allowed") is False
        and body.get("route_eligibility_changed") is False
    )


__all__ = ["compile_graph_directed_assurance_suite", "verify_assurance_suite_plan"]
