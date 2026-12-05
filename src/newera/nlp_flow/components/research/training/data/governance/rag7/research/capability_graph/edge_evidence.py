"""Compile receipt-bound intervention evidence into a non-mutating graph proposal."""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Mapping

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_RECEIPT_STATES = ["reserved", "read", "update_started", "update_committed", "checkpoint_saved"]


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _valid_sha(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _finite_interval(value: Any, *, lower: float, upper: float, name: str) -> tuple[float, float]:
    if (not isinstance(value, list) or len(value) != 2
            or any(isinstance(item, bool) or not isinstance(item, (int, float))
                   or not math.isfinite(float(item)) for item in value)):
        raise ValueError(f"{name} must be a two-value finite interval")
    low, high = float(value[0]), float(value[1])
    if low > high or low < lower or high > upper:
        raise ValueError(f"{name} is not an ordered interval in [{lower}, {upper}]")
    return low, high


def compile_edge_proposal(candidate_edge: Mapping[str, Any], evidence: Mapping[str, Any]) -> dict[str, Any]:
    """Return a typed graph proposal; never writes KGraph or training authorization.

    The evidence gate deliberately distinguishes a randomized curriculum-policy
    comparison from a single-skill intervention. The former can estimate a
    policy contrast but cannot identify any one skill-dependency edge.
    """
    if (not isinstance(candidate_edge, Mapping)
            or set(candidate_edge) != {"source_skill_id", "target_capability_id", "relation_type"}
            or any(not isinstance(candidate_edge.get(key), str) or not candidate_edge[key].strip()
                   for key in candidate_edge)):
        raise ValueError("candidate edge has an unsupported schema")
    if candidate_edge["source_skill_id"] == candidate_edge["target_capability_id"]:
        raise ValueError("capability graph self-edges are not allowed")
    if candidate_edge["relation_type"] not in {"transfer_positive", "interference_negative"}:
        raise ValueError("v1 evidence compiler accepts only signed transfer relations")

    required = {
        "schema_version", "artifact_verification_status", "report_sha256", "verification_sha256",
        "protocol_sha256", "contrast_scope", "randomized", "complete_matched_pairs",
        "assignment_probabilities", "receipt_states_per_update", "rag5_receipt_count",
        "optimizer_update_count", "device", "evaluation_split", "final_or_test_accessed",
        "source_skill_ids", "effect_interval", "protected_floor_pass", "minimum_effect",
        "minimum_pairs_per_stratum", "strata", "multiplicity_control",
    }
    if not isinstance(evidence, Mapping) or set(evidence) != required:
        raise ValueError("edge evidence does not match the fixed v1 schema")
    for key in ("report_sha256", "verification_sha256", "protocol_sha256"):
        if not _valid_sha(evidence[key]):
            raise ValueError(f"edge evidence has invalid hash binding: {key}")
    if evidence["artifact_verification_status"] != "pass":
        raise PermissionError("only independently verified experiment artifacts can support graph proposals")
    if evidence["final_or_test_accessed"] is not False or evidence["evaluation_split"] not in {
        "development", "validation",
    }:
        raise PermissionError("capability graph evidence cannot use final/test outcomes")
    if (evidence["randomized"] is not True or evidence["complete_matched_pairs"] <= 0
            or evidence["assignment_probabilities"] != [0.5, 0.5]
            or evidence["device"] != "cuda:0"):
        raise PermissionError("edge evidence lacks a valid paired GPU intervention design")
    if (evidence["receipt_states_per_update"] != _RECEIPT_STATES
            or evidence["rag5_receipt_count"] != evidence["optimizer_update_count"] * 5):
        raise PermissionError("edge evidence does not close over each five-state RAG5 update receipt")
    if (isinstance(evidence["minimum_effect"], bool)
            or not isinstance(evidence["minimum_effect"], (int, float))
            or not 0 < float(evidence["minimum_effect"]) <= 1
            or isinstance(evidence["minimum_pairs_per_stratum"], bool)
            or not isinstance(evidence["minimum_pairs_per_stratum"], int)
            or evidence["minimum_pairs_per_stratum"] <= 0):
        raise ValueError("edge promotion thresholds are invalid")
    interval = _finite_interval(evidence["effect_interval"], lower=-1.0, upper=1.0, name="effect interval")
    strata = evidence["strata"]
    if not isinstance(strata, list) or not strata:
        raise ValueError("edge evidence must carry at least one source/model stratum")
    for row in strata:
        if (not isinstance(row, dict)
                or set(row) != {"source_family", "model_family", "pair_count", "mean_difference", "effect_interval"}
                or not isinstance(row["source_family"], str) or not row["source_family"]
                or not isinstance(row["model_family"], str) or not row["model_family"]
                or isinstance(row["pair_count"], bool) or not isinstance(row["pair_count"], int)
                or row["pair_count"] <= 0
                or isinstance(row["mean_difference"], bool)
                or not isinstance(row["mean_difference"], (int, float))
                or not math.isfinite(float(row["mean_difference"]))
                or not -1 <= float(row["mean_difference"]) <= 1):
            raise ValueError("source/model effect stratum is malformed")
        if row["effect_interval"] is not None:
            _finite_interval(row["effect_interval"], lower=-1.0, upper=1.0, name="stratum effect interval")
    if any(row["pair_count"] < evidence["minimum_pairs_per_stratum"] for row in strata):
        raise PermissionError("edge evidence misses its preregistered sample-size gate")
    if (evidence["contrast_scope"] == "isolated_source_skill_intervention"
            and evidence["multiplicity_control"] != "preregistered_familywise_adjusted"):
        raise PermissionError("skill-edge promotion requires preregistered familywise multiplicity control")

    source_ids = evidence["source_skill_ids"]
    if not isinstance(source_ids, list) or any(not isinstance(item, str) or not item for item in source_ids):
        raise ValueError("source_skill_ids must be a list of registered skill IDs")
    if evidence["contrast_scope"] != "isolated_source_skill_intervention" or source_ids != [
        candidate_edge["source_skill_id"],
    ]:
        state = "policy_effect_only" if evidence["contrast_scope"] == "composite_curriculum_policy" else "inconclusive"
        blockers = ["contrast_does_not_isolate_candidate_source_skill"]
        if evidence["protected_floor_pass"] is not True:
            blockers.append("protected_capability_floor_not_met")
    elif evidence["protected_floor_pass"] is not True:
        state = "safety_hold"
        blockers = ["protected_capability_floor_not_met"]
    else:
        blockers = []
        margin = float(evidence["minimum_effect"])
        if any(row["effect_interval"] is None for row in strata):
            raise ValueError("isolated skill interventions require an interval for every registered stratum")
        stratum_intervals = [_finite_interval(row["effect_interval"], lower=-1.0, upper=1.0,
                                              name="stratum effect interval") for row in strata]
        if candidate_edge["relation_type"] == "transfer_positive":
            if all(low > margin for low, _high in stratum_intervals):
                state = "supported_within_registered_strata"
            elif all(high < -margin for _low, high in stratum_intervals):
                state = "refuted_positive_transfer"
            else:
                state = "inconclusive"
                blockers = ["effect_intervals_do_not_clear_practical_margin_in_every_stratum"]
        else:
            if all(high < -margin for _low, high in stratum_intervals):
                state = "supported_within_registered_strata"
            elif all(low > margin for low, _high in stratum_intervals):
                state = "refuted_negative_interference"
            else:
                state = "inconclusive"
                blockers = ["effect_intervals_do_not_clear_practical_margin_in_every_stratum"]

    proposal_body = {
        "schema_version": "newera-rag7-capability-edge-proposal-v1",
        "candidate_edge": dict(candidate_edge),
        "evidence_state": state,
        "estimand_scope": {
            "source_families": sorted({row["source_family"] for row in strata}),
            "model_families": sorted({row["model_family"] for row in strata}),
            "transport_unverified": True,
        },
        "observed_effect_interval": list(interval),
        "stratum_summary": [
            {"source_family": row["source_family"], "model_family": row["model_family"],
             "pair_count": row["pair_count"], "mean_difference": row["mean_difference"],
             "confidence_interval": row["effect_interval"]}
            for row in strata
        ],
        "protected_floor_pass": evidence["protected_floor_pass"],
        "evidence_bindings": {
            key: evidence[key] for key in ("report_sha256", "verification_sha256", "protocol_sha256")
        },
        "upgrade_blockers": blockers,
        "graph_write_authorized": False,
        "training_authorization_changed": False,
    }
    return {**proposal_body, "proposal_sha256": _digest(proposal_body)}
