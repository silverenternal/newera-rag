"""Require registered randomization and familywise evidence for isolated skill edges."""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any

from .edge_evidence import compile_edge_proposal


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def compile_edge_proposal_v2(
    candidate_edge: Mapping[str, Any],
    evidence: Mapping[str, Any],
    inference_audit: Mapping[str, Any],
) -> dict[str, Any]:
    """Compile an isolated intervention proposal with strict inference provenance.

    This layer only accepts pre-registered paired randomization outputs and
    simultaneous per-source intervals. The underlying v1 compiler still owns
    the typed effect-direction and protected-capability rules.
    """
    required = {
        "method", "device", "replicates_per_family", "seed", "familywise_alpha",
        "primary_edge_count", "source_family_count", "familywise_adjustment",
        "interval_method", "per_stratum_confidence_level", "interval_provenance", "family_p_values",
    }
    if not isinstance(inference_audit, Mapping) or set(inference_audit) != required:
        raise ValueError("inference audit does not match the fixed v2 schema")
    if (inference_audit["method"] != "paired_sign_flip_monte_carlo_test_of_sharp_zero_effect"
            or inference_audit["device"] != "cuda:0"
            or isinstance(inference_audit["replicates_per_family"], bool)
            or not isinstance(inference_audit["replicates_per_family"], int)
            or inference_audit["replicates_per_family"] < 20_000
            or isinstance(inference_audit["seed"], bool)
            or not isinstance(inference_audit["seed"], int)
            or not math.isclose(float(inference_audit["familywise_alpha"]), 0.05)
            or inference_audit["primary_edge_count"] != 1
            or inference_audit["familywise_adjustment"] != "bonferroni_over_preregistered_source_families"
            or inference_audit["interval_method"] != "bonferroni_adjusted_paired_percentile_bootstrap"):
        raise PermissionError("isolated edge inference does not meet its preregistered GPU/multiplicity contract")
    strata = evidence.get("strata") if isinstance(evidence, Mapping) else None
    if (not isinstance(strata, list) or len(strata) != inference_audit["source_family_count"]
            or len(strata) < 2
            or not math.isclose(float(inference_audit["per_stratum_confidence_level"]),
                                1 - 0.05 / len(strata))):
        raise PermissionError("edge intervals are not simultaneous over every preregistered source family")
    family_p_values = inference_audit["family_p_values"]
    interval_provenance = inference_audit["interval_provenance"]
    family_ids = {row.get("source_family") for row in strata if isinstance(row, dict)}
    if (not isinstance(family_p_values, Mapping) or set(family_p_values) != family_ids
            or not isinstance(interval_provenance, Mapping) or set(interval_provenance) != family_ids):
        raise PermissionError("randomization p-values do not cover the exact source-family strata")
    normalized_p: dict[str, dict[str, float]] = {}
    for family in sorted(family_ids):
        p_row = family_p_values[family]
        if (not isinstance(p_row, Mapping)
                or set(p_row) != {"raw_two_sided_p_value", "bonferroni_adjusted_p_value"}):
            raise ValueError("source-family randomization p-value row is malformed")
        raw = p_row["raw_two_sided_p_value"]
        adjusted = p_row["bonferroni_adjusted_p_value"]
        if (isinstance(raw, bool) or not isinstance(raw, (int, float)) or not 0 <= raw <= 1
                or isinstance(adjusted, bool) or not isinstance(adjusted, (int, float)) or not 0 <= adjusted <= 1
                or not math.isclose(float(adjusted), min(1.0, float(raw) * len(family_ids)), abs_tol=1e-12)):
            raise ValueError("source-family randomization p-value adjustment is invalid")
        normalized_p[family] = {"raw_two_sided_p_value": float(raw),
                                "bonferroni_adjusted_p_value": float(adjusted)}
    for row in strata:
        provenance = interval_provenance[row["source_family"]]
        if (row.get("effect_interval") is None
                or provenance.get("interval_method") != "within_source_family_paired_percentile_bootstrap"
                or provenance.get("confidence_level") != inference_audit["per_stratum_confidence_level"]
                or provenance.get("familywise_adjustment") != "bonferroni_over_preregistered_source_families"):
            raise PermissionError("source-family edge interval lacks its frozen simultaneous-coverage contract")

    proposal = compile_edge_proposal(candidate_edge, evidence)
    body = {key: value for key, value in proposal.items() if key != "proposal_sha256"}
    body["inference_audit"] = {
        **{key: inference_audit[key] for key in required - {"family_p_values"}},
        "family_p_values": normalized_p,
        "randomization_significance_all_strata": all(
            row["bonferroni_adjusted_p_value"] <= float(inference_audit["familywise_alpha"])
            for row in normalized_p.values()
        ),
    }
    if (body["evidence_state"] == "supported_within_registered_strata"
            and not body["inference_audit"]["randomization_significance_all_strata"]):
        body["evidence_state"] = "inconclusive"
        body["upgrade_blockers"] = ["familywise_randomization_test_not_significant_in_every_source_stratum"]
    return {**body, "proposal_sha256": _digest(body)}
