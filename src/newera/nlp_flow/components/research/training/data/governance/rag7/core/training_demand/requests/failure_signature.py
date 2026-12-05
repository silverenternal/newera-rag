"""Deterministic compiler from typed learner failures to bounded retrieval requests."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from ..compiler import verify_training_need_plan
from .....provenance.records import TRAINING_DATA_SHAPES


_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/+-]{0,127}\Z")
_FAILURE_TEMPLATES = {
    "api_fact": (
        "{scope} official API definition and version-specific contract",
        "{scope} API usage examples and documented edge cases",
        "{scope} API migration notes and compatibility constraints",
    ),
    "cross_file_localization": (
        "{scope} cross-file symbol definition import and caller references",
        "{scope} repository module dependency and call-site examples",
        "{scope} source file ownership and API implementation relationship",
    ),
    "syntax": (
        "{scope} valid syntax and parser accepted minimal examples",
        "{scope} syntax errors and corrected source examples",
        "{scope} grammar construct with surrounding context",
    ),
    "execution_state": (
        "{scope} state transition behavior with tests and expected outputs",
        "{scope} control flow error handling and recovery examples",
        "{scope} executable examples covering boundary and failure cases",
    ),
    "version_conflict": (
        "{scope} version-specific API behavior migration and deprecation evidence",
        "{scope} compatibility matrix for requested version",
        "{scope} release changelog and versioned usage example",
    ),
    "token_prediction_difficulty": (
        "{scope} clean representative source with explanation and local context",
        "{scope} deduplicated high-quality examples at the requested difficulty",
        "{scope} prerequisite definitions followed by complete usage examples",
    ),
}


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _text(value: Any, field: str, *, optional: bool = False) -> str | None:
    if optional and value is None:
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > 128:
        raise ValueError(f"{field} must be a bounded nonempty string")
    return value.strip()


def _string_list(value: Any, field: str, *, maximum: int = 16) -> list[str]:
    if not isinstance(value, list) or len(value) > maximum:
        raise ValueError(f"{field} must be a list of at most {maximum} strings")
    rows = [_text(item, field) for item in value]
    if len(rows) != len(set(rows)):
        raise ValueError(f"{field} entries must be unique")
    return rows


def _compile_one(value: Mapping[str, Any]) -> dict[str, Any]:
    fields = {
        "capability_id", "metric_id", "failure_type", "language", "api", "version",
        "prerequisites", "protected_capabilities", "allowed_data_shapes",
    }
    if set(value) != fields:
        raise ValueError("failure signature must use the complete typed request contract")
    for field in ("capability_id", "metric_id"):
        if not isinstance(value[field], str) or _ID.fullmatch(value[field]) is None:
            raise ValueError(f"{field} must be a stable identifier")
    failure_type = _text(value["failure_type"], "failure_type")
    if failure_type not in _FAILURE_TEMPLATES:
        raise ValueError("failure_type is not in the versioned deterministic taxonomy")
    language = _text(value["language"], "language", optional=True)
    api = _text(value["api"], "api", optional=True)
    version = _text(value["version"], "version", optional=True)
    prerequisites = _string_list(value["prerequisites"], "prerequisites")
    protected = _string_list(value["protected_capabilities"], "protected_capabilities")
    shapes = _string_list(value["allowed_data_shapes"], "allowed_data_shapes")
    if not shapes:
        raise ValueError("at least one allowed data shape is required")
    unsupported_shapes = sorted(set(shapes) - TRAINING_DATA_SHAPES - {"source_window"})
    if unsupported_shapes:
        raise ValueError(f"allowed_data_shapes contains unregistered values: {unsupported_shapes}")
    scope_parts = [part for part in (language, api, version) if part]
    if prerequisites:
        scope_parts.append("prerequisites " + ", ".join(prerequisites))
    scope = " ".join(scope_parts) or "registered capability"
    queries = [template.format(scope=scope) for template in _FAILURE_TEMPLATES[failure_type]]
    if any(len(query) > 512 for query in queries):
        raise ValueError("compiled query variant exceeds the retrieval query length bound")
    return {
        "capability_id": value["capability_id"],
        "metric_id": value["metric_id"],
        "failure_type": failure_type,
        "language": language,
        "api": api,
        "version": version,
        "prerequisites": prerequisites,
        "protected_capabilities": protected,
        "allowed_data_shapes": shapes,
        "query_variants": queries,
        "support_levels": {
            "retrieval_association": "unverified_until_candidate_hit",
            "task_support": "unverified_until_independent_oracle",
            "observed_training_effect": "unverified_until_registered_intervention",
        },
        "answer_text_added_to_request": False,
    }


def compile_failure_signatures(
    training_need_plan: dict[str, Any],
    signatures: Sequence[Mapping[str, Any]],
    *,
    request_id: str,
) -> dict[str, Any]:
    """Attach deterministic failure-specific query variants without changing authority."""
    if not verify_training_need_plan(training_need_plan):
        raise PermissionError("training-need plan integrity check failed")
    if not isinstance(request_id, str) or _ID.fullmatch(request_id) is None:
        raise ValueError("request_id must be a stable identifier")
    if not isinstance(signatures, Sequence) or isinstance(signatures, (str, bytes)) or not signatures:
        raise ValueError("at least one failure signature is required")
    if len(signatures) > 64:
        raise ValueError("failure signature count exceeds the bounded request size")
    compiled = [_compile_one(row) for row in signatures]
    keys = [(row["capability_id"], row["metric_id"]) for row in compiled]
    if len(keys) != len(set(keys)):
        raise ValueError("failure signatures must have unique capability/metric identities")
    plan = deepcopy(training_need_plan)
    demands = {
        (row["capability_id"], row["metric_id"]): row
        for row in plan.get("demands", []) if isinstance(row, dict)
    }
    if any(key not in demands for key in keys):
        raise PermissionError("failure signature must match a shortfall in the registered evaluation")
    for signature in compiled:
        key = (signature["capability_id"], signature["metric_id"])
        demand = demands[key]
        demand["query_variants"] = signature["query_variants"]
        demand["failure_signature"] = {
            field: signature[field] for field in (
                "failure_type", "language", "api", "version", "prerequisites",
                "protected_capabilities", "allowed_data_shapes",
            )
        }
        demand["support_levels"] = signature["support_levels"]
    plan.pop("plan_sha256", None)
    plan["failure_request_id"] = request_id
    plan["plan_sha256"] = hashlib.sha256(_canonical(plan)).hexdigest()
    if not verify_training_need_plan(plan):
        raise RuntimeError("failure-specific plan failed its integrity check")
    body = {
        "schema_version": 1,
        "request_type": "typed_failure_to_governed_training_data",
        "request_id": request_id,
        "source_training_need_plan_sha256": training_need_plan["plan_sha256"],
        "compiled_training_need_plan_sha256": plan["plan_sha256"],
        "signatures": compiled,
        "training_candidate_text_attached": False,
        "authorization_override": False,
        "semantic_support_claimed": False,
    }
    result = {**body, "request_sha256": hashlib.sha256(_canonical(body)).hexdigest(),
              "training_need_plan": plan}
    return result


def verify_training_data_request(request: dict[str, Any]) -> bool:
    if not isinstance(request, dict):
        return False
    claimed = request.get("request_sha256")
    plan = request.get("training_need_plan")
    if not isinstance(claimed, str) or not re.fullmatch(r"[0-9a-f]{64}", claimed):
        return False
    if not isinstance(plan, dict) or not verify_training_need_plan(plan):
        return False
    body = {key: value for key, value in request.items() if key not in {"request_sha256", "training_need_plan"}}
    try:
        return (hashlib.sha256(_canonical(body)).hexdigest() == claimed
                and plan.get("plan_sha256") == request.get("compiled_training_need_plan_sha256"))
    except (TypeError, ValueError):
        return False
