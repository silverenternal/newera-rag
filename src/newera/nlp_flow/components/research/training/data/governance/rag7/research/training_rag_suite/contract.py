"""Fail-closed registration checks for the three-level training-RAG benchmark."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any


_MAX_BYTES = 256 * 1024
_REQUIRED_L0_FIXTURES = frozenset({
    "metric_direction_units_denominators_checkpoint_suite",
    "unicode_source_span_to_native_token_offsets",
    "causal_target_masks_and_window_identity",
    "failure_signature_query_variants_and_abstention",
    "typed_data_shape_filter_uses_explicit_source_metadata",
    "independent_task_support_recall_and_wrong_skill_denominators",
    "demand_synonym_cluster_and_budgeted_bundle",
    "authorization_freshness_separate_from_learner_rank_freshness",
    "exact_global_cosine_record_max_and_deterministic_tie_break",
})


@dataclass(frozen=True)
class TrainingRAGSuiteRegistration:
    """Hash-bound registration facts; this is not a benchmark result."""

    suite_id: str
    suite_sha256: str
    implementation_sha256: str
    l0_fixture_count: int
    l1_status: str
    l2_status: str
    claim_level: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "newera-training-rag-suite-registration-receipt-v1",
            "suite_id": self.suite_id,
            "suite_sha256": self.suite_sha256,
            "implementation_sha256": self.implementation_sha256,
            "l0_fixture_count": self.l0_fixture_count,
            "l1_status": self.l1_status,
            "l2_status": self.l2_status,
            "claim_level": self.claim_level,
            "benchmark_outcome_observed": False,
        }


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field in training-RAG suite: {key}")
        result[key] = value
    return result


def _positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"training-RAG suite {field} must be a positive integer")
    return value


def _implementation_digest() -> str:
    package_dir = Path(__file__).parent
    manifest = [
        {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in sorted(package_dir.glob("*.py"), key=lambda item: item.name)
    ]
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_training_rag_suite(path: Path) -> TrainingRAGSuiteRegistration:
    """Validate benchmark registration without reading any benchmark payload.

    The returned claim level reflects registration completeness only. It never
    promotes passing L0 contracts into L1 retrieval quality or L2 model utility.
    """
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("training-RAG suite must be a regular, non-symlink file")
    raw = path.read_bytes()
    if not raw or len(raw) > _MAX_BYTES:
        raise ValueError("training-RAG suite is empty or exceeds the registration size limit")
    suite = json.loads(raw, object_pairs_hook=_unique_object)
    if not isinstance(suite, dict) or suite.get("schema_version") != "newera-training-rag-capability-suite-v1":
        raise ValueError("unsupported training-RAG suite schema")
    suite_id = suite.get("suite_id")
    if not isinstance(suite_id, str) or not suite_id.strip():
        raise ValueError("training-RAG suite requires a stable suite_id")

    roles = suite.get("roles")
    required_roles = {"feedback_development", "policy_selection_development", "final_confirmation"}
    if not isinstance(roles, dict) or set(roles) != required_roles or any(
        not isinstance(description, str) or not description.strip() for description in roles.values()
    ):
        raise ValueError("suite must define distinct feedback, policy-selection, and final roles")
    if roles["final_confirmation"].lower().find("untouched") < 0:
        raise PermissionError("final-confirmation role must be explicitly untouched before all freezes")

    tiers = suite.get("tiers")
    if not isinstance(tiers, dict) or set(tiers) != {"L0_contracts", "L1_teaching_evidence", "L2_training_effect"}:
        raise ValueError("suite must register exactly L0 contracts, L1 teaching evidence, and L2 training effect")
    l0, l1, l2 = tiers["L0_contracts"], tiers["L1_teaching_evidence"], tiers["L2_training_effect"]
    if not all(isinstance(row, dict) for row in (l0, l1, l2)):
        raise ValueError("suite tier registrations must be JSON objects")
    fixtures = l0.get("fixtures")
    if (not isinstance(fixtures, list) or any(not isinstance(item, str) for item in fixtures)
            or len(fixtures) != len(set(fixtures)) or not _REQUIRED_L0_FIXTURES <= set(fixtures)):
        raise ValueError("L0 registration omits required causal, governance, or ranking contract fixtures")
    gpu = l0.get("gpu_fixtures")
    if not isinstance(gpu, dict):
        raise PermissionError("L0 GPU fixture must declare its device and resource limits")
    gpu_vectors = _positive_int(gpu.get("maximum_vectors"), "L0.maximum_vectors")
    gpu_dimensions = _positive_int(gpu.get("dimensions"), "L0.dimensions")
    gpu_bytes = _positive_int(gpu.get("maximum_allocated_bytes"), "L0.maximum_allocated_bytes")
    gpu_seconds = _positive_int(gpu.get("maximum_wall_seconds"), "L0.maximum_wall_seconds")
    if (gpu.get("device") != "ROCm cuda:0" or gpu.get("synthetic_only") is not True
            or gpu.get("dataset_or_catalog_access") is not False
            or gpu_vectors > 64 or gpu_dimensions > 384
            or gpu_bytes > 64 * 1024 * 1024 or gpu_seconds > 10):
        raise PermissionError("L0 GPU fixture exceeds the synthetic ROCm-only resource contract")

    for field in ("source_families_minimum", "case_families_minimum", "independent_cases_per_family_minimum"):
        _positive_int(l1.get(field), f"L1.{field}")
    if l1.get("split_role") != "policy_selection_development":
        raise PermissionError("L1 teaching-evidence cases must use policy-selection development only")
    if l2.get("model_id") != "HuggingFaceTB/SmolLM2-135M" or l2.get("model_variant") != "Base":
        raise ValueError("L2 must retain the preregistered SmolLM2 Base model")
    if l2.get("training_method") != "full-parameter continued pretraining":
        raise ValueError("L2 model-use contract differs from the preregistered full-parameter method")
    if l2.get("final_split_may_select_strategy") is not False:
        raise PermissionError("final split cannot select a strategy")
    limits = suite.get("selection_and_compute_limits")
    if not isinstance(limits, dict):
        raise PermissionError("training-RAG suite compute/device contract is missing")
    candidates = _positive_int(limits.get("new_scoring_candidates_per_development_round_max"), "candidate limit")
    development_hours = _positive_int(limits.get("development_intervention_gpu_hours_max"), "development GPU limit")
    campaign_hours = _positive_int(limits.get("full_campaign_gpu_hours_proposed_max"), "campaign GPU limit")
    if (limits.get("device") != "ROCm cuda:0" or limits.get("cpu_neural_fallback") is not False
            or candidates > 2 or development_hours > 2 or campaign_hours > 24):
        raise PermissionError("training-RAG suite compute/device contract is missing or exceeds its registered limits")
    if not isinstance(suite.get("ablations"), list) or not suite["ablations"]:
        raise ValueError("training-RAG suite must include registered capability ablations")

    l1_status, l2_status = l1.get("status"), l2.get("status")
    if not isinstance(l1_status, str) or not isinstance(l2_status, str):
        raise ValueError("training-RAG tier statuses must be explicit strings")
    l1_complete = l1_status in {"registered", "passed"} and isinstance(l1.get("source_panel_sha256"), str)
    l2_complete = l2_status == "passed" and isinstance(l2.get("campaign_receipt_sha256"), str)
    claim_level = "L2" if l1_complete and l2_complete else "L1_REGISTERED" if l1_complete else "L0_REGISTERED"
    return TrainingRAGSuiteRegistration(
        suite_id=suite_id,
        suite_sha256=hashlib.sha256(raw).hexdigest(),
        implementation_sha256=_implementation_digest(),
        l0_fixture_count=len(fixtures),
        l1_status=l1_status,
        l2_status=l2_status,
        claim_level=claim_level,
    )


def main(argv: list[str] | None = None) -> int:
    """Validate a registration and optionally publish an immutable receipt."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--receipt", type=Path,
                        help="write a new, no-overwrite registration receipt at this path")
    args = parser.parse_args(argv)
    receipt = validate_training_rag_suite(args.suite).as_dict()
    if args.receipt is None:
        print(json.dumps(receipt, sort_keys=True, indent=2))
        return 0
    target = args.receipt
    if target.parent.is_symlink() or not target.parent.is_dir() or target.exists() or target.is_symlink():
        raise FileExistsError("registration receipt parent must exist and target must not exist")
    encoded = (json.dumps(receipt, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    print(json.dumps(receipt, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
