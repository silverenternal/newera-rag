#!/usr/bin/env python3
"""Record an expiring local-only research authorization from the current user session."""
from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from newera.nlp_flow.components.research.training.data.governance.policy.contract import (  # noqa: E402
    local_reviewer_id,
)
from newera.nlp_flow.components.research.training.data.governance.provenance.route_approval import (  # noqa: E402
    verify_local_research_profile,
)

PROFILE = ROOT / "project/configs/data/corpus/pilots/nlp_code_engineering_pilot_v5.json"
REVIEW = ROOT / ".data/training_data_catalog/reports/nlp_code_engineering_pilot_v5_route_review.json"
REGISTRY = ROOT / "project/configs/data/training_data_registry.json"
PREPROCESSING = ROOT / "project/configs/data/corpus/pilots/nlp_code_engineering_preprocessing_v1.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected a JSON object: {path}")
    return value


def relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prereg", type=Path, required=True)
    parser.add_argument("--authorization-statement", required=True,
                        help="Record the actual user-session authorization for this exact local scope.")
    parser.add_argument("--authorize-final-test", action="store_true",
                        help="Include the preregistered final scoring pass in this profile.")
    parser.add_argument("--validity-days", type=int, default=30)
    args = parser.parse_args()
    if not 1 <= args.validity_days <= 30:
        parser.error("validity-days must be in [1,30]")
    if not args.authorization_statement.strip():
        parser.error("authorization-statement must not be empty")
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output = output.resolve()
    output.relative_to(ROOT.resolve())
    if output.exists():
        raise FileExistsError(f"refusing to replace an existing authorization profile: {output}")

    profile_contract = read_json(PROFILE)
    review = read_json(REVIEW)
    prereg_path = (args.prereg if args.prereg.is_absolute() else ROOT / args.prereg).resolve()
    prereg_path.relative_to(ROOT.resolve())
    prereg = read_json(prereg_path)
    if (prereg.get("schema_version") == "newera-rag5-real-delivery-prereg-v1"
            and args.authorize_final_test):
        raise PermissionError("the real-delivery protocol does not permit final-test scoring")
    contract = prereg["fixed_training_contract"]
    spec_path = (ROOT / contract["model_spec"]).resolve()
    architecture_path = (ROOT / contract["architecture_contract"]).resolve()
    final_manifest = (ROOT / prereg["data_and_blinding"]["final_evaluation_manifest"]).resolve()
    for path in (spec_path, architecture_path, final_manifest):
        path.relative_to(ROOT.resolve())
    spec = read_json(spec_path)
    if spec["evaluation"]["benchmark_manifest"] != relative(final_manifest):
        raise PermissionError("model and preregistration final-evaluation manifests differ")
    tokenizer = (ROOT / profile_contract["tokenizer"]["candidate_root"] / "tokenizer.json").resolve()
    tokenizer_report = (ROOT / profile_contract["tokenizer"]["candidate_root"] / "report.json").resolve()
    pilot_manifest = (ROOT / profile_contract["pilot"]["candidate_root"] / "manifest.json").resolve()
    bindings = {
        "registry": REGISTRY,
        "pilot_manifest": pilot_manifest,
        "source_contract": PROFILE,
        "review_package": REVIEW,
        "tokenizer": tokenizer,
        "tokenizer_report": tokenizer_report,
        "model_spec": spec_path,
        "architecture_contract": architecture_path,
        "preregistration": prereg_path,
        "final_evaluation_manifest": final_manifest,
        "preprocessing_contract": PREPROCESSING,
    }
    for label, path in bindings.items():
        if not path.is_file():
            raise FileNotFoundError(f"authorization binding is missing: {label}: {path}")
    if sha256_file(spec_path) != contract["model_spec_sha256"]:
        raise PermissionError("frozen training spec hash differs from the preregistration")
    if sha256_file(architecture_path) != contract["architecture_contract_sha256"]:
        raise PermissionError("architecture contract hash differs from the preregistration")
    if sha256_file(tokenizer) != contract["tokenizer_sha256"]:
        raise PermissionError("tokenizer hash differs from the preregistration")
    if sha256_file(final_manifest) != prereg["data_and_blinding"]["final_evaluation_manifest_sha256"]:
        raise PermissionError("final evaluation manifest hash differs from the preregistration")
    if (review.get("status") != "evidence_complete_pending_owner_signoff"
            or not isinstance(review.get("checks"), dict)
            or not review["checks"]
            or not all(value is True for value in review["checks"].values())
            or review.get("authorization_boundary", {}).get("model_release_authorized") is not False
            or review.get("authorization_boundary", {}).get("route_admission_granted") is not False):
        raise PermissionError("route review package is not a complete, unpublished owner-signoff package")
    if profile_contract.get("evidence_policy", {}).get("external_model_release_authorized") is not False:
        raise PermissionError("source contract must keep external model release disabled")
    if profile_contract.get("source_policy", {}).get("external_source_payload_redistribution") is not False:
        raise PermissionError("source contract must keep source payload redistribution disabled")
    if prereg["execution_authorization"].get("final_test_scoring_authorized") is not False:
        raise PermissionError("frozen preregistration changed unexpectedly; do not rewrite it")

    try:
        import torch

        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("the authorized workstation ROCm GPU is not available")
        device = torch.device("cuda:0")
        properties = torch.cuda.get_device_properties(device)
        if properties.total_memory < 15 * (1024 ** 3):
            raise RuntimeError("the local GPU has less than 15 GiB of VRAM")
        hardware = {
            "device": str(device), "device_name": properties.name,
            "total_memory_bytes": int(properties.total_memory),
            "rocm_version": str(torch.version.hip),
            "torch_version": str(torch.__version__),
        }
    except (ImportError, RuntimeError, ValueError, AttributeError) as error:
        raise RuntimeError(f"cannot bind authorization to the local ROCm device: {error}") from error

    authorized = datetime.now(UTC).replace(microsecond=0)
    profile = {
        "schema_version": "newera-local-research-authorization-v1",
        "status": "active_local_only",
        "authorization_kind": "user_session_instruction",
        "authorization_statement": args.authorization_statement.strip(),
        "authorization_source": "current project-owner conversation; no external signature is asserted",
        "operator_id": local_reviewer_id(),
        "authorized_at_utc": authorized.isoformat(timespec="seconds"),
        "valid_until_utc": (authorized + timedelta(days=args.validity_days)).isoformat(timespec="seconds"),
        "scope": {
            "dataset_id": "nlp_code_engineering_pilot_v5",
            "route": "causal_pretraining",
            "tokenizer_dataset_id": "nlp_code_engineering_tokenizer_source_v5",
            "tokenizer_route": "tokenizer_fitting",
            "local_only": True,
            "training_run_authorized": True,
            "hardware_authorized": True,
            "final_test_scoring_authorized": args.authorize_final_test,
            "source_payload_redistribution": False,
            "external_checkpoint_or_model_release": False,
            "device": "cuda:0",
            "precision": "fp32",
            "max_runs": len(prereg["arms"]) * len(contract["seeds"]),
            "target_tokens_per_run": contract["effective_optimizer_target_tokens_per_arm_seed"],
            "total_target_tokens": contract["total_effective_optimizer_target_tokens"],
            "max_optimizer_steps_per_run": contract["max_optimizer_steps_per_run"],
            "final_test_policy": prereg["data_and_blinding"]["final_test_policy"],
        },
        "hardware": hardware,
        "bindings": {
            label: {"path": relative(path), "sha256": sha256_file(path)}
            for label, path in bindings.items()
        },
        "boundary": {
            "registry_candidate_states_are_not_modified": True,
            "authorization_is_not_an_ed25519_signature": True,
            "external_route_publication_authorized": False,
            "source_payload_redistribution_authorized": False,
            "checkpoint_or_model_release_authorized": False,
            "human_semantic_labels_required": False,
            "final_test_payload_may_be_opened_only_once_after_all_checkpoints_are_frozen": True,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(profile, ensure_ascii=False, indent=2) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent,
                                     prefix=".profile-check-", delete=False) as temporary:
        temporary_path = Path(temporary.name)
        temporary.write(encoded)
    try:
        verification = verify_local_research_profile(
            temporary_path, expected_preregistration_path=prereg_path,
        )
        if verification["status"] != "pass":
            raise PermissionError(f"local research profile failed verification: {verification['errors']}")
        with open(output, "x", encoding="utf-8", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
            stream.write(encoded)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(json.dumps({"status": "recorded_local_only", "profile": relative(output),
                      "sha256": sha256_file(output), "operator_id": profile["operator_id"],
                      "valid_until_utc": profile["valid_until_utc"],
                      "external_release_authorized": False}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
