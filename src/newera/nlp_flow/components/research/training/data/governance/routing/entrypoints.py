"""CI inventory of repository-owned data-consuming training entrypoints."""
from __future__ import annotations

from pathlib import Path

from ..runtime.context import current_runtime_context

ROUTE_GUARD_MODULE = "newera.nlp_flow.components.research.training.data.governance.routing.catalog_route_guard"

# The marker names the route check executed before opening source examples.
ENTRYPOINT_BINDINGS = {
    "project/scripts/experiments/training/models/train_nlp_compact.py": "audit_catalog_route",
    "project/scripts/experiments/training/models/train_nlp_tokenizer.py": "audit_catalog_route",
    "project/scripts/experiments/training/policies/train_nlp_hierarchical_tree.py": "audit_catalog_route",
    "project/scripts/experiments/training/policies/train_nlp_json_policy.py": "audit_catalog_route",
    "project/scripts/experiments/training/policies/train_nlp_prefix_tree_policy.py": "audit_catalog_route",
    "project/scripts/experiments/training/policies/train_nlp_real_corpus_tree_policy.py": "audit_catalog_route",
    "project/scripts/experiments/training/neurons/run_lcne_single_neuron_current_clamp.py":
        "audit_catalog_dataset_eligibility",
    "project/scripts/experiments/training/neurons/run_microns_activity_prediction.py":
        "audit_catalog_dataset_eligibility",
    "project/scripts/experiments/training/neurons/run_single_cell_current_clamp_response.py":
        "audit_catalog_dataset_eligibility",
    "project/scripts/experiments/training/neurons/diagnostics/profile_microns_activity_scaling.py":
        "audit_catalog_dataset_eligibility",
}


def _workspace_root(root: Path | None) -> Path:
    if root is not None:
        return Path(root).resolve(strict=True)
    return current_runtime_context().require_project_root()


def discovered_entrypoints(root: Path | None = None) -> set[str]:
    root = _workspace_root(root)
    patterns = (
        "project/scripts/experiments/training/models/train_nlp_*.py",
        "project/scripts/experiments/training/policies/train_nlp_*.py",
    )
    return {path.relative_to(root).as_posix()
            for pattern in patterns for path in root.glob(pattern) if path.is_file()}


def validate_entrypoints(root: Path | None = None) -> list[str]:
    root = _workspace_root(root)
    errors = []
    discovered = discovered_entrypoints(root)
    registered = set(ENTRYPOINT_BINDINGS)
    for path in sorted(discovered - registered):
        errors.append(f"unregistered training entrypoint: {path}")
    for path in sorted(registered - discovered):
        # Neuron task wrappers are intentionally enumerated separately from the NLP trainer glob.
        if not path.startswith("project/scripts/experiments/training/neurons/"):
            errors.append(f"stale training entrypoint registration: {path}")
    for relative, marker in ENTRYPOINT_BINDINGS.items():
        path = root / relative
        if not path.is_file():
            errors.append(f"registered training entrypoint is missing: {relative}")
            continue
        source = path.read_text(encoding="utf-8")
        if marker not in source:
            errors.append(f"{relative} lacks pre-read route guard call {marker}")
        if relative.endswith("profile_microns_activity_scaling.py"):
            if "run_microns_activity_prediction" not in source:
                errors.append(f"{relative} does not delegate to the guarded MICrONS runner")
        elif ROUTE_GUARD_MODULE not in source:
            errors.append(f"{relative} does not import the shared route guard")
    return errors
