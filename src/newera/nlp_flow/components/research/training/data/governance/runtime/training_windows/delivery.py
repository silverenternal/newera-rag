"""Content-free, replayable train-delivery manifests for evidence windows."""
from __future__ import annotations

import hashlib
import json
import random
import re
from typing import Any

from ...rag7.core.training_demand.selection.budgeted_sets import (
    select_budgeted_teaching_bundles,
    verify_budgeted_teaching_selection,
)

SELECTION_POLICY = "ranked_record_then_source_window_with_seeded_tiebreak_v1"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _delivery_identity(body: dict[str, Any]) -> str:
    from ...provenance.identity import stable_id

    return stable_id("governed_train_delivery", body)


def _dedup_group_id(content_sha256: str) -> str:
    from ...provenance.identity import stable_id

    return stable_id("training_content_dedup_group", {"content_sha256": content_sha256})


def _verify_teaching_selection(selection: dict[str, Any]) -> None:
    if not isinstance(selection, dict):
        raise TypeError("teaching selection receipt must be an object")
    body = {key: value for key, value in selection.items() if key != "selection_sha256"}
    claimed = selection.get("selection_sha256")
    if (selection.get("schema_version") != "newera-budgeted-teaching-selection-v2"
            or not isinstance(claimed, str) or _SHA256.fullmatch(claimed) is None
            or _digest(body) != claimed):
        raise PermissionError("teaching selection receipt failed its content identity check")
    selected = selection.get("selected_window_ids")
    target_budget = selection.get("token_budget")
    selected_targets = selection.get("selected_target_tokens")
    if (not isinstance(selected, list) or not selected
            or any(not isinstance(item, str) or not item for item in selected)
            or len(selected) != len(set(selected))
            or isinstance(target_budget, bool) or not isinstance(target_budget, int) or target_budget < 1
            or isinstance(selected_targets, bool) or not isinstance(selected_targets, int)
            or not 1 <= selected_targets <= target_budget):
        raise ValueError("teaching selection receipt has invalid selected windows or target budget")
    for field in ("candidate_window_inventory_sha256", "teaching_bundle_inventory_sha256",
                  "demand_registry_sha256", "selection_config_sha256"):
        if not isinstance(selection.get(field), str) or _SHA256.fullmatch(selection[field]) is None:
            raise ValueError(f"teaching selection receipt requires {field}")


def compile_train_delivery(
    loader: Any,
    *,
    target_budget: int,
    seed: int,
    record_ids: list[str] | tuple[str, ...] | None = None,
    window_ids: list[str] | tuple[str, ...] | None = None,
    adaptive_decision_id: str | None = None,
    max_windows: int = 4096,
    selection_policy: str = SELECTION_POLICY,
    teaching_selection: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile a bounded train-only delivery from live-verified evidence windows.

    The result contains references and hashes only. The loader re-fetches source
    text, rights, revision and tokenizer-bound windows when the manifest is
    consumed; this function never serializes token IDs or source payloads.
    """
    if (isinstance(target_budget, bool) or not isinstance(target_budget, int) or target_budget < 1
            or isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
            or isinstance(max_windows, bool) or not isinstance(max_windows, int) or not 1 <= max_windows <= 4096
            or (adaptive_decision_id is not None
                and (not isinstance(adaptive_decision_id, str) or _SHA256.fullmatch(adaptive_decision_id) is None))
            or selection_policy != SELECTION_POLICY):
        raise ValueError("delivery requires a positive target budget, seed, window cap and supported policy")
    snapshot = getattr(loader, "snapshot", None)
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("snapshot_id"), str):
        raise TypeError("delivery compiler requires a live GovernedTrainingLoader")
    route, purpose = snapshot.get("route"), snapshot.get("purpose")
    if not isinstance(route, str) or not route or purpose not in {"causal_pretraining", "training_selection"}:
        raise PermissionError("training delivery requires a route-bound training purpose")
    records = snapshot.get("records")
    if (not isinstance(records, list) or not records
            or any(not isinstance(row, dict) or row.get("split") != "train" for row in records)):
        raise PermissionError("training delivery accepts only a nonempty train-only snapshot")
    refs = loader.compile_evidence_window_refs(record_ids=record_ids)
    if not isinstance(refs, list) or not refs or len(refs) > max_windows:
        raise ValueError("evidence-window inventory is empty or exceeds the registered delivery cap")
    if (any(not isinstance(ref, dict) or not isinstance(ref.get("window_id"), str)
            or not isinstance(ref.get("record_id"), str) for ref in refs)
            or len({ref["window_id"] for ref in refs}) != len(refs)):
        raise PermissionError("evidence-window inventory has malformed or duplicate identities")
    eligible_refs = refs
    explicit_window_ids: list[str] | None = None
    if window_ids is not None:
        if teaching_selection is not None:
            raise ValueError("explicit adaptive window IDs and teaching-bundle selection are separate policies")
        if (not isinstance(window_ids, (list, tuple)) or not window_ids or len(window_ids) > max_windows
                or any(not isinstance(item, str) or not item for item in window_ids)
                or len(window_ids) != len(set(window_ids))):
            raise ValueError("explicit window selection must contain unique nonempty IDs within the window cap")
        requested_window_ids = set(window_ids)
        refs_by_id = {ref["window_id"]: ref for ref in refs}
        if not requested_window_ids <= refs_by_id.keys():
            raise PermissionError("explicit delivery window IDs are outside the live governed evidence inventory")
        explicit_window_ids = sorted(requested_window_ids)
        refs = [refs_by_id[window_id] for window_id in explicit_window_ids]
    if teaching_selection is not None:
        _verify_teaching_selection(teaching_selection)
        if teaching_selection["token_budget"] != target_budget:
            raise PermissionError("teaching selection and governed delivery target budgets differ")
        selected_ids = set(teaching_selection["selected_window_ids"])
        eligible_ids = {ref["window_id"] for ref in refs}
        if not selected_ids <= eligible_ids:
            raise PermissionError("teaching selection references windows outside the live governed inventory")
        refs = [ref for ref in refs if ref["window_id"] in selected_ids]
        if not refs or {ref["window_id"] for ref in refs} != selected_ids:
            raise PermissionError("live governed window inventory does not close the teaching selection")
        target_counts = [ref.get("target_count") for ref in refs]
        if (any(isinstance(count, bool) or not isinstance(count, int) or count < 1 for count in target_counts)
                or sum(target_counts) != teaching_selection["selected_target_tokens"]):
            raise PermissionError("teaching selection target-token count differs from current governed windows")
    rng = random.Random(seed)
    # Preserve retrieval rank and source order; seeded ordering only resolves
    # windows with the same record and token start deterministically.
    grouped: dict[str, list[dict[str, Any]]] = {}
    record_order: list[str] = []
    for ref in refs:
        if not isinstance(ref, dict) or not isinstance(ref.get("record_id"), str):
            raise ValueError("window reference lacks a record identity")
        record_id = ref["record_id"]
        if record_id not in grouped:
            grouped[record_id] = []
            record_order.append(record_id)
        grouped[record_id].append(ref)
    ordered_refs: list[dict[str, Any]] = []
    for record_id in record_order:
        rows = sorted(grouped[record_id], key=lambda row: (
            row.get("token_start", -1), row.get("window_id", ""),
        ))
        # Seed affects only exact ties; ordinary source-window order is stable.
        tie_groups: dict[int, list[dict[str, Any]]] = {}
        for row in rows:
            tie_groups.setdefault(int(row.get("token_start", -1)), []).append(row)
        for token_start in sorted(tie_groups):
            tied = tie_groups[token_start]
            rng.shuffle(tied)
            ordered_refs.extend(tied)
    selected: list[dict[str, Any]] = []
    selected_targets = 0
    selected_groups: dict[str, str] = {}
    snapshot_by_id = {row["id"]: row for row in records}
    deduplicated_windows = 0
    for ref in ordered_refs:
        targets = ref.get("target_count")
        if (isinstance(targets, bool) or not isinstance(targets, int) or targets < 1
                or not isinstance(ref.get("target_mask_sha256"), str)
                or _SHA256.fullmatch(ref["target_mask_sha256"]) is None):
            raise PermissionError("evidence-window target count or mask digest is malformed")
        source = snapshot_by_id.get(ref["record_id"])
        if source is None:
            raise PermissionError("evidence window is not bound to a snapshot source record")
        group_id = _dedup_group_id(source.get("content_sha256", ""))
        previous_record = selected_groups.get(group_id)
        if previous_record is not None and previous_record != ref["record_id"]:
            if teaching_selection is not None:
                raise PermissionError("teaching selection violates exact-content record deduplication")
            deduplicated_windows += 1
            continue
        if selected_targets + targets > target_budget:
            if teaching_selection is not None:
                raise PermissionError("teaching selection exceeds its registered target-token budget")
            continue
        selected.append(ref)
        selected_targets += targets
        selected_groups[group_id] = ref["record_id"]
    if not selected:
        raise ValueError("target budget cannot fit any complete evidence window")
    if len({row["window_id"] for row in selected}) != len(selected):
        raise PermissionError("delivery selection contains duplicate evidence windows")
    snapshot_records = snapshot_by_id
    selected_record_ids = list(dict.fromkeys(row["record_id"] for row in selected))
    record_refs = []
    for record_id in selected_record_ids:
        source = snapshot_records.get(record_id)
        if source is None or source.get("split") != "train":
            raise PermissionError("selected delivery record is absent or outside the train split")
        record_refs.append({
            "record_id": record_id,
            "dataset_id": source["dataset_id"],
            "split": source["split"],
            "content_sha256": source["content_sha256"],
            "upstream_revision": source["upstream_revision"],
            "dedup_group_id": _dedup_group_id(source["content_sha256"]),
            "purpose_valid_until": source.get("purpose_valid_until"),
        })
    policy = {"name": selection_policy, "rank_order": "record retrieval order then token start",
              "tie_break": "seeded shuffle among equal token_start windows",
              "budget_rule": "take complete windows that fit; skip oversized window and continue",
              "seed": seed}
    if explicit_window_ids is not None:
        policy["window_selection"] = "explicit_governed_window_ids_v1"
        policy["window_ids_sha256"] = hashlib.sha256(_canonical(explicit_window_ids)).hexdigest()
    if adaptive_decision_id is not None:
        if explicit_window_ids is None:
            raise ValueError("adaptive decision binding requires an exact explicit evidence-window set")
        policy["adaptive_decision_id"] = adaptive_decision_id
    body = {
        "schema_version": "newera-governed-train-delivery-v1",
        "snapshot_id": snapshot["snapshot_id"],
        "route": route,
        "purpose": purpose,
        "split": "train",
        "tokenizer_sha256": snapshot["tokenizer_sha256"],
        "preprocessing_sha256": snapshot["preprocessing_sha256"],
        "target_budget": target_budget,
        "target_count": selected_targets,
        "unspent_target_budget": target_budget - selected_targets,
        "window_count": len(selected),
        "eligible_window_count": len(eligible_refs),
        "skipped_window_count": len(eligible_refs) - len(selected),
        "deduplicated_window_count": deduplicated_windows,
        "selection_policy": policy,
        "selection_policy_sha256": _digest(policy),
        "teaching_selection": teaching_selection,
        "record_refs": record_refs,
        "window_refs": selected,
        "source_payload_included": False,
        "native_token_ids_included": False,
        "test_split_used": False,
        "validation_split_used": False,
    }
    return {**body, "delivery_id": _delivery_identity(body)}


def preview_budgeted_teaching_delivery(
    loader: Any,
    *,
    candidate_evidence: list[dict[str, Any]],
    bundles: list[dict[str, Any]],
    demand_weights: dict[str, float],
    demand_alias_to_cluster: dict[str, str],
    target_budget: int,
    seed: int,
    max_records: int,
    source_family_cap: float = 0.5,
    max_windows_per_record: int = 4,
    exact_oracle_limit: int = 18,
    max_windows: int = 4096,
) -> dict[str, Any]:
    """Explain a teaching-set decision and include a delivery only when it is ready.

    Candidate annotations may declare retrieval associations and independently
    verified task-support receipts. Each receipt is replayed against the current
    source window using the registered non-executing program oracle. Source
    identity, content, revision, tokenizer, spans, split, and token costs are
    always taken from the governed loader itself.
    """
    if not isinstance(candidate_evidence, list) or not candidate_evidence or len(candidate_evidence) > max_windows:
        raise ValueError("candidate evidence must contain a bounded nonempty window inventory")
    snapshot = getattr(loader, "snapshot", None)
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("records"), list):
        raise TypeError("teaching bundle delivery requires a live governed training loader")
    live_refs = loader.compile_evidence_window_refs()
    live_by_id = {row.get("window_id"): row for row in live_refs if isinstance(row, dict)}
    records = {row.get("id"): row for row in snapshot["records"] if isinstance(row, dict)}
    annotated: set[str] = set()
    windows = []
    annotation_fields = {
        "window_id", "api_version", "demand_support", "task_support_receipts",
        "utility_proxy", "near_duplicate_group",
    }


    for annotation in candidate_evidence:
        if not isinstance(annotation, dict) or set(annotation) - annotation_fields:
            raise ValueError("candidate evidence contains unsupported fields or is malformed")
        window_id = annotation.get("window_id")
        ref = live_by_id.get(window_id)
        if (not isinstance(window_id, str) or window_id in annotated or ref is None
                or ref.get("split", "train") != "train"):
            raise PermissionError("candidate evidence is duplicated or detached from live train windows")
        source = records.get(ref.get("record_id"))
        source_family = (source.get("source_family") or source.get("dataset_id")
                         if isinstance(source, dict) else None)
        if not isinstance(source_family, str) or not source_family:
            raise PermissionError("governed training source lacks a declared source family")
        api_version = annotation.get("api_version")
        if not isinstance(api_version, str) or not api_version:
            raise ValueError("candidate evidence must bind an explicit API or source version")
        demand_support = annotation.get("demand_support", [])
        receipts = annotation.get("task_support_receipts", [])
        if (not isinstance(demand_support, list)
                or any(not isinstance(key, str) or not key for key in demand_support)
                or len(demand_support) != len(set(demand_support))
                or not isinstance(receipts, list)):
            raise ValueError("candidate evidence requires canonical demand IDs and oracle receipts")
        if receipts and not set(demand_support):
            raise PermissionError("oracle support receipts must refer to an explicitly associated demand")
        verified_demands: list[str] = []
        if receipts:
            source_text_fn = getattr(getattr(loader, "store", None), "training_text", None)
            if not callable(source_text_fn):
                raise TypeError("oracle receipt replay requires live governed source-text access")
            live_metadata, source_text = source_text_fn(
                loader.snapshot_id, ref["record_id"],
                current_snapshot_id=loader.current_snapshot_id,
            )
            if (not isinstance(source_text, str)
                    or live_metadata.get("content_sha256") != source.get("content_sha256")
                    or live_metadata.get("upstream_revision") != source.get("upstream_revision")):
                raise PermissionError("oracle source text differs from the live governed source revision")
            from ...rag7.core.training_demand.supply.program_oracle import (
                evaluate_python_window_task_support,
            )

            source_start, source_end = ref.get("source_char_start"), ref.get("source_char_end")
            if (isinstance(source_start, bool) or not isinstance(source_start, int) or source_start < 0
                    or isinstance(source_end, bool) or not isinstance(source_end, int)
                    or source_end <= source_start or source_end > len(source_text)):
                raise PermissionError("oracle receipt window lacks live source-character boundaries")
            target_identity = {
                "content_sha256": live_metadata["content_sha256"],
                "tokenizer_sha256": snapshot["tokenizer_sha256"],
                "preprocessing_sha256": snapshot["preprocessing_sha256"],
                "target_token_start": ref.get("token_start"),
                "target_token_end": ref.get("token_end"),
            }
            target_signature = _digest(target_identity)
            seen_receipts: set[str] = set()
            for receipt in receipts:
                if not isinstance(receipt, dict):
                    raise ValueError("task_support_receipts must contain receipt objects")
                demand_key = receipt.get("demand_key")
                if (not isinstance(demand_key, str) or demand_key not in demand_support
                        or demand_key in seen_receipts):
                    raise PermissionError("oracle receipt demand is detached or duplicated")
                seen_receipts.add(demand_key)
                rebuilt_receipt = evaluate_python_window_task_support(
                    source_text,
                    source_char_start=source_start,
                    source_char_end=source_end,
                    function_name=receipt.get("function_name"),
                    demand_key=demand_key,
                    record_id=ref["record_id"],
                    upstream_revision=str(source.get("upstream_revision") or "unknown"),
                    content_sha256=live_metadata["content_sha256"],
                    tokenizer_sha256=snapshot["tokenizer_sha256"],
                    preprocessing_sha256=snapshot["preprocessing_sha256"],
                    window_id=window_id,
                    target_signature_sha256=target_signature,
                )
                if rebuilt_receipt.get("status") != "verified" or rebuilt_receipt != receipt:
                    raise PermissionError("task-support receipt does not replay against the live source window")
                verified_demands.append(demand_key)
        annotated.add(window_id)
        windows.append({
            "window_id": window_id,
            "record_id": ref["record_id"],
            "source_family": source_family,
            "source_revision": ref["revision"],
            "api_version": api_version,
            "target_tokens": ref["target_count"],
            "demand_support": demand_support,
            "task_support_verified": verified_demands,
            "utility_proxy": annotation.get("utility_proxy"),
            "near_duplicate_group": annotation.get("near_duplicate_group"),
        })
    selection = select_budgeted_teaching_bundles(
        windows,
        bundles,
        demand_weights=demand_weights,
        demand_alias_to_cluster=demand_alias_to_cluster,
        token_budget=target_budget,
        max_records=max_records,
        source_family_cap=source_family_cap,
        max_windows_per_record=max_windows_per_record,
        exact_oracle_limit=exact_oracle_limit,
    )
    if not verify_budgeted_teaching_selection(
        selection,
        windows,
        bundles,
        demand_weights=demand_weights,
        demand_alias_to_cluster=demand_alias_to_cluster,
    ):
        raise RuntimeError("teaching bundle selection did not replay from its live candidate inputs")
    delivery = None
    if selection["selected_window_ids"]:
        delivery = compile_train_delivery(
            loader,
            target_budget=target_budget,
            seed=seed,
            max_windows=max_windows,
            teaching_selection=selection,
        )
    return {
        "schema_version": "newera-teaching-delivery-preview-v1",
        "status": "ready" if delivery is not None else "needs_more_evidence_or_supply",
        "selection": selection,
        "delivery": delivery,
        "source_payload_included": False,
        "test_split_used": False,
        "validation_split_used": False,
    }


def preview_graph_guided_teaching_delivery(
    loader: Any,
    *,
    evidence_bundle: dict[str, Any],
    demand_contracts: dict[str, dict[str, str]],
    demand_weights: dict[str, float],
    demand_alias_to_cluster: dict[str, str] | None = None,
    target_budget: int,
    seed: int,
    max_records: int,
    source_family_cap: float = 0.5,
    max_windows_per_record: int = 4,
    exact_oracle_limit: int = 18,
    max_windows: int = 4096,
) -> dict[str, Any]:
    """Assemble graph-supported code roles, replay oracle support, then preview train delivery."""
    from ...rag7.core.training_demand.supply.graph_teaching import assemble_graph_teaching_inputs

    assembly = assemble_graph_teaching_inputs(
        loader,
        evidence_bundle,
        demand_contracts=demand_contracts,
        demand_weights=demand_weights,
        max_windows=max_windows,
    )
    if not assembly["bundles"]:
        return {
            "schema_version": "newera-graph-guided-teaching-preview-v1",
            "status": "needs_more_evidence_or_supply",
            "assembly": assembly["diagnostics"],
            "selection": None,
            "delivery": None,
            "source_payload_included": False,
            "test_split_used": False,
            "validation_split_used": False,
        }
    preview = preview_budgeted_teaching_delivery(
        loader,
        candidate_evidence=assembly["candidate_evidence"],
        bundles=assembly["bundles"],
        demand_weights=assembly["demand_weights"],
        demand_alias_to_cluster=demand_alias_to_cluster or assembly["demand_alias_to_cluster"],
        target_budget=target_budget,
        seed=seed,
        max_records=max_records,
        source_family_cap=source_family_cap,
        max_windows_per_record=max_windows_per_record,
        exact_oracle_limit=exact_oracle_limit,
        max_windows=max_windows,
    )
    delivery = preview["delivery"]
    if delivery is not None:
        selected_bundle_ids = preview["selection"]["selected_bundle_ids"]
        lineage_by_id = {row["bundle_id"]: row for row in assembly["bundle_lineage"]}
        selected_lineage = []
        for bundle_id in selected_bundle_ids:
            row = lineage_by_id.get(bundle_id)
            if row is None:
                raise PermissionError("selected teaching bundle is detached from typed graph lineage")
            selected_lineage.append(row)
        lineage_body = {
            "schema_version": "newera-graph-teaching-lineage-v1",
            "evidence_bundle_id": assembly["diagnostics"]["evidence_bundle_id"],
            "evidence_bundle_sha256": assembly["diagnostics"]["evidence_bundle_sha256"],
            "selection_sha256": preview["selection"]["selection_sha256"],
            "selected_bundles": selected_lineage,
            "semantic_support": "not_evaluated",
            "source_payload_included": False,
            "test_split_used": False,
            "validation_split_used": False,
        }
        graph_lineage = {**lineage_body, "lineage_sha256": _digest(lineage_body)}
        delivery_body = {key: value for key, value in delivery.items() if key != "delivery_id"}
        delivery_body["schema_version"] = "newera-governed-train-delivery-v2"
        delivery_body["training_graph_lineage"] = graph_lineage
        delivery = {**delivery_body, "delivery_id": _delivery_identity(delivery_body)}
        verify_train_delivery(loader.snapshot, delivery)
    return {
        "schema_version": "newera-graph-guided-teaching-preview-v1",
        "status": preview["status"],
        "assembly": assembly["diagnostics"],
        "selection": preview["selection"],
        "delivery": delivery,
        "source_payload_included": False,
        "test_split_used": False,
        "validation_split_used": False,
    }


class NoFeasibleTeachingBundleError(ValueError):
    """Raised by the strict delivery API while preserving actionable preview details."""

    def __init__(self, preview: dict[str, Any]):
        self.preview = preview
        super().__init__("no complete teaching bundle has verified support within the registered constraints")


def compile_budgeted_teaching_delivery(
    loader: Any,
    *,
    candidate_evidence: list[dict[str, Any]],
    bundles: list[dict[str, Any]],
    demand_weights: dict[str, float],
    demand_alias_to_cluster: dict[str, str],
    target_budget: int,
    seed: int,
    max_records: int,
    source_family_cap: float = 0.5,
    max_windows_per_record: int = 4,
    exact_oracle_limit: int = 18,
    max_windows: int = 4096,
) -> dict[str, Any]:
    """Compile a delivery or raise an error carrying the complete blocker preview."""
    preview = preview_budgeted_teaching_delivery(
        loader,
        candidate_evidence=candidate_evidence,
        bundles=bundles,
        demand_weights=demand_weights,
        demand_alias_to_cluster=demand_alias_to_cluster,
        target_budget=target_budget,
        seed=seed,
        max_records=max_records,
        source_family_cap=source_family_cap,
        max_windows_per_record=max_windows_per_record,
        exact_oracle_limit=exact_oracle_limit,
        max_windows=max_windows,
    )
    if preview["delivery"] is None:
        raise NoFeasibleTeachingBundleError(preview)
    return preview["delivery"]


def verify_train_delivery(snapshot: dict[str, Any], delivery: dict[str, Any]) -> None:
    """Verify delivery identity and its route, split, lineage, and target closure."""
    if not isinstance(snapshot, dict) or not isinstance(delivery, dict):
        raise TypeError("snapshot and delivery must be objects")
    body = {key: value for key, value in delivery.items() if key != "delivery_id"}
    schema_version = delivery.get("schema_version")
    if (schema_version not in {"newera-governed-train-delivery-v1", "newera-governed-train-delivery-v2"}
            or delivery.get("delivery_id") != _delivery_identity(body)):
        raise PermissionError("train delivery identity or schema is invalid")
    if schema_version == "newera-governed-train-delivery-v1" and "training_graph_lineage" in delivery:
        raise PermissionError("v1 train delivery cannot carry unversioned graph lineage")
    if (delivery.get("snapshot_id") != snapshot.get("snapshot_id")
            or delivery.get("route") != snapshot.get("route")
            or delivery.get("purpose") != snapshot.get("purpose")
            or delivery.get("split") != "train"
            or delivery.get("tokenizer_sha256") != snapshot.get("tokenizer_sha256")
            or delivery.get("preprocessing_sha256") != snapshot.get("preprocessing_sha256")
            or delivery.get("test_split_used") is not False
            or delivery.get("validation_split_used") is not False
            or delivery.get("source_payload_included") is not False
            or delivery.get("native_token_ids_included") is not False):
        raise PermissionError("train delivery differs from its current train-only snapshot binding")
    for key in ("target_budget", "target_count", "window_count", "eligible_window_count",
                "skipped_window_count", "deduplicated_window_count", "unspent_target_budget"):
        value = delivery.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"delivery {key} must be a nonnegative integer")
    if (delivery["target_budget"] < 1 or delivery["target_count"] < 1
            or delivery["target_count"] > delivery["target_budget"]
            or delivery["unspent_target_budget"] != delivery["target_budget"] - delivery["target_count"]
            or delivery["window_count"] < 1
            or delivery["eligible_window_count"] < delivery["window_count"]
            or delivery["skipped_window_count"] != delivery["eligible_window_count"] - delivery["window_count"]
            or delivery["deduplicated_window_count"] > delivery["skipped_window_count"]):
        raise ValueError("delivery budget and window accounting do not close")
    policy = delivery.get("selection_policy")
    if (not isinstance(policy, dict) or policy.get("name") != SELECTION_POLICY
            or isinstance(policy.get("seed"), bool) or not isinstance(policy.get("seed"), int)
            or policy["seed"] < 0):
        raise ValueError("delivery selection policy is missing its supported name or seed")
    window_selection = policy.get("window_selection")
    if window_selection is not None and window_selection != "explicit_governed_window_ids_v1":
        raise ValueError("delivery declares an unsupported explicit window-selection policy")
    adaptive_decision_id = policy.get("adaptive_decision_id")
    if adaptive_decision_id is not None and (
        not isinstance(adaptive_decision_id, str) or _SHA256.fullmatch(adaptive_decision_id) is None
        or window_selection != "explicit_governed_window_ids_v1"
    ):
        raise ValueError("delivery adaptive decision binding is malformed or lacks exact window IDs")
    teaching_selection = delivery.get("teaching_selection")
    if teaching_selection is not None:
        _verify_teaching_selection(teaching_selection)
        if (teaching_selection.get("token_budget") != delivery.get("target_budget")
                or teaching_selection.get("selected_target_tokens") != delivery.get("target_count")):
            raise PermissionError("teaching selection receipt differs from the delivery target budget/count")
    if (snapshot.get("purpose") not in {"causal_pretraining", "training_selection"}
            or not isinstance(snapshot.get("records"), list) or not snapshot["records"]
            or any(not isinstance(row, dict) or row.get("split") != "train" for row in snapshot["records"])):
        raise PermissionError("the current source snapshot no longer qualifies as train-only")
    refs = delivery.get("window_refs")
    snapshot_records = {row["id"]: row for row in snapshot.get("records", []) if isinstance(row, dict)}
    if not isinstance(refs, list) or not refs or len(refs) != delivery.get("window_count"):
        raise ValueError("train delivery window inventory is incomplete")
    if window_selection == "explicit_governed_window_ids_v1":
        expected_window_ids_sha256 = _digest(sorted(ref.get("window_id") for ref in refs if isinstance(ref, dict)))
        if policy.get("window_ids_sha256") != expected_window_ids_sha256:
            raise PermissionError("explicit delivery window IDs differ from the bound selection policy")
    elif "window_ids_sha256" in policy:
        raise ValueError("delivery explicit window digest lacks its selection policy")
    seen: set[str] = set()
    targets = 0
    records: dict[str, dict[str, Any]] = {}
    for ref in refs:
        if not isinstance(ref, dict):
            raise ValueError("delivery window reference must be an object")
        record_id, window_id = ref.get("record_id"), ref.get("window_id")
        if (not isinstance(record_id, str) or record_id not in snapshot_records
                or not isinstance(window_id, str) or not window_id or window_id in seen
                or ref.get("content_sha256") != snapshot_records[record_id].get("content_sha256")
                or ref.get("revision") != snapshot_records[record_id].get("upstream_revision")
                or ref.get("split", "train") != "train"
                or ref.get("tokenizer_sha256") != delivery.get("tokenizer_sha256")
                or not isinstance(ref.get("target_mask_sha256"), str)
                or _SHA256.fullmatch(ref["target_mask_sha256"]) is None
                or not isinstance(ref.get("evidence_span_ids"), list)
                or not ref["evidence_span_ids"]
                or any(not isinstance(span_id, str) or not span_id for span_id in ref["evidence_span_ids"])):
            raise PermissionError("delivery window source, revision, tokenizer, split, or identity is stale")
        count = ref.get("target_count")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("delivery window target_count must be positive")
        seen.add(window_id)
        targets += count
        records[record_id] = snapshot_records[record_id]
    declared_records = delivery.get("record_refs")
    expected_records = [{"record_id": record_id, "dataset_id": row["dataset_id"], "split": "train",
                         "content_sha256": row["content_sha256"], "upstream_revision": row["upstream_revision"],
                         "dedup_group_id": _dedup_group_id(row["content_sha256"]),
                         "purpose_valid_until": row.get("purpose_valid_until")}
                        for record_id, row in records.items()]
    dedup_groups = [row["dedup_group_id"] for row in declared_records] if isinstance(declared_records, list) else []
    if (declared_records != expected_records or targets != delivery.get("target_count")
            or targets > delivery.get("target_budget", 0)
            or len(dedup_groups) != len(set(dedup_groups))
            or delivery.get("selection_policy_sha256") != _digest(delivery.get("selection_policy"))):
        raise PermissionError("delivery lineage or actual target-count closure is inconsistent")
    if (teaching_selection is not None
            and set(teaching_selection["selected_window_ids"]) != seen):
        raise PermissionError("delivery windows differ from the verified teaching selection")
    if schema_version == "newera-governed-train-delivery-v2":
        graph_lineage = delivery.get("training_graph_lineage")
        if not isinstance(graph_lineage, dict):
            raise PermissionError("v2 train delivery requires typed graph lineage")
        lineage_body = {key: value for key, value in graph_lineage.items() if key != "lineage_sha256"}
        selected_bundles = graph_lineage.get("selected_bundles")
        required_lineage_fields = {
            "schema_version", "evidence_bundle_id", "evidence_bundle_sha256", "selection_sha256",
            "selected_bundles", "semantic_support", "source_payload_included", "test_split_used",
            "validation_split_used",
        }
        if (set(lineage_body) != required_lineage_fields
                or graph_lineage.get("schema_version") != "newera-graph-teaching-lineage-v1"
                or graph_lineage.get("lineage_sha256") != _digest(lineage_body)
                or not isinstance(graph_lineage.get("evidence_bundle_id"), str)
                or not graph_lineage["evidence_bundle_id"]
                or not isinstance(graph_lineage.get("evidence_bundle_sha256"), str)
                or _SHA256.fullmatch(graph_lineage["evidence_bundle_sha256"]) is None
                or graph_lineage.get("selection_sha256") != (teaching_selection or {}).get("selection_sha256")
                or graph_lineage.get("semantic_support") != "not_evaluated"
                or graph_lineage.get("source_payload_included") is not False
                or graph_lineage.get("test_split_used") is not False
                or graph_lineage.get("validation_split_used") is not False
                or not isinstance(selected_bundles, list) or not selected_bundles):
            raise PermissionError("train delivery graph-lineage identity or scope is invalid")
        component_windows: set[str] = set()
        selected_bundle_ids = []
        ref_by_window_id = {ref["window_id"]: ref for ref in refs}
        for item in selected_bundles:
            required_item_fields = {
                "bundle_id", "claim_id", "relation_index", "demand_key", "source_record_id",
                "target_record_id", "definition_window_id", "usage_window_id", "roles", "semantic_support",
            }
            if (not isinstance(item, dict) or set(item) != required_item_fields
                    or any(not isinstance(item.get(key), str) or not item[key]
                           for key in ("bundle_id", "claim_id", "demand_key", "source_record_id",
                                       "target_record_id", "definition_window_id", "usage_window_id"))
                    or isinstance(item.get("relation_index"), bool)
                    or not isinstance(item.get("relation_index"), int) or item["relation_index"] < 0
                    or item.get("roles") != ["definition", "usage"]
                    or item.get("semantic_support") != "not_evaluated"
                    or item["definition_window_id"] == item["usage_window_id"]
                    or item["definition_window_id"] not in ref_by_window_id
                    or item["usage_window_id"] not in ref_by_window_id
                    or ref_by_window_id[item["definition_window_id"]].get("record_id") != item["target_record_id"]
                    or ref_by_window_id[item["usage_window_id"]].get("record_id") != item["source_record_id"]):
                raise PermissionError("train delivery contains malformed graph bundle lineage")
            selected_bundle_ids.append(item["bundle_id"])
            component_windows.update((item["definition_window_id"], item["usage_window_id"]))
        if (len(selected_bundle_ids) != len(set(selected_bundle_ids))
                or set(selected_bundle_ids) != set(teaching_selection["selected_bundle_ids"])
                or component_windows != seen):
            raise PermissionError("graph lineage does not cover the selected teaching bundles/windows")
