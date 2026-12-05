"""Bounded open-world diagnosis of whether governed training data can satisfy needs."""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from ..compiler import verify_training_need_plan
from .program_oracle import (
    evaluate_python_window_task_support,
    verify_python_window_task_support_receipt,
)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _demand_key(row: dict[str, Any]) -> str:
    return f"{row['capability_id']}::{row['metric_id']}"


def _unique_target_token_count(rows: list[dict[str, Any]]) -> int:
    """Count the union of target positions across duplicate/overlapping windows."""
    intervals: dict[tuple[str, str, str], list[tuple[int, int]]] = {}
    for row in rows:
        key = (row["content_sha256"], row["tokenizer_sha256"], row["preprocessing_sha256"])
        intervals.setdefault(key, []).append((row["target_token_start"], row["target_token_end"]))
    total = 0
    for spans in intervals.values():
        spans.sort()
        start, end = spans[0]
        for next_start, next_end in spans[1:]:
            if next_start <= end:
                end = max(end, next_end)
            else:
                total += end - start
                start, end = next_start, next_end
        total += end - start
    return total


def _independent_support_coverage(rows: list[dict[str, Any]]) -> tuple[int, int]:
    """Count supported examples after merging record, exact-content, and near-duplicate aliases."""
    parent = list(range(len(rows)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    owner_by_identity: dict[tuple[str, str], int] = {}
    for index, row in enumerate(rows):
        identities = [
            ("record", row["record_id"]),
            ("content", row["content_sha256"]),
        ]
        duplicate_group = row.get("near_duplicate_group")
        if duplicate_group is not None:
            identities.append(("near_duplicate", duplicate_group))
        for identity in identities:
            previous = owner_by_identity.setdefault(identity, index)
            union(index, previous)

    family_by_root: dict[int, set[str]] = {}
    for index, row in enumerate(rows):
        root = find(index)
        family = row.get("source_family") or row["dataset_id"]
        family_by_root.setdefault(root, set()).add(family.strip())
    # One duplicate component counts as one independent sample and contributes
    # at most one family, even when copies appear in several datasets.
    represented_families = {min(families) for families in family_by_root.values() if families}
    return len(family_by_root), len(represented_families)


def _verified_bundle_ids_by_demand(
    evidence: dict[str, Any] | None,
    candidate_windows: list[dict[str, Any]],
    verified_by_demand: dict[str, list[dict[str, Any]]],
    qualifying_by_demand: dict[str, list[dict[str, Any]]],
) -> tuple[dict[str, set[str]], str | None]:
    """Replay budgeted TeachingBundles and bind them to live task-oracle rows."""
    if evidence is None:
        return {}, None
    required = {"selection", "windows", "bundles", "demand_weights", "demand_alias_to_cluster"}
    if not isinstance(evidence, dict) or set(evidence) != required:
        raise ValueError("teaching selection evidence must include the exact replay inputs")
    from ..selection.budgeted_sets import verify_budgeted_teaching_selection

    selection = evidence["selection"]
    windows = evidence["windows"]
    bundles = evidence["bundles"]
    weights = evidence["demand_weights"]
    aliases = evidence["demand_alias_to_cluster"]
    if not verify_budgeted_teaching_selection(
            selection, windows, bundles, demand_weights=weights, demand_alias_to_cluster=aliases):
        return {}, None
    if weights.keys() != qualifying_by_demand.keys():
        raise ValueError("teaching selection demand registry must match the compiled training-need plan")

    verified_keys_by_window = {
        row["window_id"]: {key for key, rows in verified_by_demand.items()
                           if any(item["window_id"] == row["window_id"] for item in rows)}
        for row in candidate_windows
    }
    actual_by_window = {row["window_id"]: row for row in candidate_windows}
    expected_fields = (
        "window_id", "record_id", "source_family", "source_revision", "api_version",
        "target_tokens", "demand_support", "task_support_verified", "utility_proxy",
        "near_duplicate_group",
    )
    if not isinstance(windows, list) or len(windows) != len(actual_by_window):
        raise PermissionError("teaching selection inventory must cover the exact live candidate window set")
    supplied_by_id = {row.get("window_id"): row for row in windows if isinstance(row, dict)}
    if len(supplied_by_id) != len(windows) or supplied_by_id.keys() != actual_by_window.keys():
        raise PermissionError("teaching selection inventory is detached from live candidate windows")
    for window_id, row in actual_by_window.items():
        expected = {
            "window_id": window_id,
            "record_id": row["record_id"],
            "source_family": row.get("source_family") or row["dataset_id"],
            "source_revision": row["upstream_revision"],
            "api_version": row.get("api_version"),
            "target_tokens": row["unique_target_tokens"],
            "demand_support": sorted(row.get("supporting_demand_keys", [])),
            "task_support_verified": sorted(verified_keys_by_window[window_id]),
            "utility_proxy": row.get("utility_proxy"),
            "near_duplicate_group": row.get("near_duplicate_group"),
        }
        supplied = supplied_by_id[window_id]
        if any(supplied.get(field) != expected[field] for field in expected_fields):
            raise PermissionError("teaching selection window attributes do not match live oracle-bound candidates")

    selected_windows = set(selection["selected_window_ids"])
    selected_bundle_ids = set(selection["selected_bundle_ids"])
    bundle_by_id = {row["bundle_id"]: row for row in bundles}
    result: dict[str, set[str]] = {}
    for key, rows in qualifying_by_demand.items():
        verified_ids = {row["window_id"] for row in rows}
        qualifying = set()
        for bundle_id in selected_bundle_ids:
            bundle = bundle_by_id[bundle_id]
            component_ids = {component["window_id"] for component in bundle["components"]}
            if component_ids <= selected_windows and component_ids <= verified_ids:
                qualifying.add(bundle_id)
        result[key] = qualifying
    return result, selection["selection_sha256"]


def _recovery_actions(state: str) -> list[dict[str, Any]]:
    """Give each diagnostic state a bounded next action with an observable artifact."""
    actions = {
        "scan_incomplete": [
            ("resume_registered_scan", "complete the remaining authorized search scope", False,
             "complete search-scope receipt and candidate inventory"),
            ("compile_candidate_windows", "compile native-token windows for the complete candidate set", False,
             "window inventory bound to source, tokenizer, and preprocessing"),
        ],
        "permission_limited": [
            ("resolve_exact_training_authority", "obtain or verify train-purpose authority for the named source scope", True,
             "current row-level authorization decision"),
            ("rebuild_after_authority_check", "rerun route eligibility and retrieval after the authority decision", False,
             "new governance snapshot and search-scope receipt"),
        ],
        "unsupported": [
            ("verify_task_support", "evaluate candidate windows with an independent task oracle", False,
             "oracle receipt bound to demand, source revision, and window"),
            ("complete_teaching_bundle", "assemble all required prerequisite and target roles", False,
             "replay-verifiable complete teaching bundle"),
        ],
        "insufficient_supply": [
            ("find_distinct_training_evidence", "search current authorized sources for missing versions and independent examples", False,
             "source-family and version coverage inventory"),
            ("compile_budgeted_bundle", "select a complete bundle within the registered target-token budget", False,
             "bundle selection receipt with unique target-token count"),
        ],
        "not_found_within_budget": [
            ("discover_candidate_sources", "identify candidate sources matching the missing data shape and version", False,
             "content-free source candidate list"),
            ("review_source_authority", "check license, privacy, and train-purpose authority before import", True,
             "current source eligibility and route decision"),
            ("index_and_rescan", "index only eligible imported records and rerun the registered demand", False,
             "new index generation and complete search receipt"),
        ],
        "candidate_supply_sufficient_for_registered_budget": [
            ("compile_and_verify_bundle", "compile the selected windows and replay all demand and budget bindings", False,
             "verified bundle and train-delivery manifest"),
        ],
    }
    return [
        {
            "step": index,
            "action_id": action_id,
            "action": action,
            "requires_owner_input": requires_owner_input,
            "authorization_changed": False,
            "expected_evidence": evidence,
        }
        for index, (action_id, action, requires_owner_input, evidence) in enumerate(actions[state], start=1)
    ]


def verify_demand_supply_recovery_plan(plan: dict[str, Any]) -> bool:
    """Verify an immutable, proposal-only action plan derived from supply cards."""
    if not isinstance(plan, dict):
        return False
    digest = plan.get("recovery_plan_sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        return False
    body = {key: value for key, value in plan.items() if key != "recovery_plan_sha256"}
    if hashlib.sha256(_canonical(body)).hexdigest() != digest:
        return False
    steps = body.get("steps")
    if (body.get("schema_version") != "newera-demand-supply-recovery-plan-v1"
            or body.get("plan_type") != "governed_demand_supply_recovery"
            or body.get("status") != "proposal_only"
            or not isinstance(steps, list) or not steps or len(steps) > 4096
            or body.get("requests_sent") is not False
            or body.get("authorization_changed") is not False
            or body.get("source_payload_read") is not False
            or body.get("training_plan_registered") is not False):
        return False
    required_hashes = ("training_need_plan_sha256", "scan_scope_sha256", "supply_cards_sha256")
    if any(not isinstance(body.get(key), str) or len(body[key]) != 64
           or any(ch not in "0123456789abcdef" for ch in body[key]) for key in required_hashes):
        return False
    seen_step_ids: set[str] = set()
    for row in steps:
        if (not isinstance(row, dict)
                or set(row) != {"step_id", "demand_key", "diagnostic_state", "action_id", "action",
                                "requires_owner_input", "authorization_changed", "expected_evidence",
                                "request_specification"}
                or any(not isinstance(row.get(key), str) or not row[key]
                       for key in ("step_id", "demand_key", "diagnostic_state", "action_id", "action",
                                   "expected_evidence"))
                or not isinstance(row["requires_owner_input"], bool)
                or row["authorization_changed"] is not False
                or not isinstance(row["request_specification"], dict)
                or row["step_id"] in seen_step_ids):
            return False
        seen_step_ids.add(row["step_id"])
    return True


def _compile_demand_supply_recovery_plan(
    *, training_need_plan: dict[str, Any], scan_receipt: dict[str, Any], cards: list[dict[str, Any]],
    supply_cards_sha256: str,
) -> dict[str, Any]:
    steps = []
    for card in cards:
        demand_key = card["demand_key"]
        for action in card["recovery_actions"]:
            step_no = action["step"]
            steps.append({
                "step_id": f"{demand_key}::{step_no}::{action['action_id']}",
                "demand_key": demand_key,
                "diagnostic_state": card["state"],
                "action_id": action["action_id"],
                "action": action["action"],
                "requires_owner_input": action["requires_owner_input"],
                "authorization_changed": False,
                "expected_evidence": action["expected_evidence"],
                "request_specification": card["executable_data_request"],
            })
    body = {
        "schema_version": "newera-demand-supply-recovery-plan-v1",
        "plan_type": "governed_demand_supply_recovery",
        "status": "proposal_only",
        "training_need_plan_sha256": training_need_plan["plan_sha256"],
        "scan_scope_sha256": scan_receipt["scan_scope_sha256"],
        "supply_cards_sha256": supply_cards_sha256,
        "steps": steps,
        "requests_sent": False,
        "authorization_changed": False,
        "source_payload_read": False,
        "training_plan_registered": False,
    }
    return {**body, "recovery_plan_sha256": hashlib.sha256(_canonical(body)).hexdigest()}


def risk_coverage_curve(
    rows: list[dict[str, Any]],
    *,
    split_role: str,
    thresholds: list[float] | None = None,
) -> dict[str, Any]:
    """Report selective-support risk/coverage on an open development panel only."""
    if split_role not in {"development", "validation"}:
        raise PermissionError("abstention calibration cannot inspect test or sealed-final labels")
    if not isinstance(rows, list) or not rows or len(rows) > 100000:
        raise ValueError("risk-coverage panel must contain 1..100000 labeled cases")
    grid = thresholds if thresholds is not None else [index / 20 for index in range(21)]
    if (not isinstance(grid, list) or not grid
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(float(value)) or not 0 <= float(value) <= 1 for value in grid)):
        raise ValueError("risk-coverage thresholds must be finite values in [0,1]")
    normalized = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("risk-coverage rows must be objects")
        confidence = row.get("confidence")
        supported = row.get("gold_task_support")
        group = row.get("source_family")
        if (not isinstance(row, dict) or isinstance(confidence, bool)
                or not isinstance(confidence, (int, float)) or not math.isfinite(float(confidence))
                or not 0 <= float(confidence) <= 1 or not isinstance(supported, bool)
                or not isinstance(group, str) or not group):
            raise ValueError("risk-coverage rows need confidence, binary dev labels and source-family groups")
        normalized.append((float(confidence), supported, group))
    positive_count = sum(supported for _confidence, supported, _group in normalized)
    negative_count = len(normalized) - positive_count
    brier_score = math.fsum(
        (confidence - float(supported)) ** 2 for confidence, supported, _group in normalized
    ) / len(normalized)
    calibration_bins = []
    for bin_index in range(10):
        lower = bin_index / 10
        upper = (bin_index + 1) / 10
        members = [
            (confidence, supported)
            for confidence, supported, _group in normalized
            if lower <= confidence < upper or (bin_index == 9 and confidence == 1.0)
        ]
        if members:
            calibration_bins.append({
                "lower_inclusive": lower,
                "upper_exclusive": upper if bin_index < 9 else 1.0,
                "upper_inclusive": bin_index == 9,
                "case_count": len(members),
                "mean_confidence": math.fsum(row[0] for row in members) / len(members),
                "observed_support_rate": sum(row[1] for row in members) / len(members),
            })
    expected_calibration_error = math.fsum(
        row["case_count"] / len(normalized)
        * abs(row["mean_confidence"] - row["observed_support_rate"])
        for row in calibration_bins
    )
    curve = []
    for threshold in sorted(set(float(value) for value in grid)):
        accepted = [row for row in normalized if row[0] >= threshold]
        false_accepts = sum(not row[1] for row in accepted)
        rejected_positives = sum(row[1] for row in normalized if row[0] < threshold)
        family_metrics = []
        for family in sorted({row[2] for row in normalized}):
            family_rows = [row for row in normalized if row[2] == family]
            family_accepted = [row for row in family_rows if row[0] >= threshold]
            family_positive_count = sum(row[1] for row in family_rows)
            family_false_accepts = sum(not row[1] for row in family_accepted)
            family_false_absences = sum(row[1] for row in family_rows if row[0] < threshold)
            family_metrics.append({
                "source_family": family,
                "case_count": len(family_rows),
                "accepted_count": len(family_accepted),
                "false_accept_count": family_false_accepts,
                "selective_risk": (
                    family_false_accepts / len(family_accepted) if family_accepted else None
                ),
                "false_absence_count": family_false_absences,
                "false_absence_rate": (
                    family_false_absences / family_positive_count if family_positive_count else None
                ),
            })
        curve.append({
            "threshold": threshold,
            "accepted_count": len(accepted),
            "coverage": len(accepted) / len(normalized),
            "abstention_rate": 1.0 - len(accepted) / len(normalized),
            "false_accept_count": false_accepts,
            "selective_risk": false_accepts / len(accepted) if accepted else None,
            "false_absence_count": rejected_positives,
            "false_absence_rate": (
                rejected_positives / positive_count if positive_count else None
            ),
            "accepted_source_family_count": len({row[2] for row in accepted}),
            "source_family_metrics": family_metrics,
        })
    payload = {"split_role": split_role, "case_count": len(normalized),
               "source_family_count": len({row[2] for row in normalized}), "curve": curve,
               "positive_case_count": positive_count, "negative_case_count": negative_count,
               "brier_score": brier_score, "expected_calibration_error": expected_calibration_error,
               "calibration_bins": calibration_bins,
               "threshold_is_frozen": False,
               "interpretation": "development diagnostic; choose and freeze threshold before independent validation"}
    return {**payload, "report_sha256": hashlib.sha256(_canonical(payload)).hexdigest()}


def build_demand_supply_cards(
    training_need_plan: dict[str, Any],
    *,
    scan_receipt: dict[str, Any],
    candidate_windows: list[dict[str, Any]],
    minimum_unique_tokens: dict[str, int] | None = None,
    minimum_independent_records: dict[str, int] | None = None,
    minimum_source_families: dict[str, int] | None = None,
    oracle_source_text_by_window: dict[str, str] | None = None,
    teaching_selection_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Distinguish bounded search absence, unsupported evidence, and true supply gaps."""
    if not verify_training_need_plan(training_need_plan):
        raise PermissionError("training-need plan integrity check failed")
    required_scan_fields = {
        "authorized_pool_count", "scanned_record_count", "unscanned_record_count",
        "permission_filtered_count", "scan_budget_complete", "candidate_window_inventory_complete",
        "scan_scope_sha256",
        "scanned_source_versions",
    }
    if not isinstance(scan_receipt, dict) or set(scan_receipt) != required_scan_fields:
        raise ValueError("scan receipt must disclose authorized scope, coverage, and source versions")
    for key in ("authorized_pool_count", "scanned_record_count", "unscanned_record_count",
                "permission_filtered_count"):
        value = scan_receipt[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"scan_receipt.{key} must be a nonnegative integer")
    if (scan_receipt["scanned_record_count"] + scan_receipt["unscanned_record_count"]
            > scan_receipt["authorized_pool_count"]):
        raise ValueError("scan coverage counts exceed the authorized visible pool")
    if not isinstance(scan_receipt["scan_budget_complete"], bool):
        raise ValueError("scan_budget_complete must be boolean")
    if scan_receipt["scan_budget_complete"] != (scan_receipt["unscanned_record_count"] == 0):
        raise ValueError("scan completeness must agree with the unscanned record count")
    if not isinstance(scan_receipt["candidate_window_inventory_complete"], bool):
        raise ValueError("candidate window inventory completeness must be explicit")
    digest = scan_receipt["scan_scope_sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError("scan_scope_sha256 must be a lowercase SHA-256 digest")
    versions = scan_receipt["scanned_source_versions"]
    if not isinstance(versions, list) or any(not isinstance(row, dict) for row in versions):
        raise ValueError("scanned_source_versions must be a list of source/version declarations")
    scanned_versions: set[tuple[str, str, str]] = set()
    source_record_count = 0
    for row in versions:
        dataset_id = row.get("dataset_id")
        revision = row.get("upstream_revision")
        split = row.get("split")
        record_count = row.get("record_count")
        record_digest = row.get("record_ids_sha256")
        key = (dataset_id, revision, split)
        if (not isinstance(dataset_id, str) or not dataset_id
                or not isinstance(revision, str) or not revision
                or split != "train"
                or isinstance(record_count, bool) or not isinstance(record_count, int) or record_count < 1
                or not isinstance(record_digest, str) or len(record_digest) != 64
                or any(ch not in "0123456789abcdef" for ch in record_digest)
                or key in scanned_versions):
            raise ValueError("scanned source versions must be unique, train-only, and count/hash bound")
        scanned_versions.add(key)
        source_record_count += record_count
    if source_record_count != scan_receipt["scanned_record_count"]:
        raise ValueError("scanned source-version counts must equal the scanned record count")
    if not isinstance(candidate_windows, list) or len(candidate_windows) > 100000:
        raise ValueError("candidate_windows must be a bounded list")
    if oracle_source_text_by_window is not None and (
            not isinstance(oracle_source_text_by_window, dict)
            or any(not isinstance(key, str) or not isinstance(value, str)
                   for key, value in oracle_source_text_by_window.items())):
        raise ValueError("oracle source text must be an in-memory window-keyed mapping")
    minimum_unique_tokens = {} if minimum_unique_tokens is None else minimum_unique_tokens
    minimum_independent_records = (
        {} if minimum_independent_records is None else minimum_independent_records
    )
    minimum_source_families = {} if minimum_source_families is None else minimum_source_families
    known_demands = {_demand_key(row) for row in training_need_plan.get("demands", [])}
    for field, values in (
        ("minimum_unique_tokens", minimum_unique_tokens),
        ("minimum_independent_records", minimum_independent_records),
        ("minimum_source_families", minimum_source_families),
    ):
        if not isinstance(values, dict) or set(values) - known_demands:
            raise ValueError(f"{field} contains an unknown demand key or is not a mapping")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1
               for value in values.values()):
            raise ValueError(f"{field} values must be positive integers")
    seen_windows: set[str] = set()
    by_demand: dict[str, list[dict[str, Any]]] = {}
    verified_by_demand: dict[str, list[dict[str, Any]]] = {}
    for row in candidate_windows:
        if not isinstance(row, dict):
            raise ValueError("candidate window must be an object")
        if row.get("split") != "train" or row.get("authorization_state") != "eligible_train":
            raise PermissionError("demand-supply cards accept only currently authorized train windows")
        record_id = row.get("record_id")
        dataset_id = row.get("dataset_id")
        revision = row.get("upstream_revision")
        source_family = row.get("source_family")
        near_duplicate_group = row.get("near_duplicate_group")
        if (not isinstance(record_id, str) or not record_id
                or not isinstance(dataset_id, str) or not dataset_id
                or not isinstance(revision, str) or not revision
                or (source_family is not None
                    and (not isinstance(source_family, str) or not source_family.strip()))
                or (near_duplicate_group is not None
                    and (not isinstance(near_duplicate_group, str) or not near_duplicate_group.strip()))
                or (dataset_id, revision, "train") not in scanned_versions
                or row.get("scan_scope_sha256") != digest):
            raise PermissionError("candidate window is detached from the content-free scanned source/version receipt")
        window_id = row.get("window_id")
        if not isinstance(window_id, str) or not window_id or window_id in seen_windows:
            raise ValueError("candidate window IDs must be unique")
        seen_windows.add(window_id)
        tokens = row.get("unique_target_tokens")
        target_signature = row.get("target_signature_sha256")
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
            raise ValueError("unique_target_tokens must be a nonnegative integer")
        if (not isinstance(target_signature, str) or len(target_signature) != 64
                or any(ch not in "0123456789abcdef" for ch in target_signature)):
            raise ValueError("candidate window requires a target_signature_sha256 for unique exposure accounting")
        content_sha256 = row.get("content_sha256")
        tokenizer_sha256 = row.get("tokenizer_sha256")
        preprocessing_sha256 = row.get("preprocessing_sha256")
        target_start = row.get("target_token_start")
        target_end = row.get("target_token_end")
        if (not isinstance(content_sha256, str) or len(content_sha256) != 64
                or any(ch not in "0123456789abcdef" for ch in content_sha256)
                or not isinstance(tokenizer_sha256, str) or len(tokenizer_sha256) != 64
                or any(ch not in "0123456789abcdef" for ch in tokenizer_sha256)
                or not isinstance(preprocessing_sha256, str) or len(preprocessing_sha256) != 64
                or any(ch not in "0123456789abcdef" for ch in preprocessing_sha256)
                or isinstance(target_start, bool) or not isinstance(target_start, int) or target_start < 0
                or isinstance(target_end, bool) or not isinstance(target_end, int) or target_end <= target_start
                or target_end - target_start != tokens):
            raise ValueError("candidate target positions must bind content, tokenizer, and token count")
        expected_signature = hashlib.sha256(_canonical({
            "content_sha256": content_sha256,
            "tokenizer_sha256": tokenizer_sha256,
            "preprocessing_sha256": preprocessing_sha256,
            "target_token_start": target_start,
            "target_token_end": target_end,
        })).hexdigest()
        if target_signature != expected_signature:
            raise PermissionError("target signature does not match exact unique-token identity")
        keys = row.get("supporting_demand_keys", [])
        if not isinstance(keys, list) or any(not isinstance(item, str) for item in keys):
            raise ValueError("supporting_demand_keys must be a list of demand IDs")
        if set(keys) - known_demands:
            raise ValueError("candidate window references an unknown demand key")
        receipts = row.get("task_support_receipts", [])
        if not isinstance(receipts, list) or any(not isinstance(item, dict) for item in receipts):
            raise ValueError("task_support_receipts must be a list of independent oracle receipts")
        for key in keys:
            by_demand.setdefault(key, []).append(row)
            for receipt in receipts:
                oracle_source_text = (oracle_source_text_by_window or {}).get(window_id)
                if (not isinstance(oracle_source_text, str)
                        or not verify_python_window_task_support_receipt(
                        receipt, demand_key=key, record_id=record_id,
                        window_id=window_id,
                        source_char_start=row.get("source_char_start"),
                        source_char_end=row.get("source_char_end"),
                        target_signature_sha256=target_signature,
                    )
                        or receipt.get("content_sha256") != content_sha256
                        or receipt.get("tokenizer_sha256") != tokenizer_sha256
                        or receipt.get("preprocessing_sha256") != preprocessing_sha256
                        or receipt.get("upstream_revision") != revision):
                    continue
                try:
                    rebuilt_receipt = evaluate_python_window_task_support(
                        oracle_source_text,
                        source_char_start=row["source_char_start"],
                        source_char_end=row["source_char_end"],
                        function_name=receipt["function_name"],
                        demand_key=key,
                        record_id=record_id,
                        upstream_revision=revision,
                        content_sha256=content_sha256,
                        tokenizer_sha256=tokenizer_sha256,
                        preprocessing_sha256=preprocessing_sha256,
                        window_id=window_id,
                        target_signature_sha256=target_signature,
                    )
                except (KeyError, TypeError, ValueError, PermissionError):
                    continue
                if rebuilt_receipt == receipt:
                    verified_rows = verified_by_demand.setdefault(key, [])
                    if all(existing["window_id"] != window_id for existing in verified_rows):
                        verified_rows.append(row)
    required_versions = {
        _demand_key(demand): demand.get("failure_signature", {}).get("version")
        for demand in training_need_plan.get("demands", [])
    }
    qualifying_by_demand = {
        key: [row for row in verified_by_demand.get(key, [])
              if version is None or row.get("api_version") == version]
        for key, version in required_versions.items()
    }
    complete_bundles_by_demand, selection_receipt_sha256 = _verified_bundle_ids_by_demand(
        teaching_selection_evidence, candidate_windows, verified_by_demand, qualifying_by_demand,
    )
    cards = []
    for demand in training_need_plan.get("demands", []):
        key = _demand_key(demand)
        candidates = by_demand.get(key, [])
        retrieved_records = {row["record_id"] for row in candidates}
        task_supported = qualifying_by_demand[key]
        complete_bundles = complete_bundles_by_demand.get(key, set())
        unique_tokens = _unique_target_token_count(task_supported) if task_supported else 0
        task_supported_record_ids = {row["record_id"] for row in task_supported}
        independent_record_count, independent_source_family_count = _independent_support_coverage(task_supported)
        desired_tokens = minimum_unique_tokens.get(key, demand["allocated_token_budget"])
        desired_records = minimum_independent_records.get(key, 3)
        desired_families = minimum_source_families.get(key, 2)
        expected_version = required_versions[key]
        present_versions = sorted({str(row.get("api_version")) for row in candidates if row.get("api_version")})
        version_gap = expected_version is not None and not task_supported
        if not candidates:
            if scan_receipt["permission_filtered_count"]:
                state = "permission_limited"
            elif (not scan_receipt["scan_budget_complete"] or scan_receipt["unscanned_record_count"] > 0
                  or not scan_receipt["candidate_window_inventory_complete"]):
                # An empty result over a partial scan is an incomplete diagnosis,
                # not evidence that the authorized pool lacks suitable training data.
                state = "scan_incomplete"
            else:
                state = "not_found_within_budget"
        elif not verified_by_demand.get(key):
            state = "unsupported"
        elif not complete_bundles:
            state = "insufficient_supply"
        elif (unique_tokens < desired_tokens
              or independent_record_count < desired_records
              or independent_source_family_count < desired_families
              or version_gap):
            state = "insufficient_supply"
        else:
            state = "candidate_supply_sufficient_for_registered_budget"
        failure = demand.get("failure_signature", {})
        cards.append({
            "demand_key": key,
            "capability_id": demand["capability_id"],
            "metric_id": demand["metric_id"],
            "state": state,
            "authorized_visible_pool_count": scan_receipt["authorized_pool_count"],
            "scanned_record_count": scan_receipt["scanned_record_count"],
            "unscanned_record_count": scan_receipt["unscanned_record_count"],
            "retrieved_unique_record_count": len(retrieved_records),
            "task_supported_window_count": len(task_supported),
            "task_supported_record_count": len(task_supported_record_ids),
            "task_supported_independent_record_count": independent_record_count,
            "task_supported_source_family_count": independent_source_family_count,
            "complete_teaching_bundle_count": len(complete_bundles),
            "teaching_selection_receipt_sha256": selection_receipt_sha256,
            "available_unique_target_tokens": unique_tokens,
            "required_unique_target_tokens": desired_tokens,
            "required_independent_records": desired_records,
            "required_source_families": desired_families,
            "supply_gaps": [
                gap for missing, gap in (
                    (unique_tokens < desired_tokens, "unique_target_tokens"),
                    (independent_record_count < desired_records, "independent_records"),
                    (independent_source_family_count < desired_families, "source_families"),
                    (version_gap, "required_api_version"),
                ) if missing
            ],
            "expected_api_version": expected_version,
            "present_api_versions": present_versions,
            "version_gap": version_gap,
            "evidence_uncertainty": (
                "unscanned_pool_not_ruled_out" if scan_receipt["unscanned_record_count"]
                else "candidate_window_inventory_incomplete"
                if not scan_receipt["candidate_window_inventory_complete"]
                else "bounded_scan_complete"
            ),
            "executable_data_request": {
                "data_shapes": failure.get("allowed_data_shapes", ["complete source or API usage example"]),
                "language": failure.get("language"),
                "api": failure.get("api"),
                "version": expected_version,
                "minimum_unique_target_tokens": desired_tokens,
                "minimum_independent_records": desired_records,
                "minimum_source_families": desired_families,
                "preferred_source_order": [
                    "currently_authorized_registry_sources",
                    "new_sources_only_after_license_privacy_and_train_purpose_review",
                ],
                "preferred_action": "rescan_or_import_currently_authorized_source_then_refresh_index_and_rebuild_bundle",
                "new_authority_required": state == "permission_limited",
            },
            "recovery_actions": _recovery_actions(state),
        })
    payload = {
        "schema_version": 1,
        "report_type": "governed_training_demand_supply_cards",
        "training_need_plan_sha256": training_need_plan["plan_sha256"],
        "scan_receipt": scan_receipt,
        "candidate_window_count": len(candidate_windows),
        "cards": cards,
        "execution": "diagnostic_and_request_proposal_only",
        "authorization_changed": False,
        "source_payload_exported": False,
    }
    recovery_plan = _compile_demand_supply_recovery_plan(
        training_need_plan=training_need_plan,
        scan_receipt=scan_receipt,
        cards=cards,
        supply_cards_sha256=hashlib.sha256(_canonical(cards)).hexdigest(),
    )
    report = {**payload, "recovery_plan": recovery_plan}
    report["report_sha256"] = hashlib.sha256(_canonical(report)).hexdigest()
    if not verify_demand_supply_recovery_plan(recovery_plan):
        raise RuntimeError("compiled demand-supply recovery plan failed its own contract")
    return report


def build_demand_supply_cards_from_snapshot(
    training_need_plan: dict[str, Any],
    retrieval_report: dict[str, Any],
    snapshot: dict[str, Any],
    binding: dict[str, Any],
    *,
    loader: Any,
    minimum_unique_tokens: dict[str, int] | None = None,
    minimum_independent_records: dict[str, int] | None = None,
    minimum_source_families: dict[str, int] | None = None,
    teaching_selection_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Join a verified RAG7→RAG5 snapshot to live native-tokenizer windows.

    The loader recompiles evidence windows against current source text and rights.
    Retrieval rank remains association only; this adapter never upgrades task
    support or training effect. Because the snapshot contains a selected subset
    of retrieved candidates, it marks negative supply conclusions incomplete.
    """
    from ..delivery.bridge import verify_demand_snapshot_binding

    if not verify_training_need_plan(training_need_plan):
        raise PermissionError("training-need plan integrity check failed")
    if not verify_demand_snapshot_binding(training_need_plan, retrieval_report, snapshot, binding):
        raise PermissionError("RAG7 retrieval, train snapshot, and binding do not form a verified chain")
    claimed_report_hash = retrieval_report.get("retrieval_report_sha256")
    report_body = {key: value for key, value in retrieval_report.items() if key != "retrieval_report_sha256"}
    if (not isinstance(claimed_report_hash, str)
            or hashlib.sha256(_canonical(report_body)).hexdigest() != claimed_report_hash):
        raise PermissionError("retrieval report self-hash does not match the bound report body")
    current_snapshot_id = getattr(loader, "current_snapshot_id", None)
    loader_snapshot = getattr(loader, "snapshot", None)
    if (not isinstance(loader_snapshot, dict) or loader_snapshot != snapshot
            or current_snapshot_id != snapshot.get("governance_snapshot_id")
            or getattr(loader, "snapshot_id", None) != snapshot.get("snapshot_id")):
        raise PermissionError("governed loader is not attached to the exact current RAG5 snapshot")
    if (snapshot.get("route") != training_need_plan.get("training_route")
            or snapshot.get("purpose") != training_need_plan.get("training_purpose")
            or any(row.get("split") != "train" for row in snapshot.get("records", []))):
        raise PermissionError("window inventory must come from the exact train-only demand snapshot")
    ranking = snapshot.get("selection_trace", {}).get("rag_ranking", {})
    store = getattr(loader, "store", None)
    generation_fn = getattr(store, "generation", None)
    if (not isinstance(ranking, dict) or ranking.get("store_generation") != binding.get("store_generation")
            or not callable(generation_fn) or generation_fn() != binding.get("store_generation")):
        raise PermissionError("loader store generation differs from the frozen demand-to-snapshot binding")
    record_rows = snapshot.get("records")
    ranked_rows = snapshot.get("selection_trace", {}).get("rag_ranking", {}).get("ranked_records")
    candidates = retrieval_report.get("candidates")
    scan_receipt = retrieval_report.get("search_scope_receipt")
    if (not isinstance(record_rows, list) or not record_rows or not isinstance(ranked_rows, list)
            or not isinstance(candidates, list) or not isinstance(scan_receipt, dict)):
        raise ValueError("bound retrieval snapshot lacks records, evidence ranks, candidates, or scan receipt")
    reported_candidate_count = retrieval_report.get("candidate_count")
    if (isinstance(reported_candidate_count, bool) or not isinstance(reported_candidate_count, int)
            or reported_candidate_count != len(candidates)):
        raise PermissionError("retrieval candidate count does not match its candidate inventory")
    selected_ids = [row.get("id") for row in record_rows]
    if (any(not isinstance(item, str) or not item for item in selected_ids)
            or len(selected_ids) != len(set(selected_ids))
            or {row.get("record_id") for row in ranked_rows if isinstance(row, dict)} != set(selected_ids)):
        raise PermissionError("snapshot record inventory differs from its frozen RAG ranking")
    candidate_by_id = {row.get("record_id"): row for row in candidates if isinstance(row, dict)}
    if (len(candidate_by_id) != len(candidates)
            or any(not isinstance(record_id, str) or not record_id for record_id in candidate_by_id)):
        raise PermissionError("retrieval candidate inventory contains duplicate or malformed record IDs")
    if not set(selected_ids) <= candidate_by_id.keys():
        raise PermissionError("selected snapshot records are absent from the exact retrieval report")
    candidate_inventory_complete = set(selected_ids) == candidate_by_id.keys()
    demand_by_key = {
        _demand_key(demand): demand
        for demand in training_need_plan.get("demands", []) if isinstance(demand, dict)
    }
    compile_refs = getattr(loader, "compile_evidence_window_refs", None)
    if not callable(compile_refs):
        raise TypeError("governed loader must provide live evidence-window compilation")
    window_refs = compile_refs(record_ids=selected_ids)
    if generation_fn() != binding.get("store_generation"):
        raise PermissionError("governance store changed while compiling the candidate window inventory")
    if not isinstance(window_refs, list) or not window_refs:
        raise PermissionError("live governed loader produced no evidence-window inventory")

    record_by_id = {row["id"]: row for row in record_rows}
    candidate_windows = []
    seen_window_ids: set[str] = set()
    oracle_source_text_by_window: dict[str, str] = {}
    from .program_oracle import (
        evaluate_python_window_task_support,
        verify_python_window_task_support_receipt,
    )

    for ref in window_refs:
        if not isinstance(ref, dict):
            raise PermissionError("live evidence-window inventory contains a malformed row")
        record_id = ref.get("record_id")
        record = record_by_id.get(record_id)
        candidate = candidate_by_id.get(record_id)
        window_id = ref.get("window_id")
        target_count = ref.get("target_count")
        if (record is None or candidate is None or not isinstance(window_id, str) or not window_id
                or window_id in seen_window_ids
                or ref.get("content_sha256") != record.get("content_sha256")
                or ref.get("tokenizer_sha256") != snapshot.get("tokenizer_sha256")
                or ref.get("revision") != str(record.get("upstream_revision") or "unknown")
                or isinstance(target_count, bool) or not isinstance(target_count, int) or target_count < 1
                or candidate.get("semantic_support") != "unverified"):
            raise PermissionError("live training window is detached from source, tokenizer, or RAG evidence")
        seen_window_ids.add(window_id)
        supporting = candidate.get("supporting_demands", [])
        if not isinstance(supporting, list):
            raise PermissionError("retrieval demand associations are malformed")
        demand_keys = []
        for demand in supporting:
            if (not isinstance(demand, dict) or not isinstance(demand.get("capability_id"), str)
                    or not isinstance(demand.get("metric_id"), str)):
                raise PermissionError("retrieval demand association lacks capability/metric identity")
            demand_keys.append(f"{demand['capability_id']}::{demand['metric_id']}")
        if len(demand_keys) != len(set(demand_keys)):
            demand_keys = list(dict.fromkeys(demand_keys))
        target_identity = {
            "content_sha256": record["content_sha256"],
            "tokenizer_sha256": snapshot["tokenizer_sha256"],
            "preprocessing_sha256": snapshot["preprocessing_sha256"],
            "target_token_start": ref.get("token_start"),
            "target_token_end": ref.get("token_end"),
        }
        task_support_receipts = []
        oracle_eligible_keys = [
            key for key in demand_keys
            if (key in demand_by_key
                and isinstance(demand_by_key[key].get("failure_signature"), dict)
                and str(demand_by_key[key]["failure_signature"].get("language", "")).casefold() == "python")
        ]
        if oracle_eligible_keys:
            training_text = getattr(store, "training_text", None)
            if not callable(training_text):
                raise TypeError("governed store must provide live source text for the registered program oracle")
            live_metadata, source_text = training_text(
                snapshot.get("snapshot_id"), record_id,
                current_snapshot_id=current_snapshot_id,
            )
            if (not isinstance(source_text, str)
                    or live_metadata.get("content_sha256") != record.get("content_sha256")):
                raise PermissionError("live source text is detached from the frozen candidate content identity")
            char_start = ref.get("source_char_start")
            char_end = ref.get("source_char_end")
            if (isinstance(char_start, bool) or not isinstance(char_start, int) or char_start < 0
                    or isinstance(char_end, bool) or not isinstance(char_end, int)
                    or char_end <= char_start or char_end > len(source_text)):
                raise PermissionError("live evidence window lacks valid source character boundaries")
            for demand_key in oracle_eligible_keys:
                signature = demand_by_key[demand_key]["failure_signature"]
                function_name = signature.get("api")
                if not isinstance(function_name, str):
                    continue
                try:
                    receipt = evaluate_python_window_task_support(
                        source_text,
                        source_char_start=char_start,
                        source_char_end=char_end,
                        function_name=function_name,
                        demand_key=demand_key,
                        record_id=record_id,
                        upstream_revision=str(record.get("upstream_revision") or "unknown"),
                        content_sha256=record["content_sha256"],
                        tokenizer_sha256=snapshot["tokenizer_sha256"],
                        preprocessing_sha256=snapshot["preprocessing_sha256"],
                        window_id=window_id,
                        target_signature_sha256=hashlib.sha256(_canonical(target_identity)).hexdigest(),
                    )
                except ValueError:
                    continue
                if verify_python_window_task_support_receipt(
                    receipt,
                    demand_key=demand_key,
                    record_id=record_id,
                    window_id=window_id,
                    source_char_start=char_start,
                    source_char_end=char_end,
                    target_signature_sha256=hashlib.sha256(_canonical(target_identity)).hexdigest(),
                ):
                    task_support_receipts.append(receipt)
                    oracle_source_text_by_window[window_id] = source_text
        candidate_windows.append({
            "window_id": window_id,
            "record_id": record_id,
            "dataset_id": record["dataset_id"],
            "source_family": record.get("source_family") or record["dataset_id"],
            "upstream_revision": str(record.get("upstream_revision") or "unknown"),
            "split": "train",
            "authorization_state": "eligible_train",
            "unique_target_tokens": target_count,
            "target_signature_sha256": hashlib.sha256(_canonical(target_identity)).hexdigest(),
            "content_sha256": record["content_sha256"],
            "tokenizer_sha256": snapshot["tokenizer_sha256"],
            "preprocessing_sha256": snapshot["preprocessing_sha256"],
            "target_token_start": ref.get("token_start"),
            "target_token_end": ref.get("token_end"),
            "source_char_start": ref.get("source_char_start"),
            "source_char_end": ref.get("source_char_end"),
            "supporting_demand_keys": demand_keys,
            "task_support": "unverified",
            "task_support_receipts": task_support_receipts,
            "api_version": record.get("api_version"),
            "scan_scope_sha256": scan_receipt.get("scan_scope_sha256"),
            "selection_score": candidate.get("priority_score"),
        })
    if generation_fn() != binding.get("store_generation"):
        raise PermissionError("governance store changed while verifying candidate task support")
    if {row["record_id"] for row in candidate_windows} != set(selected_ids):
        raise PermissionError("live window inventory does not represent every selected source record")
    bounded_scan = dict(scan_receipt)
    # A complete snapshot can close the entire retrieved candidate inventory;
    # a bounded subset cannot support a negative supply conclusion.
    bounded_scan["candidate_window_inventory_complete"] = False
    if candidate_inventory_complete and {row["record_id"] for row in candidate_windows} == set(selected_ids):
        bounded_scan["candidate_window_inventory_complete"] = True
    cards = build_demand_supply_cards(
        training_need_plan,
        scan_receipt=bounded_scan,
        candidate_windows=candidate_windows,
        minimum_unique_tokens=minimum_unique_tokens,
        minimum_independent_records=minimum_independent_records,
        minimum_source_families=minimum_source_families,
        oracle_source_text_by_window=oracle_source_text_by_window,
        teaching_selection_evidence=teaching_selection_evidence,
    )
    payload = {key: value for key, value in cards.items() if key != "report_sha256"}
    payload["snapshot_binding_sha256"] = binding.get("binding_sha256")
    payload["retrieval_report_sha256"] = claimed_report_hash
    payload["snapshot_record_count"] = len(record_rows)
    payload["live_window_count"] = len(candidate_windows)
    payload["retrieved_candidate_count"] = retrieval_report.get("candidate_count")
    payload["selected_window_inventory_is_complete"] = bounded_scan["candidate_window_inventory_complete"]
    payload["source_payload_exported"] = False
    return {**payload, "report_sha256": hashlib.sha256(_canonical(payload)).hexdigest()}
