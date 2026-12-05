"""Deterministic token-cost-aware selection of complete teaching bundles."""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import hashlib
import json
import math
import re
from typing import Any


_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/+-]{0,127}\Z")
_ROLES = {"definition", "usage", "api", "example", "prerequisite"}


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _validate_count(value: Any, field: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{field} must be an integer at least {minimum}")
    return value


def _bundle_windows(
    bundle: dict[str, Any], windows: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool, list[str], list[str], bool]:
    if not isinstance(bundle, dict) or set(bundle) != {"bundle_id", "components", "required_roles"}:
        raise ValueError("teaching bundle requires bundle_id, components, and required_roles")
    bundle_id = bundle["bundle_id"]
    if not isinstance(bundle_id, str) or _ID.fullmatch(bundle_id) is None:
        raise ValueError("bundle_id must be a stable identifier")
    components = bundle["components"]
    required_roles = bundle["required_roles"]
    if not isinstance(components, list) or not components or len(components) > 32:
        raise ValueError("teaching bundle must contain 1..32 components")
    if (not isinstance(required_roles, list) or not required_roles
            or any(role not in _ROLES for role in required_roles)
            or len(required_roles) != len(set(required_roles))):
        raise ValueError("required_roles must be a unique nonempty set of known component roles")
    seen_windows: set[str] = set()
    roles: set[str] = set()
    missing_windows: set[str] = set()
    resolved = []
    for component in components:
        if not isinstance(component, dict) or set(component) != {"window_id", "role"}:
            raise ValueError("bundle components must contain only window_id and role")
        window_id = component["window_id"]
        role = component["role"]
        if (not isinstance(window_id, str) or not window_id or window_id in seen_windows or role not in _ROLES):
            raise ValueError("bundle references a malformed/duplicate window or unknown role")
        seen_windows.add(window_id)
        roles.add(role)
        if window_id not in windows:
            missing_windows.add(window_id)
            continue
        resolved.append(windows[window_id])
    missing_roles = sorted(set(required_roles) - roles)
    source_versions = {
        (row.get("source_family"), row.get("source_revision"), row.get("api_version"))
        for row in resolved
    }
    incompatible_source_versions = (
        len(source_versions) > 1 or any(None in identity for identity in source_versions)
    )
    complete = not missing_roles and not missing_windows and not incompatible_source_versions
    return resolved, complete, missing_roles, sorted(missing_windows), incompatible_source_versions


def _feasible(
    bundle_rows: list[tuple[dict[str, Any], list[dict[str, Any]]]],
    *,
    token_budget: int,
    max_records: int,
    source_family_cap: float,
    max_windows_per_record: int,
) -> tuple[bool, int]:
    reasons, cost = _feasibility_reasons(
        bundle_rows, token_budget=token_budget, max_records=max_records,
        source_family_cap=source_family_cap, max_windows_per_record=max_windows_per_record,
    )
    return not reasons, cost


def _feasibility_reasons(
    bundle_rows: list[tuple[dict[str, Any], list[dict[str, Any]]]],
    *,
    token_budget: int,
    max_records: int,
    source_family_cap: float,
    max_windows_per_record: int,
) -> tuple[list[str], int]:
    unique_windows = {row["window_id"]: row for _bundle, rows in bundle_rows for row in rows}
    cost = sum(row["target_tokens"] for row in unique_windows.values())
    reasons = []
    if cost > token_budget:
        reasons.append("target_token_budget_exceeded")
    if len({row["record_id"] for row in unique_windows.values()}) > max_records:
        reasons.append("record_limit_exceeded")
    records = Counter(row["record_id"] for row in unique_windows.values())
    if any(count > max_windows_per_record for count in records.values()):
        reasons.append("window_per_record_limit_exceeded")
    families = Counter()
    for row in unique_windows.values():
        families[row["source_family"]] += row["target_tokens"]
    if any(tokens / token_budget > source_family_cap + 1e-12 for tokens in families.values()):
        reasons.append("source_family_cap_exceeded")
    duplicates = [row.get("near_duplicate_group") for row in unique_windows.values()
                  if row.get("near_duplicate_group") is not None]
    if len(duplicates) != len(set(duplicates)):
        reasons.append("near_duplicate_conflict")
    return reasons, cost


def select_budgeted_teaching_bundles(
    windows: list[dict[str, Any]],
    bundles: list[dict[str, Any]],
    *,
    demand_weights: dict[str, float],
    demand_alias_to_cluster: dict[str, str],
    token_budget: int,
    max_records: int,
    source_family_cap: float = 0.5,
    max_windows_per_record: int = 4,
    exact_oracle_limit: int = 18,
) -> dict[str, Any]:
    """Greedily maximize verified task-support coverage per target token.

    Retrieval-association-only links are reported separately and contribute zero
    verified task support. Small inputs receive an exhaustive oracle comparison;
    the greedy strategy is never labeled globally optimal.
    """
    _validate_count(token_budget, "token_budget")
    _validate_count(max_records, "max_records")
    _validate_count(max_windows_per_record, "max_windows_per_record")
    _validate_count(exact_oracle_limit, "exact_oracle_limit")
    if (isinstance(source_family_cap, bool) or not isinstance(source_family_cap, (int, float))
            or not math.isfinite(float(source_family_cap)) or not 0 < source_family_cap <= 1):
        raise ValueError("source_family_cap must be finite and in (0,1]")
    if not isinstance(windows, list) or not windows or len(windows) > 4096:
        raise ValueError("window inventory must contain 1..4096 rows")
    if not isinstance(bundles, list) or not bundles or len(bundles) > 4096:
        raise ValueError("bundle inventory must contain 1..4096 rows")
    resolved_windows: dict[str, dict[str, Any]] = {}
    for row in windows:
        if not isinstance(row, dict):
            raise ValueError("window inventory row must be an object")
        window_id = row.get("window_id")
        record_id = row.get("record_id")
        tokens = row.get("target_tokens")
        family = row.get("source_family")
        revision = row.get("source_revision")
        api_version = row.get("api_version")
        if (not isinstance(window_id, str) or _ID.fullmatch(window_id) is None or window_id in resolved_windows
                or not isinstance(record_id, str) or not record_id
                or not isinstance(family, str) or not family
                or not isinstance(revision, str) or not revision
                or not isinstance(api_version, str) or not api_version):
            raise ValueError("window identity requires unique ID, record, family, revision and API version")
        _validate_count(tokens, "target_tokens")
        associations = row.get("demand_support", [])
        verified = row.get("task_support_verified", [])
        if (not isinstance(associations, list) or not isinstance(verified, list)
                or any(not isinstance(key, str) or not key for key in (*associations, *verified))
                or len(associations) != len(set(associations))
                or len(verified) != len(set(verified))):
            raise ValueError("demand support must use explicit string IDs")
        if not set(verified) <= set(associations):
            raise ValueError("verified task support must be a subset of retrieved demand associations")
        duplicate_group = row.get("near_duplicate_group")
        if duplicate_group is not None and (not isinstance(duplicate_group, str) or not duplicate_group):
            raise ValueError("near_duplicate_group must be a nonempty stable ID when present")
        score = row.get("utility_proxy")
        if score is not None and (isinstance(score, bool) or not isinstance(score, (int, float))
                                  or not math.isfinite(float(score))):
            raise ValueError("utility_proxy must be finite when present")
        resolved_windows[window_id] = {**row, "window_id": window_id, "record_id": record_id,
                                       "target_tokens": tokens, "source_family": family}
    if not isinstance(demand_weights, dict) or not demand_weights:
        raise ValueError("demand_weights must be a nonempty mapping")
    if any(not isinstance(key, str) or not key or isinstance(value, bool)
           or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value <= 0
           for key, value in demand_weights.items()):
        raise ValueError("demand weights require positive finite values and stable IDs")
    if not isinstance(demand_alias_to_cluster, dict):
        raise ValueError("demand_alias_to_cluster must be an explicit mapping")
    if not set(demand_alias_to_cluster) <= set(demand_weights):
        raise ValueError("demand alias mapping contains unregistered demand IDs")
    cluster_for = {}
    for demand_id in demand_weights:
        cluster = demand_alias_to_cluster.get(demand_id, demand_id)
        if not isinstance(cluster, str) or not cluster:
            raise ValueError("demand alias mapping must resolve to a stable cluster")
        cluster_for[demand_id] = cluster
    clusters: dict[str, float] = {}
    for demand_id, weight in demand_weights.items():
        cluster = cluster_for[demand_id]
        clusters[cluster] = max(clusters.get(cluster, 0.0), float(weight))

    resolved_bundles: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    incomplete_bundle_ids: list[str] = []
    incomplete_bundle_diagnostics: list[dict[str, Any]] = []
    seen_bundles: set[str] = set()
    for bundle in bundles:
        rows, complete, missing_roles, missing_windows, incompatible_source_versions = _bundle_windows(
            bundle, resolved_windows,
        )
        if bundle["bundle_id"] in seen_bundles:
            raise ValueError("bundle IDs must be unique")
        seen_bundles.add(bundle["bundle_id"])
        if complete:
            resolved_bundles.append((bundle, rows))
        else:
            incomplete_bundle_ids.append(bundle["bundle_id"])
            present_roles = {item["role"] for item in bundle["components"]}
            reasons = []
            if missing_roles:
                reasons.append("required_roles_missing")
            if missing_windows:
                reasons.append("referenced_windows_unavailable")
            if incompatible_source_versions:
                reasons.append("source_revision_or_api_version_mismatch")
            incomplete_bundle_diagnostics.append({
                "bundle_id": bundle["bundle_id"],
                "status": "incomplete_bundle",
                "reasons": reasons,
                "missing_roles": missing_roles,
                "missing_window_ids": missing_windows,
                "source_version_consistent": not incompatible_source_versions,
                "present_roles": sorted(present_roles),
                "next_action": ("retrieve_or_authorize_missing_windows_or_roles"
                                if missing_roles or missing_windows
                                else "separate_incompatible_source_or_version_components"),
            })

    def support_clusters(rows: list[dict[str, Any]]) -> set[str]:
        supported = {key for row in rows for key in row["task_support_verified"]}
        return {cluster_for[key] for key in supported if key in cluster_for}

    remaining = list(resolved_bundles)
    selected: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    selected_coverage: set[str] = set()
    while remaining:
        options = []
        for bundle_row in remaining:
            feasible, cost = _feasible(
                [*selected, bundle_row], token_budget=token_budget, max_records=max_records,
                source_family_cap=float(source_family_cap), max_windows_per_record=max_windows_per_record,
            )
            if not feasible:
                continue
            bundle, rows = bundle_row
            gain_clusters = support_clusters(rows) - selected_coverage
            gain = math.fsum(clusters[key] for key in sorted(gain_clusters))
            proxy = math.fsum(float(row.get("utility_proxy") or 0.0) for row in rows)
            options.append((-(gain / max(cost, 1)), -gain, -proxy, bundle["bundle_id"], bundle_row))
        if not options:
            break
        chosen = min(options)[-1]
        if -min(options)[0] <= 0:
            break
        selected.append(chosen)
        selected_coverage.update(support_clusters(chosen[1]))
        remaining.remove(chosen)

    selected_union = {row["window_id"]: row for _bundle, rows in selected for row in rows}
    selected_cost = sum(row["target_tokens"] for row in selected_union.values())
    retrieval_associations = {
        cluster_for[key]
        for row in selected_union.values() for key in row["demand_support"] if key in cluster_for
    }
    selected_bundle_ids = [bundle["bundle_id"] for bundle, _rows in selected]
    selected_ids = set(selected_bundle_ids)
    bundle_diagnostics = list(incomplete_bundle_diagnostics)
    for bundle, rows in resolved_bundles:
        if bundle["bundle_id"] in selected_ids:
            bundle_diagnostics.append({"bundle_id": bundle["bundle_id"], "status": "selected",
                                       "missing_roles": [], "blocking_constraints": []})
            continue
        reasons, _cost = _feasibility_reasons(
            [*selected, (bundle, rows)], token_budget=token_budget, max_records=max_records,
            source_family_cap=float(source_family_cap), max_windows_per_record=max_windows_per_record,
        )
        cluster_gain = support_clusters(rows) - selected_coverage
        if reasons:
            status = "blocked_by_selection_constraints"
        elif not cluster_gain:
            status = "no_new_verified_demand_coverage"
        else:
            status = "not_selected_lower_marginal_coverage_per_token"
        bundle_diagnostics.append({"bundle_id": bundle["bundle_id"], "status": status,
                                   "missing_roles": [], "blocking_constraints": reasons,
                                   "marginal_verified_support_clusters": sorted(cluster_gain)})
    observed_clusters = {
        cluster_for[key]
        for row in resolved_windows.values() for key in row["demand_support"] if key in cluster_for
    }
    verified_clusters = {
        cluster_for[key]
        for row in resolved_windows.values() for key in row["task_support_verified"] if key in cluster_for
    }
    demand_supply_gaps = []
    for cluster in sorted(set(clusters) - selected_coverage):
        has_retrieval = cluster in observed_clusters
        has_verified = cluster in verified_clusters
        demand_supply_gaps.append({
            "demand_cluster": cluster,
            "status": ("retrieval_only_needs_independent_task_support" if has_retrieval and not has_verified
                       else "verified_support_needs_complete_budgeted_bundle" if has_verified
                       else "no_retrieved_window_for_demand"),
            "next_action": ("run_an_independent_task_support_check" if has_retrieval and not has_verified
                            else "complete_required_teaching_roles" if has_verified
                            else "retrieve_or_authorize_demand_supporting_windows"),
        })
    oracle = None
    if len(resolved_bundles) <= exact_oracle_limit:
        best = (0.0, 0, ())
        for count in range(1, len(resolved_bundles) + 1):
            for indices in combinations(range(len(resolved_bundles)), count):
                subset = [resolved_bundles[index] for index in indices]
                feasible, cost = _feasible(
                    subset, token_budget=token_budget, max_records=max_records,
                    source_family_cap=float(source_family_cap), max_windows_per_record=max_windows_per_record,
                )
                if not feasible:
                    continue
                covered = set().union(*(support_clusters(rows) for _bundle, rows in subset))
                score = math.fsum(clusters[key] for key in sorted(covered))
                candidate = (score, -cost, tuple(-index for index in indices))
                if candidate > best:
                    best = candidate
        oracle = {"status": "exact_small_instance_oracle", "verified_task_support_weight": best[0],
                  "negative_target_token_cost": best[1]}
    payload = {
        "schema_version": "newera-budgeted-teaching-selection-v2",
        "selection_policy": "verified_demand_coverage_per_target_token_greedy_v1",
        "optimality_claim": "greedy_feasible; exact oracle only for bounded small instances",
        "token_budget": token_budget,
        "selected_target_tokens": selected_cost,
        "max_records": max_records,
        "source_family_cap": float(source_family_cap),
        "max_windows_per_record": max_windows_per_record,
        "exact_oracle_limit": exact_oracle_limit,
        "selected_bundle_ids": selected_bundle_ids,
        "selection_status": "selected_complete_teaching_set" if selected else "no_feasible_complete_teaching_set",
        "selected_window_ids": sorted(selected_union),
        "verified_task_support_clusters": sorted(selected_coverage),
        "retrieval_association_only_clusters": sorted(retrieval_associations - selected_coverage),
        "complete_bundle_count": len(selected),
        "incomplete_bundle_count": len(incomplete_bundle_ids),
        "incomplete_bundle_ids": sorted(incomplete_bundle_ids),
        "bundle_diagnostics": sorted(bundle_diagnostics, key=lambda item: item["bundle_id"]),
        "demand_supply_gaps": demand_supply_gaps,
        "candidate_window_inventory_sha256": _digest([
            {key: row.get(key) for key in (
                "window_id", "record_id", "source_family", "source_revision", "api_version",
                "target_tokens", "demand_support", "task_support_verified", "utility_proxy",
                "near_duplicate_group",
            )}
            for row in sorted(resolved_windows.values(), key=lambda item: item["window_id"])
        ]),
        "teaching_bundle_inventory_sha256": _digest([
            {"bundle_id": row["bundle_id"],
             "components": sorted(row["components"], key=lambda item: (item["window_id"], item["role"])),
             "required_roles": sorted(row["required_roles"])}
            for row in sorted(bundles, key=lambda item: item["bundle_id"])
        ]),
        "demand_registry_sha256": _digest({
            "weights": demand_weights, "aliases": demand_alias_to_cluster,
        }),
        "selection_config_sha256": _digest({
            "token_budget": token_budget, "max_records": max_records,
            "source_family_cap": float(source_family_cap),
            "max_windows_per_record": max_windows_per_record,
            "exact_oracle_limit": exact_oracle_limit,
        }),
        "oracle": oracle,
    }
    return {**payload, "selection_sha256": hashlib.sha256(_canonical(payload)).hexdigest()}


def verify_budgeted_teaching_selection(
    selection: dict[str, Any],
    windows: list[dict[str, Any]],
    bundles: list[dict[str, Any]],
    *,
    demand_weights: dict[str, float],
    demand_alias_to_cluster: dict[str, str],
) -> bool:
    """Replay a selection against its exact candidate, bundle, and demand inputs."""
    if not isinstance(selection, dict):
        return False
    try:
        expected = select_budgeted_teaching_bundles(
            windows,
            bundles,
            demand_weights=demand_weights,
            demand_alias_to_cluster=demand_alias_to_cluster,
            token_budget=selection["token_budget"],
            max_records=selection["max_records"],
            source_family_cap=selection["source_family_cap"],
            max_windows_per_record=selection["max_windows_per_record"],
            exact_oracle_limit=selection["exact_oracle_limit"],
        )
    except (KeyError, TypeError, ValueError):
        return False
    return expected == selection
