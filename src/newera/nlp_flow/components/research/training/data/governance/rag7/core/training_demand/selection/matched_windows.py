"""Build fixed-budget data-selection comparisons from one governed window inventory."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import math
import random
from typing import Any

from .....provenance.identity import canonical_json


ARMS = ("stratified_random", "quality_only", "governed_rag")


def _score(value: Any) -> bool:
    return type(value) in {int, float} and math.isfinite(value)


def plan_matched_window_comparison(
    windows: list[dict[str, Any]],
    rag_scores: dict[str, float],
    *,
    seeds: list[int],
    steps: int,
    windows_per_stratum_per_step: int,
    targets_per_window: int,
    context_per_window: int,
    rag_quality_band_threshold: float | None = None,
    rag_supervised_role_minima: dict[str, int] | None = None,
    rag_role_target_saturation: int | None = None,
) -> dict[str, Any]:
    """Match updates, source strata, context and exact supervised tokens across arms.

    Source records are the sampling unit. The random arm first samples
    records uniformly in each stratum and then samples a window within each
    record. Ranked arms sort each record by its best window. Every arm
    exposes a source record at most once per seed. A registered quality band
    makes RAG match the quality control's high-band counts for every source
    and update. Optional supervised-role minima prefer verified target
    examples within those bands and require coverage in every RAG run. An
    optional saturation point makes role preference reflect complete
    supervised AST tokens, up to the given token count per role and window.
    """
    if (not isinstance(windows, list) or not 1 <= len(windows) <= 4096
            or not isinstance(seeds, list) or not 1 <= len(seeds) <= 16
            or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(seeds) != len(set(seeds))
            or any(type(value) is not int or value < 1 for value in
                   (steps, windows_per_stratum_per_step, targets_per_window, context_per_window))):
        raise ValueError("comparison requires bounded windows, unique seeds and positive exact budgets")
    if rag_quality_band_threshold is not None and not _score(rag_quality_band_threshold):
        raise ValueError("RAG quality band threshold must be finite")
    if rag_supervised_role_minima is not None and (
        not isinstance(rag_supervised_role_minima, dict) or not 1 <= len(rag_supervised_role_minima) <= 16
        or any(not isinstance(role, str) or not role or type(minimum) is not int or minimum < 1
               for role, minimum in rag_supervised_role_minima.items())
    ):
        raise ValueError("RAG supervised role coverage requires positive per-role window minima")
    role_minima = rag_supervised_role_minima or {}
    if rag_role_target_saturation is not None and (
        not role_minima or type(rag_role_target_saturation) is not int
        or not 1 <= rag_role_target_saturation <= targets_per_window
    ):
        raise ValueError("RAG target density requires role minima and a saturation in the target window budget")
    by_stratum: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    seen: set[str] = set()
    record_strata = {}
    roles_by_window: dict[str, set[str]] = {}
    role_counts_by_window: dict[str, dict[str, int]] = {}
    records_by_role: dict[str, set[str]] = defaultdict(set)
    for row in windows:
        if not isinstance(row, dict):
            raise ValueError("matched window rows must be objects")
        window, record, stratum = (row.get(key) for key in ("window_id", "record_id", "stratum"))
        if (any(not isinstance(item, str) or not item for item in (window, record, stratum))
                or window in seen or row.get("split") != "train"
                or row.get("target_count") != targets_per_window
                or row.get("context_length") != context_per_window
                or not _score(row.get("quality_score"))
                or record_strata.setdefault(record, stratum) != stratum):
            raise ValueError("matched window is duplicated, out of scope, or differs from the exact cost")
        seen.add(window)
        by_stratum[stratum][record].append(row)
        if role_minima:
            roles = row.get("supervised_roles")
            if (not isinstance(roles, list)
                    or any(not isinstance(role, str) or not role for role in roles)
                    or len(set(roles)) != len(roles)):
                raise ValueError("every comparison window must declare its verified supervised roles")
            roles_by_window[window] = set(roles) & role_minima.keys()
            if rag_role_target_saturation is not None:
                counts = row.get("supervised_role_target_counts")
                if (not isinstance(counts, dict) or counts.keys() != set(roles)
                        or any(type(count) is not int or not 1 <= count <= targets_per_window
                               for count in counts.values())):
                    raise ValueError("RAG target density requires exact per-role supervised token counts")
                role_counts_by_window[window] = counts
            for role in roles_by_window[window]:
                records_by_role[role].add(record)
    if (not isinstance(rag_scores, dict) or rag_scores.keys() != seen
            or any(not _score(value) for value in rag_scores.values())):
        raise ValueError("RAG must score the same complete window inventory used by the controls")
    records_per_stratum = steps * windows_per_stratum_per_step
    if len(by_stratum) < 2 or any(len(records) < records_per_stratum for records in by_stratum.values()):
        raise ValueError("insufficient independent records for the matched source-stratum allocation")
    missing_roles = {role: len(records_by_role[role]) for role, minimum in role_minima.items()
                     if len(records_by_role[role]) < minimum}
    if missing_roles:
        raise ValueError(f"insufficient distinct training records for supervised roles: {missing_roles}")
    role_weights = {role: 1 / len(records_by_role[role]) for role in role_minima}
    def role_weight(window: str, role: str) -> float:
        if rag_role_target_saturation is None:
            return role_weights[role]
        density = min(role_counts_by_window[window][role], rag_role_target_saturation) / rag_role_target_saturation
        return role_weights[role] * density

    role_scores = {window: math.fsum(role_weight(window, role) for role in sorted(roles))
                   for window, roles in roles_by_window.items()}
    strata = sorted(by_stratum)
    step_targets = len(strata) * windows_per_stratum_per_step * targets_per_window
    runs = []
    for seed in seeds:
        run_order = list(ARMS)
        random.Random(seed).shuffle(run_order)
        for arm in run_order:
            selections: dict[str, list[str]] = {}
            for stratum in strata:
                records = by_stratum[stratum]
                rng = random.Random(f"{seed}:{stratum}")
                record_ids = sorted(records)
                rng.shuffle(record_ids)
                if arm == "stratified_random":
                    choices = [
                        rng.choice(sorted(records[record], key=lambda row: row["window_id"]))
                        for record in record_ids[:records_per_stratum]
                    ]
                else:
                    scores = (rag_scores if arm == "governed_rag"
                              else {row["window_id"]: row["quality_score"]
                                    for items in records.values() for row in items})
                    threshold = rag_quality_band_threshold if arm == "governed_rag" else None
                    def priority(row: dict[str, Any]) -> tuple[bool, float, float]:
                        window = row["window_id"]
                        role_score = role_scores.get(window, 0) if arm == "governed_rag" else 0
                        return threshold is None or row["quality_score"] <= threshold, -role_score, -scores[window]

                    choices = [
                        min(records[record], key=lambda row: (*priority(row), row["window_id"]))
                        for record in record_ids
                    ]
                    # Stable score ordering preserves the seeded record order for ties.
                    choices.sort(key=priority)
                    choices = choices[:records_per_stratum]
                selections[stratum] = [row["window_id"] for row in choices]
            updates = []
            for step in range(1, steps + 1):
                start = (step - 1) * windows_per_stratum_per_step
                stop = start + windows_per_stratum_per_step
                ids = [window for stratum in strata for window in selections[stratum][start:stop]]
                updates.append({"step": step, "window_ids": ids, "effective_targets": step_targets})
            if arm == "governed_rag" and role_minima:
                counts = Counter(role for update in updates for window_id in update["window_ids"]
                                 for role in roles_by_window[window_id])
                unmet = {role: counts[role] for role, minimum in role_minima.items() if counts[role] < minimum}
                if unmet:
                    raise ValueError(f"fixed budget and quality bands cannot meet the ranked role minima: {unmet}")
            runs.append({"arm": arm, "seed": seed, "updates": updates})
    canonical_windows = sorted(windows, key=lambda row: row["window_id"])
    body = {
        "schema_version": "newera-matched-stratum-window-comparison-v1",
        "window_inventory_sha256": hashlib.sha256(canonical_json(canonical_windows)).hexdigest(),
        "rag_score_sha256": hashlib.sha256(canonical_json(rag_scores)).hexdigest(),
        "registered_strata": strata, "unique_source_records_per_stratum_per_run": records_per_stratum,
        "targets_per_window": targets_per_window, "context_per_window": context_per_window,
        "windows_per_stratum_per_step": windows_per_stratum_per_step,
        "effective_targets_per_update": step_targets, "effective_targets_per_run": steps * step_targets,
        "runs": runs,
    }
    if rag_quality_band_threshold is not None:
        body["rag_quality_band_threshold"] = rag_quality_band_threshold
    if role_minima:
        body["rag_supervised_role_minima"] = role_minima
    if rag_role_target_saturation is not None:
        body["rag_role_target_saturation"] = rag_role_target_saturation
    return {**body, "schedule_sha256": hashlib.sha256(canonical_json(body)).hexdigest()}
