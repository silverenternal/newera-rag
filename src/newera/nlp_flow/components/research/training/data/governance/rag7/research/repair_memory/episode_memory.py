"""Compile synthetic, outcome-bound repair episodes into fail-closed proposals.

This v1 implementation handles metadata only. It does not load source content,
read real RAG5 receipts, authorize data, or execute a training action.
"""
from __future__ import annotations

import hashlib
import json
import math
import copy
import sqlite3
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "rag7-repair-episode-memory-v1"


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _is_sha256(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def _canonical_string_list(value: Any, *, allow_empty: bool = False) -> bool:
    return (isinstance(value, list) and (allow_empty or bool(value))
            and all(isinstance(item, str) and item for item in value)
            and value == sorted(set(value)))


def _unique_string_sequence(value: Any) -> bool:
    return (isinstance(value, list) and bool(value)
            and all(isinstance(item, str) and item for item in value)
            and len(value) == len(set(value)))


def _contains_raw_text_field(value: Any) -> bool:
    if isinstance(value, dict):
        if any(key in {"content", "text", "body", "source_text", "raw_source", "payload"} for key in value):
            return True
        return any(_contains_raw_text_field(child) for child in value.values())
    if isinstance(value, list):
        return any(_contains_raw_text_field(child) for child in value)
    return False


def _valid_effect(effect: Any) -> bool:
    if not isinstance(effect, dict) or set(effect) != {"lcb", "mean", "ucb"}:
        return False
    values = [effect[key] for key in ("lcb", "mean", "ucb")]
    return (all(isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value) and -1 <= value <= 1 for value in values)
            and effect["lcb"] <= effect["mean"] <= effect["ucb"])


def _context_matches(context: dict[str, Any], state: dict[str, Any]) -> bool:
    return isinstance(context, dict) and isinstance(state, dict) and all(context.get(key) == state.get(key)
               for key in ("task_family", "model_family", "graph_version"))


def _episode_rejection(episode: Any, state: dict[str, Any]) -> str | None:
    if not isinstance(episode, dict):
        return "episode_not_object"
    if episode.get("evidence_class") != "synthetic_oracle_fixture":
        return "evidence_not_admitted_by_fixture_protocol"
    if episode.get("design") != "oracle_randomized" or episode.get("oracle_status") != "known_truth":
        return "episode_not_randomized_oracle_evidence"
    if episode.get("train_split") != "train" or episode.get("evaluation_split") != "validation":
        return "episode_split_not_train_to_validation"
    if not _context_matches(episode.get("context", {}), state):
        return "context_out_of_support"
    sources = episode.get("source_families")
    allowed = state.get("currently_authorized_source_families")
    if (not _canonical_string_list(sources) or not _canonical_string_list(allowed, allow_empty=True)
            or not set(sources) <= set(allowed)):
        return "source_not_currently_authorized"
    receipts = episode.get("synthetic_receipt_ids")
    if (not isinstance(receipts, list) or not receipts
            or any(not isinstance(item, str) or not item.startswith("synthetic://") for item in receipts)
            or len(set(receipts)) != len(receipts)):
        return "receipt_binding_missing"
    if (not isinstance(episode.get("checkpoint_lineage"), dict)
            or not _is_sha256(episode.get("checkpoint_lineage_sha256"))
            or digest(episode["checkpoint_lineage"]) != episode["checkpoint_lineage_sha256"]):
        return "checkpoint_lineage_binding_invalid"
    if (not isinstance(episode.get("pre_post_metrics"), dict)
            or not _is_sha256(episode.get("pre_post_metrics_sha256"))
            or digest(episode["pre_post_metrics"]) != episode["pre_post_metrics_sha256"]):
        return "metric_binding_invalid"
    if isinstance(episode.get("training_tokens_upper"), bool) or not isinstance(
            episode.get("training_tokens_upper"), int) or episode["training_tokens_upper"] <= 0:
        return "episode_cost_invalid"
    steps = episode.get("action_dag")
    if not isinstance(steps, list) or not steps:
        return "action_dag_missing"
    seen: set[str] = set()
    for step in steps:
        if (not isinstance(step, dict) or not isinstance(step.get("step_id"), str)
                or not step["step_id"] or step["step_id"] in seen
                or not isinstance(step.get("depends_on"), list)
                or any(not isinstance(dep, str) or dep not in seen for dep in step["depends_on"])
                or not isinstance(step.get("action"), str) or not step["action"]
                or isinstance(step.get("token_upper_bound"), bool)
                or not isinstance(step.get("token_upper_bound"), int)
                or step["token_upper_bound"] < 0):
            return "action_dag_invalid_or_not_topological"
        seen.add(step["step_id"])
    if sum(step["token_upper_bound"] for step in steps) != episode["training_tokens_upper"]:
        return "episode_action_cost_mismatch"
    outcomes = episode.get("effects")
    if not isinstance(outcomes, dict) or not outcomes or any(not _valid_effect(item) for item in outcomes.values()):
        return "episode_effects_invalid"
    return None


def _trial_rejection(trial: Any, state: dict[str, Any], request: dict[str, Any],
                     eligible_ids: set[str], episodes_by_id: dict[str, dict[str, Any]]) -> str | None:
    if not isinstance(trial, dict):
        return "trial_not_object"
    if trial.get("evidence_class") != "synthetic_oracle_fixture":
        return "trial_evidence_not_admitted_by_fixture_protocol"
    if trial.get("design") != "oracle_factorial" or trial.get("oracle_status") != "known_truth":
        return "trial_not_joint_factorial_oracle_evidence"
    episode_ids = trial.get("episode_ids")
    order = trial.get("execution_order")
    if (not isinstance(episode_ids, list) or len(episode_ids) < 2
            or not _canonical_string_list(episode_ids)
            or not _unique_string_sequence(order)
            or sorted(order) != episode_ids
            or not set(episode_ids) <= eligible_ids):
        return "joint_episode_set_ineligible_or_malformed"
    if not _context_matches(trial.get("context", {}), state):
        return "joint_trial_context_out_of_support"
    expected_sources = sorted({source for item in episode_ids
                               for source in episodes_by_id[item]["source_families"]})
    if trial.get("source_families") != expected_sources:
        return "joint_trial_source_scope_mismatch"
    if trial.get("evaluation_split") != "validation" or trial.get("train_split") != "train":
        return "joint_trial_split_invalid"
    receipts = trial.get("synthetic_receipt_ids")
    if (not isinstance(receipts, list) or not receipts
            or any(not isinstance(item, str) or not item.startswith("synthetic://") for item in receipts)
            or len(set(receipts)) != len(receipts)):
        return "joint_trial_receipts_missing"
    if (not isinstance(trial.get("joint_lineage"), dict)
            or not _is_sha256(trial.get("joint_lineage_sha256"))
            or digest(trial["joint_lineage"]) != trial["joint_lineage_sha256"]):
        return "joint_trial_lineage_invalid"
    expected_cost = sum(episodes_by_id[item]["training_tokens_upper"] for item in episode_ids)
    if trial.get("training_tokens_upper") != expected_cost:
        return "joint_trial_cost_mismatch"
    outcomes = trial.get("effects")
    if not isinstance(outcomes, dict) or any(not _valid_effect(item) for item in outcomes.values()):
        return "joint_trial_effects_invalid"
    target = request.get("target_capability")
    if target not in outcomes:
        return "joint_trial_target_outcome_missing"
    for capability, floor in request.get("protected_lower_bounds", {}).items():
        if capability not in outcomes:
            return "joint_trial_protected_outcome_missing"
        if outcomes[capability]["lcb"] < floor:
            return "protected_capability_floor_failed"
    if outcomes[target]["lcb"] < request.get("minimum_target_lcb"):
        return "target_lower_bound_below_requirement"
    if trial["training_tokens_upper"] > request.get("max_training_tokens", -1):
        return "joint_trial_exceeds_training_budget"
    return None


def _build_action_dag(trial: dict[str, Any], episodes_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    previous_terminals: list[str] = []
    for episode_id in trial["execution_order"]:
        episode = episodes_by_id[episode_id]
        steps = episode["action_dag"]
        local_to_global = {step["step_id"]: f"{episode_id}::{step['step_id']}" for step in steps}
        depended = {dependency for step in steps for dependency in step["depends_on"]}
        roots = [step for step in steps if not step["depends_on"]]
        terminals = [step for step in steps if step["step_id"] not in depended]
        for step in steps:
            dependencies = [local_to_global[item] for item in step["depends_on"]]
            if step in roots:
                dependencies.extend(previous_terminals)
            result.append({
                "action_id": local_to_global[step["step_id"]],
                "depends_on": sorted(set(dependencies)),
                "action": step["action"],
                "source_families": episode["source_families"],
                "token_upper_bound": step["token_upper_bound"],
                "episode_sha256": digest(episode),
                "execution": "proposal_only_rag5_revalidation_required",
            })
        previous_terminals = [local_to_global[step["step_id"]] for step in terminals]
    return result


def compile_repair_plan(catalog: dict[str, Any], query: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    """Retrieve only context-compatible episodes and compile a proposal from joint evidence."""
    if protocol.get("schema_version") != SCHEMA_VERSION or catalog.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported repair episode schema")
    state = query["state"]
    request = query["request"]
    episodes = catalog.get("episodes", [])
    trials = catalog.get("joint_trials", [])
    by_id = {episode["episode_id"]: episode for episode in episodes if isinstance(episode, dict)
             and isinstance(episode.get("episode_id"), str)}
    if len(by_id) != len(episodes):
        raise ValueError("episode IDs must be unique strings")
    rejected: dict[str, str] = {}
    eligible: list[dict[str, Any]] = []
    decision = "request_new_eligible_evidence"
    reason = "no_context_compatible_episode"
    accepted_trial: dict[str, Any] | None = None

    if state.get("evaluation_split") == "final":
        decision, reason = "abstain", "sealed_split_prohibited"
    elif state.get("observed_generation") != state.get("current_generation"):
        decision, reason = "revalidate_governance_snapshot", "governance_generation_stale"
    else:
        visible_episode_ids = set(query.get("visible_episode_ids", by_id))
        for episode in episodes:
            rejection = _episode_rejection(episode, state)
            episode_id = episode.get("episode_id", "<invalid>") if isinstance(episode, dict) else "<invalid>"
            if episode_id not in visible_episode_ids:
                rejection = "episode_not_in_current_evidence_view"
            if rejection is None:
                eligible.append(episode)
            else:
                rejected[episode_id] = rejection
        eligible.sort(key=lambda item: item["episode_id"])
        eligible_ids = {item["episode_id"] for item in eligible}
        if eligible:
            decision, reason = "request_composition_experiment", "no_matching_joint_outcome_evidence"
            available_trials = set(query.get("visible_joint_trial_ids", []))
            trial_rejections: dict[str, str] = {}
            usable_trials: list[dict[str, Any]] = []
            for trial in trials:
                if trial.get("trial_id") not in available_trials:
                    continue
                rejection = _trial_rejection(trial, state, request, eligible_ids, by_id)
                if rejection is None:
                    usable_trials.append(trial)
                else:
                    trial_rejections[trial.get("trial_id", "<invalid>")] = rejection
            if usable_trials:
                accepted_trial = sorted(
                    usable_trials,
                    key=lambda item: (-item["effects"][request["target_capability"]]["lcb"],
                                      item["training_tokens_upper"], item["trial_id"]),
                )[0]
                decision, reason = "propose_governed_repair_dag", "joint_effect_and_scope_constraints_pass"
            elif trial_rejections:
                reason = "no_joint_trial_meets_scope_effect_protection_and_budget"
        elif any(value == "source_not_currently_authorized" for value in rejected.values()):
            decision, reason = "request_authoritative_evidence", "candidate_source_not_currently_authorized"
        elif any(value == "context_out_of_support" for value in rejected.values()):
            decision, reason = "request_new_eligible_evidence", "context_out_of_support"

    if accepted_trial is None:
        selected_ids: list[str] = []
        effect_bounds: dict[str, Any] = {}
        token_upper = 0
        action_dag: list[dict[str, Any]] = []
        selected_trial_id = None
    else:
        selected_ids = list(accepted_trial["execution_order"])
        effect_bounds = accepted_trial["effects"]
        token_upper = accepted_trial["training_tokens_upper"]
        action_dag = _build_action_dag(accepted_trial, by_id)
        selected_trial_id = accepted_trial["trial_id"]

    body = {
        "schema_version": SCHEMA_VERSION,
        "case_id": query["case_id"],
        "state_sha256": digest(state),
        "request_sha256": digest(request),
        "catalog_sha256": digest(catalog),
        "decision": decision,
        "reason": reason,
        "eligible_episode_ids": [item["episode_id"] for item in eligible],
        "rejected_episode_reasons": rejected,
        "selected_trial_id": selected_trial_id,
        "selected_episode_order": selected_ids,
        "joint_effect_bounds": effect_bounds,
        "training_tokens_upper": token_upper,
        "action_dag": action_dag,
        "current_authorized_sources_rechecked_at_compile": sorted(
            state.get("currently_authorized_source_families", [])),
        "execution_authorized": False,
        "model_mutation_allowed": False,
        "qualification": "synthetic_oracle_contract_only_no_real_training_evidence",
    }
    return {**body, "proposal_sha256": digest(body)}


def expected_case_result(plan: dict[str, Any]) -> tuple[str, str]:
    return plan["decision"], plan["reason"]


def bind_proposal_to_mission_state(plan: dict[str, Any], mission_state: dict[str, Any]) -> dict[str, Any]:
    """Bind a repair proposal to the existing mission controller as a compile-only request."""
    if not isinstance(plan, dict) or not isinstance(mission_state, dict):
        raise ValueError("proposal and mission state must be objects")
    body = dict(plan)
    claimed = body.pop("proposal_sha256", None)
    if claimed != digest(body):
        raise PermissionError("repair proposal certificate is invalid")
    if (plan.get("decision") != "propose_governed_repair_dag"
            or plan.get("execution_authorized") is not False
            or plan.get("model_mutation_allowed") is not False
            or not plan.get("action_dag")):
        raise PermissionError("only a verified non-executable repair proposal can enter mission control")
    state = copy.deepcopy(mission_state)
    if (state.get("constraints", {}).get("split") != "train"
            or state.get("constraints", {}).get("final_or_test_accessed") is not False
            or state.get("governance", {}).get("observed_generation")
            != state.get("governance", {}).get("store_generation")
            or state.get("course", {}).get("status") not in {None, "none"}):
        raise PermissionError("mission state is stale, sealed, or already has a course")
    state["course"]["repair_proposal_sha256"] = claimed
    state["course"]["repair_action_dag_sha256"] = digest(plan["action_dag"])
    state["course"]["repair_episode_order"] = list(plan["selected_episode_order"])
    state["course"]["repair_tokens_upper"] = plan["training_tokens_upper"]
    return state


def retrieve_operational_lineage_episodes(
    ledger_path: Path, query: dict[str, Any], *, limit: int = 50,
) -> dict[str, Any]:
    """Retrieve exact-metadata provenance episodes without granting repair-effect eligibility.

    This index is intentionally separate from the causal episode compiler: a historical
    delivery can explain which governed objects and receipts were involved, but cannot
    become evidence of model improvement. Every consumer must revalidate live RAG5 state
    before proposing a new training action.
    """
    allowed = {"dataset_id", "source_family", "record_id", "upstream_revision", "route", "split"}
    if not isinstance(query, dict) or set(query) - allowed:
        raise ValueError("provenance query contains unsupported fields")
    if not any(key in query for key in allowed - {"split"}):
        raise ValueError("provenance queries require at least one exact identity/scope field")
    if query.get("split", "train") != "train":
        raise PermissionError("operational episode retrieval is restricted to the train split")
    if any(not isinstance(value, str) or not value for value in query.values()):
        raise ValueError("provenance query values must be nonempty strings")
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError("provenance result limit must be a positive integer")
    path = ledger_path.resolve(strict=True)
    if ledger_path.is_symlink() or not path.is_file():
        raise PermissionError("episode ledger must be a regular file")
    connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, timeout=30)
    connection.row_factory = sqlite3.Row
    try:
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise PermissionError("operational episode ledger failed SQLite integrity check")
        previous = "0" * 64
        events = connection.execute(
            "SELECT sequence,event_type,episode_id,payload_json,previous_event_sha256,event_sha256 "
            "FROM episode_events ORDER BY sequence",
        ).fetchall()
        for expected_sequence, row in enumerate(events, start=1):
            payload = json.loads(row["payload_json"])
            body = {"sequence": row["sequence"], "event_type": row["event_type"],
                    "episode_id": row["episode_id"], "payload": payload,
                    "previous_event_sha256": row["previous_event_sha256"]}
            if (row["sequence"] != expected_sequence or row["previous_event_sha256"] != previous
                    or digest(body) != row["event_sha256"]):
                raise PermissionError("operational episode event chain is invalid")
            previous = row["event_sha256"]
        rows = connection.execute(
            "SELECT episode_id,episode_sha256,payload_json,effect_eligible "
            "FROM episode_objects ORDER BY episode_id",
        ).fetchall()
        if len(events) != 2 * len(rows):
            raise PermissionError("operational episode ledger has an incomplete or extra event sequence")
    finally:
        connection.close()

    candidates: list[dict[str, Any]] = []
    for row in rows:
        episode = json.loads(row["payload_json"])
        body = {key: value for key, value in episode.items() if key not in {"episode_id", "episode_sha256"}}
        if (row["effect_eligible"] != 0 or episode.get("episode_type") != "lineage_only_training_execution"
                or episode.get("evidence_class") != "verified_real_rag5_delivery"
                or episode.get("episode_id") != "urn:newera:rag7:operational-episode:" + digest(body)
                or episode.get("episode_sha256") != digest(body) or row["episode_sha256"] != digest(body)
                or _contains_raw_text_field(episode)
                or episode.get("source_scope", {}).get("split") != "train"
                or episode.get("effect_qualification", {}).get("eligible_for_repair_effect_retrieval") is not False):
            raise PermissionError("operational episode is malformed or improperly effect-qualified")
        pair = [event for event in events if event["episode_id"] == row["episode_id"]]
        expected_denials = episode["effect_qualification"].get("rejection_reasons")
        if (len(pair) != 2 or pair[0]["event_type"] != "episode_ingested"
                or pair[1]["event_type"] != "effect_qualification_denied"
                or any(event["episode_id"] != episode["episode_id"] for event in pair)
                or json.loads(pair[0]["payload_json"]) != {
                    "episode_sha256": episode["episode_sha256"],
                    "admitted_for_provenance_retrieval": True,
                }
                or json.loads(pair[1]["payload_json"]) != {
                    "rejection_reasons": expected_denials,
                    "eligible_for_repair_effect_retrieval": False,
                }):
            raise PermissionError("operational episode append-only events do not match its qualification")
        scope = episode["source_scope"]
        matches = all({
            "dataset_id": scope.get("dataset_id"),
            "source_family": scope.get("source_family"),
            "record_id": scope.get("record_id"),
            "upstream_revision": scope.get("upstream_revision"),
            "route": episode.get("rag5_lineage", {}).get("route"),
            "split": scope.get("split"),
        }.get(key) == value for key, value in query.items())
        if matches:
            candidates.append(episode)
    candidates = candidates[:limit]
    return {
        "schema_version": "newera-rag7-provenance-retrieval-v1",
        "retrieval_mode": "exact_metadata",
        "query": dict(query),
        "candidate_episode_ids": [episode["episode_id"] for episode in candidates],
        "candidates": candidates,
        "repair_effect_candidate_ids": [],
        "requires_live_rag5_revalidation": bool(candidates),
        "source_payload_returned": False,
    }
