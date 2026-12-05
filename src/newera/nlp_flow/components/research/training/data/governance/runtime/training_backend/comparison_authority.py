"""Optimizer authority for one frozen matched-window development comparison."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ...provenance.identity import canonical_json, stable_id
from ...rag7.core.training_demand.selection.matched_windows import ARMS, plan_matched_window_comparison


REQUIRED_COMPARISON_BINDINGS = {
    "comparison_execution", "design", "schedule", "window_bank", "rag_scores", "development_panel",
    "development_suite", "development_windows", "initial_metrics", "cold_replay", "matched_loader_replay",
}
_SLOT_KIND = "governed_hf_comparison_optimizer_slot"


def verify_comparison_execution(
    paths: dict[str, Path], bindings: dict[str, Any], scope: dict[str, Any],
    records: dict[str, Any], root: Path, *, hardware: dict | None, check_hardware: bool,
) -> dict:
    """Bind source, exact budgets, development data, and replay independent of the optimizer."""
    docs = {}
    for name in sorted(REQUIRED_COMPARISON_BINDINGS | {"campaign"}):
        raw = paths[name].read_bytes()
        if hashlib.sha256(raw).hexdigest() != bindings[name]["sha256"]:
            raise PermissionError(f"matched comparison binding changed: {name}")
        docs[name] = json.loads(raw)
    execution, design, schedule = (docs[key] for key in ("comparison_execution", "design", "schedule"))
    expected_bindings = {name: bindings[name]["sha256"]
                         for name in REQUIRED_COMPARISON_BINDINGS - {"comparison_execution"}}
    if (execution.get("schema_version") != "newera-hf-paired-development-execution-v1"
            or execution.get("evidence_sha256") != expected_bindings
            or execution.get("final_data_access") is not False
            or design.get("schema_version") != "newera-governed-hf-development-design-v1"
            or design.get("execution_authorized") is not False
            or design.get("final_data_access") is not False
            or design.get("arms") != list(ARMS)):
        raise PermissionError("optimizer profile is not linked to its frozen development execution")
    database = Path(execution["database_path"])
    if (database.is_absolute() or ".." in database.parts or database.suffix != ".sqlite"
            or not (root / database).resolve(strict=True).is_relative_to((root / ".data").resolve())):
        raise PermissionError("paired optimizer ledger must be the exact registered private database")
    bank = docs["window_bank"]
    if (bank.get("design_sha256") != bindings["design"]["sha256"]
            or any(row.get("record_id") not in records for row in bank["windows"])):
        raise PermissionError("paired comparison window inventory differs from admitted source records")
    expected_schedule = plan_matched_window_comparison(
        bank["windows"], docs["rag_scores"], seeds=design["seeds"], steps=design["updates"],
        windows_per_stratum_per_step=design["windows_per_source_per_update"],
        targets_per_window=design["sequence_length"] - design["context_tokens"],
        context_per_window=design["context_tokens"],
        rag_quality_band_threshold=design.get("rag_quality_band_threshold"),
        rag_supervised_role_minima=design.get("rag_supervised_role_minima"),
        rag_role_target_saturation=design.get("rag_role_target_saturation"),
    )
    if schedule != expected_schedule:
        raise PermissionError("paired comparison schedule cannot be reproduced from its frozen policies")
    updates = sum(len(run["updates"]) for run in schedule["runs"])
    if (scope.get("maximum_updates_total") != updates or execution.get("optimizer_updates_maximum") != updates
            or execution.get("effective_targets_per_run") != schedule["effective_targets_per_run"]
            or updates > 64 or schedule["effective_targets_per_run"] > 100_000
            or any(type(design[key]) is not int or not 1 <= design[key] <= cap for key, cap in (
                ("training_gpu_bytes", 12 * 1024**3), ("maximum_gpu_seconds_per_run", 3600),
                ("maximum_wall_seconds_per_run", 3600),
            ))):
        raise PermissionError("paired comparison exceeds its registered exact compute or exposure budget")
    panel, metrics = docs["development_panel"], docs["initial_metrics"]
    if (panel.get("source_disjoint") is not True or panel.get("final_data_accessed") is not False
            or panel.get("suite_sha256") != bindings["development_suite"]["sha256"]
            or panel.get("windows_sha256") != bindings["development_windows"]["sha256"]
            or metrics.get("split") != "development"
            or metrics.get("evaluation_suite_sha256") != bindings["development_suite"]["sha256"]
            or metrics.get("checkpoint_sha256") != docs["campaign"]["artifacts"]["base_model_tree_sha256"]
            or {row["capability_id"]: row["denominator"] for row in metrics["metrics"]} != panel["denominators"]):
        raise PermissionError("paired comparison lacks independent complete baseline evaluation")
    replay = docs["matched_loader_replay"]
    if (docs["cold_replay"].get("status") != "pass"
            or bindings["cold_replay"]["sha256"] != design.get("delivery_replay_sha256")
            or replay.get("status") != "pass" or replay.get("optimizer_updates") != 0
            or replay.get("verified_updates") != updates
            or replay.get("schedule_sha256") != bindings["schedule"]["sha256"]
            or replay.get("bank_sha256") != bindings["window_bank"]["sha256"]):
        raise PermissionError("paired optimizer plan has no exact training-window replay preflight")
    if check_hardware:
        import torch

        from ..gpu import require_rocm_cuda0

        try:
            device = require_rocm_cuda0(torch, "cuda:0")
            properties = torch.cuda.get_device_properties(device)
            if (not isinstance(hardware, dict) or hardware.get("device_name") != properties.name
                    or hardware.get("rocm_version") != str(torch.version.hip)
                    or hardware.get("total_memory_bytes") != properties.total_memory
                    or design["training_gpu_bytes"] >= properties.total_memory):
                raise PermissionError("paired optimizer scope differs from the registered ROCm hardware")
        except RuntimeError as error:
            raise PermissionError("paired optimizer cannot verify the registered ROCm device") from error
    return {"execution_sha256": bindings["comparison_execution"]["sha256"], "execution": execution,
            "schedule": schedule}


def _registered_update(verified: dict, arm: str, seed: int, step: int) -> dict:
    plan = verified["paired_comparison"]["schedule"]
    run = next((row for row in plan["runs"] if row["arm"] == arm and row["seed"] == seed), None)
    if run is None or type(step) is not int or not 1 <= step <= len(run["updates"]):
        raise PermissionError("update slot is outside the frozen paired comparison")
    return run["updates"][step - 1]


def _ledger_path(store: Any, verified: dict, root: Path) -> None:
    ledger = next(row[2] for row in store.connection.execute("PRAGMA database_list") if row[1] == "main")
    if not ledger or Path(ledger).resolve() != (root / verified["paired_comparison"]["execution"]["database_path"]):
        raise PermissionError("paired optimizer cannot consume its slot from a different SQLite ledger")


def bind_comparison_update(store: Any, verified: dict, root: Path, *, lease: Any,
                           arm: str, seed: int, step: int) -> None:
    """Bind each immutable campaign slot to exactly one compiled read and plan."""
    _ledger_path(store, verified, root)
    update = _registered_update(verified, arm, seed, step)
    if (sorted(row["window_id"] for row in lease.delivery["window_refs"]) != sorted(update["window_ids"])
            or lease.delivery["target_count"] != update["effective_targets"]):
        raise PermissionError("compiled read differs from the registered window allocation")
    execution_sha256 = verified["paired_comparison"]["execution_sha256"]
    slot = {"execution_sha256": execution_sha256, "arm": arm, "seed": seed, "step": step}
    slot_id = stable_id("hf-comparison-update", slot)
    latest = store.rag5.last_receipt(lease.plan["plan_id"], lease.batch_id)
    if latest != lease.read_receipt or latest["state"] != "read":
        raise PermissionError("paired optimizer binding requires a current committed read")
    payload = {**slot, "plan_id": lease.plan["plan_id"], "batch_id": lease.batch_id,
               "delivery_id": lease.delivery["delivery_id"], "read_receipt_id": latest["receipt_id"]}
    with store.connection:
        store.rag5.put_object(slot_id, _SLOT_KIND, payload, {"object:" + payload["plan_id"]:
                              hashlib.sha256(canonical_json(lease.plan)).hexdigest()})


def require_comparison_update(store: Any, verified: dict, root: Path, *, plan: dict) -> None:
    """Recheck the registered slot and exact targets while holding the RAG5 write fence."""
    _ledger_path(store, verified, root)
    slots = store.connection.execute(
        "SELECT object_id,payload_json,payload_sha256 FROM rag5_objects WHERE object_kind=? AND status='current' "
        "AND json_extract(payload_json,'$.plan_id')=?", (_SLOT_KIND, plan["plan_id"]),
    ).fetchall()
    if len(slots) != 1:
        raise PermissionError("paired optimizer read lacks one current campaign slot")
    row = slots[0]
    slot = json.loads(row["payload_json"])
    if (slot["execution_sha256"] != verified["paired_comparison"]["execution_sha256"]
            or hashlib.sha256(canonical_json(slot)).hexdigest() != row["payload_sha256"]):
        raise PermissionError("paired optimizer slot differs from its authorized execution")
    update = _registered_update(verified, slot["arm"], slot["seed"], slot["step"])
    read = store.rag5.last_receipt(plan["plan_id"], slot["batch_id"])
    registered = store.connection.execute(
        "SELECT payload_json,payload_sha256 FROM rag5_objects "
        "WHERE object_id=? AND object_kind='governed_train_delivery' AND status='current'", (slot["delivery_id"],),
    ).fetchone()
    if (registered is None or "object:" + slot["delivery_id"] not in plan["dependencies"]
            or plan["dependencies"]["object:" + slot["delivery_id"]] != registered["payload_sha256"]
            or read is None or read["state"] != "read" or read["receipt_id"] != slot["read_receipt_id"]
            or read["effective_targets"] != update["effective_targets"]):
        raise PermissionError("paired optimizer delivery no longer matches its frozen read")
    delivery = json.loads(registered["payload_json"])
    if (hashlib.sha256(canonical_json(delivery)).hexdigest() != registered["payload_sha256"]
            or sorted(row["window_id"] for row in delivery["window_refs"]) != sorted(update["window_ids"])
            or delivery["target_count"] != update["effective_targets"]):
        raise PermissionError("paired optimizer delivery windows differ from the authorized allocation")
    if slot["step"] > 1:
        parent_slot = stable_id("hf-comparison-update", {key: slot[key] for key in ("execution_sha256", "arm", "seed")}
                                | {"step": slot["step"] - 1})
        parent = store.connection.execute("SELECT payload_json FROM rag5_objects WHERE object_id=? AND status='current'",
                                          (parent_slot,)).fetchone()
        if parent is None:
            raise PermissionError("preceding matched optimizer slot is absent")
        parent_payload = json.loads(parent[0])
        parent_receipt = store.rag5.last_receipt(parent_payload["plan_id"], parent_payload["batch_id"])
        if parent_receipt is None or parent_receipt["state"] != "checkpoint_saved":
            raise PermissionError("preceding matched optimizer checkpoint was not durably saved")
