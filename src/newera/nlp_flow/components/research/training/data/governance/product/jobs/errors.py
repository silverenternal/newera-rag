"""Stable, actionable public explanations for supervised job failures."""
from __future__ import annotations

from typing import Any


_UNKNOWN_REASONS = {
    "worker_identity_unavailable",
    "worker_did_not_exit_after_signal",
    "child_exit_with_open_pipes",
    "worker_group_not_confirmed_terminated",
    "gpu_preflight_did_not_exit",
    "supervisor_exception",
}
_GPU_FAULTS = {
    "device_lost", "pcie_link_down", "hip_unavailable", "identity_changed", "monitor_unavailable",
}
_PUBLIC_REASON_CODES = {
    "artifact_storage_exhausted", "worker_identity_unavailable", "worker_did_not_exit_after_signal",
    "child_exit_with_open_pipes", "worker_group_not_confirmed_terminated", "gpu_preflight_did_not_exit",
    "supervisor_exception", "wall_budget_exceeded", "cancelled_by_request", "missing_completion_receipt",
    "nonzero_exit", "signal_exit", "supervisor_interrupted",
}


def public_job_error(state: str, reason: str | None) -> dict[str, Any] | None:
    """Map journal state/reason to a versioned error contract without leaking logs."""
    if state in {"queued", "running", "succeeded"}:
        return None
    if reason == "artifact_storage_exhausted":
        stage = "artifact_storage"
        retryability = "after_space_recovered_and_artifacts_verified"
        next_action_id = "recover_storage_and_verify_partial_artifacts"
        next_action = "先释放或扩展存储空间，再核验部分输出和journal；确认未重复提交后再重试。"
        code = "job_artifact_storage_exhausted"
    elif state == "unknown" or reason in _UNKNOWN_REASONS:
        stage = "outcome_verification"
        retryability = "manual_reconciliation_required"
        next_action_id = "inspect_worker_and_artifacts_before_retry"
        next_action = "先核对worker是否仍在运行，并检查已有输出和journal；结果确认前不要重试。"
        code = "job_outcome_unknown"
    elif isinstance(reason, str) and reason.startswith("gpu_") and reason[4:] in _GPU_FAULTS:
        stage = "device_execution"
        retryability = "after_device_preflight_and_artifact_review"
        next_action_id = "verify_rocm_then_reconcile_partial_artifacts"
        next_action = "确认ROCm设备恢复正常，再核对部分输出；完成核验后提交新作业。"
        code = "gpu_execution_interrupted"
    elif reason == "wall_budget_exceeded":
        stage = "execution"
        retryability = "after_budget_and_partial_artifact_review"
        next_action_id = "review_partial_artifacts_and_wall_budget"
        next_action = "检查部分输出，并为下一次作业登记足够的运行时长后再提交。"
        code = "job_wall_budget_exceeded"
    elif reason == "cancelled_by_request":
        stage = "execution"
        retryability = "after_progress_reconciliation"
        next_action_id = "reconcile_progress_before_resume"
        next_action = "检查已保存进度；仅从已验证的checkpoint或批次游标恢复。"
        code = "job_cancelled"
    elif reason == "missing_completion_receipt":
        stage = "artifact_verification"
        retryability = "manual_reconciliation_required"
        next_action_id = "verify_artifacts_and_receipt"
        next_action = "先核验输出文件与作业receipt，再决定是否重新运行。"
        code = "completion_receipt_missing"
    elif reason in {"nonzero_exit", "signal_exit", "supervisor_interrupted"}:
        stage = "execution"
        retryability = "after_failure_and_partial_artifact_review"
        next_action_id = "review_logs_and_partial_artifacts"
        next_action = "查看受限日志和部分输出；确认不会重复消费后再创建新作业。"
        code = "worker_execution_failed"
    elif state == "interrupted":
        stage = "execution"
        retryability = "manual_reconciliation_required"
        next_action_id = "reconcile_progress_before_resume"
        next_action = "先检查作业进度和输出，再决定从已验证位置恢复。"
        code = "job_interrupted"
    elif state == "failed":
        stage = "execution"
        retryability = "after_failure_review"
        next_action_id = "review_logs_and_correct_input"
        next_action = "查看受限日志并修正输入，再重新提交。"
        code = "job_failed"
    else:
        stage = "outcome_verification"
        retryability = "manual_reconciliation_required"
        next_action_id = "inspect_journal_and_artifacts"
        next_action = "先检查job journal和输出文件，再决定是否重试。"
        code = "job_error_unclassified"
    safe_reason = (reason if isinstance(reason, str)
                   and (reason in _PUBLIC_REASON_CODES
                        or (reason.startswith("gpu_") and reason[4:] in _GPU_FAULTS))
                   else "unclassified")
    return {
        "schema_version": "newera-public-job-error-v1",
        "code": code,
        "stage": stage,
        "reason": safe_reason,
        "retryability": retryability,
        "next_action_id": next_action_id,
        "next_action": next_action,
    }
