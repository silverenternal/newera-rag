"""ROCm-only loss contract for standard Hugging Face causal language models."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any

from ..gpu import require_model_on_rocm_cuda0


@dataclass(frozen=True)
class HFCausalBatchResult:
    """A model forward whose native loss matches an independent shifted scorer."""

    outputs: Any
    loss_sum_nats: Any
    native_loss_nats_per_target: Any
    target_count: int


@dataclass(frozen=True)
class HFCheckpointPayload:
    """Serialized post-update state and digests required by the RAG5 fence."""

    checkpoint_bytes: bytes
    model_sha256: str
    optimizer_sha256: str
    rng_sha256: str
    metadata_sha256: str


class UncertainOptimizerUpdateError(RuntimeError):
    """The in-memory update ran, but its durable receipt did not commit."""


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def shifted_causal_nll(logits: Any, labels: Any, attention_mask: Any) -> tuple[Any, int]:
    """Return independent NLL sum and target count for HF causal shifted labels."""
    import torch
    import torch.nn.functional as functional

    if not all(isinstance(value, torch.Tensor) for value in (logits, labels, attention_mask)):
        raise TypeError("logits, labels and attention_mask must be torch tensors")
    if (logits.ndim != 3 or labels.ndim != 2 or labels.shape != attention_mask.shape
            or logits.shape[:2] != labels.shape or labels.shape[1] < 2):
        raise ValueError("causal scorer requires aligned [batch, sequence, vocabulary] logits and [batch, sequence] labels")
    attention = attention_mask.to(dtype=torch.bool)
    if bool(torch.any((labels != -100) & ~attention).item()):
        raise ValueError("padding positions cannot be supervised targets")
    shifted_labels = labels[:, 1:].contiguous()
    predecessor_attention = attention[:, :-1]
    target_attention = attention[:, 1:]
    target_mask = shifted_labels != -100
    if bool(torch.any(target_mask & ~(predecessor_attention & target_attention)).item()):
        raise ValueError("causal targets require both an attended predecessor and an attended target position")
    target_count = int(target_mask.sum().item())
    if target_count < 1:
        raise ValueError("causal batch must contain at least one supervised target token")
    shifted_logits = logits[:, :-1, :].float().contiguous()
    per_token = functional.cross_entropy(
        shifted_logits.view(-1, shifted_logits.shape[-1]),
        shifted_labels.view(-1), reduction="none", ignore_index=-100,
    ).view_as(shifted_labels)
    return (per_token * target_mask).sum(), target_count


def forward_hf_causal_lm_batch(
    model: Any,
    *,
    input_ids: Any,
    labels: Any,
    attention_mask: Any,
    expected_targets: int,
    loss_atol: float = 1e-5,
    loss_rtol: float = 1e-4,
) -> HFCausalBatchResult:
    """Run one HF training forward on ROCm cuda:0 and audit native shifted loss.

    This function performs no optimizer update. The caller must place the update
    and durable checkpoint receipt inside the RAG5 optimizer fence.
    """
    import torch

    device = require_model_on_rocm_cuda0(torch, model, name="HF causal LM")
    if not isinstance(expected_targets, int) or isinstance(expected_targets, bool) or expected_targets < 1:
        raise ValueError("expected_targets must be a positive integer from the governed delivery")
    tensors = (input_ids, labels, attention_mask)
    if not all(isinstance(value, torch.Tensor) for value in tensors):
        raise TypeError("HF training batch fields must be torch tensors")
    if any(value.device != device for value in tensors):
        raise RuntimeError("HF training batch tensors must already be placed on ROCm cuda:0")
    if input_ids.ndim != 2 or labels.shape != input_ids.shape or attention_mask.shape != input_ids.shape:
        raise ValueError("HF training batch tensors must share [batch, sequence] shape")

    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False)
    logits = getattr(outputs, "logits", None)
    native_loss = getattr(outputs, "loss", None)
    if not isinstance(logits, torch.Tensor) or not isinstance(native_loss, torch.Tensor):
        raise TypeError("AutoModelForCausalLM must return tensor logits and native labels loss")
    if logits.device != device or native_loss.device != device:
        raise RuntimeError("HF forward returned logits or loss outside ROCm cuda:0")
    loss_sum, target_count = shifted_causal_nll(logits, labels, attention_mask)
    if target_count != expected_targets:
        raise PermissionError("materialized supervised target count differs from the governed batch receipt")
    independent_mean = loss_sum / target_count
    if not bool(torch.isclose(native_loss.float(), independent_mean.float(), atol=loss_atol, rtol=loss_rtol).item()):
        raise RuntimeError("HF native labels loss differs from independent causal shifted NLL")
    return HFCausalBatchResult(
        outputs=outputs,
        loss_sum_nats=loss_sum,
        native_loss_nats_per_target=native_loss,
        target_count=target_count,
    )


def train_governed_hf_causal_lm_batch(
    delivery_adapter: Any,
    lease: Any,
    model: Any,
    optimizer: Any,
    *,
    checkpoint_encoder: Any,
    checkpoint_path: Any,
    step: int,
    parent_checkpoint_sha256: str | None,
    parent_checkpoint_receipt_id: str | None = None,
    campaign_binding: dict[str, Any] | None = None,
    campaign_progress: dict[str, Any] | None = None,
    scheduler: Any = None,
    microbatch_size: int = 1,
    max_grad_norm: float = 1.0,
) -> dict[str, Any]:
    """Apply one full-precision-accounted HF update inside the RAG5 optimizer fence.

    The encoder receives updated model/optimizer/scheduler state and the exact
    governed delivery metadata, and must return a content payload plus component
    digests. If durable commit fails after ``optimizer.step()``, callers must
    discard this in-memory model and recover the preceding committed checkpoint.
    """
    import math
    import torch

    device = require_model_on_rocm_cuda0(torch, model, name="HF causal LM")
    if (not callable(checkpoint_encoder) or not callable(getattr(optimizer, "step", None))
            or not callable(getattr(optimizer, "zero_grad", None))):
        raise TypeError("governed HF update requires an optimizer and checkpoint encoder")
    if isinstance(microbatch_size, bool) or not isinstance(microbatch_size, int) or not 1 <= microbatch_size <= 8:
        raise ValueError("microbatch_size must be in [1,8]")
    if (isinstance(max_grad_norm, bool) or not isinstance(max_grad_norm, (int, float))
            or not math.isfinite(float(max_grad_norm)) or max_grad_norm <= 0):
        raise ValueError("max_grad_norm must be positive and finite")
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError("step must be a positive integer")
    if step > 1 and parent_checkpoint_sha256 is None:
        raise ValueError("step>1 requires the preceding committed checkpoint SHA-256")
    if parent_checkpoint_sha256 is not None and _SHA256.fullmatch(parent_checkpoint_sha256) is None:
        raise ValueError("parent_checkpoint_sha256 must be a lowercase SHA-256 digest")
    if parent_checkpoint_receipt_id is not None and (
            not isinstance(parent_checkpoint_receipt_id, str) or not parent_checkpoint_receipt_id):
        raise ValueError("parent_checkpoint_receipt_id must be a nonempty receipt identity")
    if step > 1 and parent_checkpoint_sha256 is not None and parent_checkpoint_receipt_id is None:
        raise ValueError("resumed HF training must bind the preceding committed checkpoint receipt")
    if campaign_binding is not None:
        required_campaign_fields = {
            "campaign_id", "run_id", "campaign_config_sha256", "model_id", "model_revision",
            "training_snapshot_id", "governance_snapshot_id", "pool_id",
        }
        if (not isinstance(campaign_binding, dict) or set(campaign_binding) != required_campaign_fields
                or any(not isinstance(campaign_binding[field], str) or not campaign_binding[field]
                       for field in required_campaign_fields)
                or _SHA256.fullmatch(campaign_binding["campaign_config_sha256"]) is None
                or re.fullmatch(r"[0-9a-f]{40}", campaign_binding["model_revision"]) is None):
            raise ValueError("campaign checkpoint binding is incomplete or malformed")
    if campaign_progress is not None:
        required_progress_fields = {
            "completed_updates_before", "cumulative_optimizer_targets_before",
            "cumulative_gpu_seconds_before",
        }
        if (not isinstance(campaign_progress, dict) or set(campaign_progress) != required_progress_fields
                or any(isinstance(campaign_progress[field], bool)
                       or not isinstance(campaign_progress[field], int)
                       or campaign_progress[field] < 0
                       for field in required_progress_fields - {"cumulative_gpu_seconds_before"})
                or isinstance(campaign_progress["cumulative_gpu_seconds_before"], bool)
                or not isinstance(campaign_progress["cumulative_gpu_seconds_before"], (int, float))
                or not math.isfinite(float(campaign_progress["cumulative_gpu_seconds_before"]))
                or campaign_progress["cumulative_gpu_seconds_before"] < 0
                or campaign_progress["completed_updates_before"] != step - 1):
            raise ValueError("campaign checkpoint progress is incomplete or inconsistent with its step")
    examples = getattr(lease, "examples", None)
    delivery = getattr(lease, "delivery", None)
    if not isinstance(examples, list) or not examples or not isinstance(delivery, dict):
        raise ValueError("optimizer update requires a materialized RAG5 window lease")
    expected_targets = delivery.get("target_count")
    plan = getattr(lease, "plan", None)
    read_receipt = getattr(lease, "read_receipt", None)
    batch_id = getattr(lease, "batch_id", None)
    if (not isinstance(plan, dict) or not isinstance(plan.get("plan_id"), str)
            or not isinstance(batch_id, str) or not isinstance(read_receipt, dict)
            or not isinstance(read_receipt.get("receipt_id"), str)):
        raise PermissionError("HF optimizer step requires the exact RAG5 plan, batch, and read receipt")
    counts = [row.get("effective_tokens") for row in examples if isinstance(row, dict)]
    if (isinstance(expected_targets, bool) or not isinstance(expected_targets, int) or expected_targets < 1
            or len(counts) != len(examples)
            or any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in counts)
            or sum(counts) != expected_targets):
        raise PermissionError("materialized HF targets differ from the governed delivery count")
    optimizer_params = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    if not optimizer_params or any(parameter.device != device for parameter in optimizer_params):
        raise RuntimeError("HF optimizer parameters must reside only on ROCm cuda:0")

    total_loss_sum = 0.0
    capability_rows = [row.get("governance_capability_ids") for row in examples if isinstance(row, dict)]
    demand_conditioned = any(isinstance(value, (list, tuple)) and bool(value) for value in capability_rows)
    if demand_conditioned and (
            len(capability_rows) != len(examples)
            or any(not isinstance(value, (list, tuple)) or not value for value in capability_rows)):
        raise PermissionError("state-conditioned optimizer batch has incomplete capability attribution")
    supported_capability_ids = sorted({
        capability_id for row in examples
        for capability_id in row.get("governance_capability_ids", [])
    }) if demand_conditioned else []
    supported_demand_ids = sorted({
        demand_id for row in examples
        for demand_id in row.get("governance_demand_ids", [])
    }) if demand_conditioned else []
    window_support = sorted(({
        "window_id": row["governance_window_id"],
        "record_id": row["governance_record_ids"],
        "capability_ids": sorted(row["governance_capability_ids"]),
        "demand_ids": sorted(row["governance_demand_ids"]),
    } for row in examples), key=lambda item: item["window_id"]) if demand_conditioned else []
    update_attempted = False
    gpu_seconds_this_update = 0.0
    try:
        with delivery_adapter.optimizer_fence(lease) as fence:
            gpu_started = torch.cuda.Event(enable_timing=True)
            gpu_finished = torch.cuda.Event(enable_timing=True)
            gpu_started.record()
            optimizer.zero_grad(set_to_none=True)
            for start in range(0, len(examples), microbatch_size):
                rows = examples[start:start + microbatch_size]
                fields: dict[str, Any] = {}
                if demand_conditioned:
                    from ...rag7.core.training_demand.hf_batch import collate_governed_hf_batch

                    collated = collate_governed_hf_batch(rows)
                    fields = {
                        name: collated[name].to(device, non_blocking=False)
                        for name in ("input_ids", "labels", "attention_mask")
                    }
                else:
                    for name in ("input_ids", "labels", "attention_mask"):
                        tensors = [torch.as_tensor(row[name]) for row in rows]
                        if any(tensor.ndim != 1 or tensor.shape != tensors[0].shape for tensor in tensors):
                            raise ValueError(
                                "governed HF windows in one microbatch must have equal one-dimensional shapes"
                            )
                        fields[name] = torch.stack(tensors).to(device, non_blocking=False)
                micro_targets = sum(counts[start:start + microbatch_size])
                result = forward_hf_causal_lm_batch(
                    model, input_ids=fields["input_ids"], labels=fields["labels"],
                    attention_mask=fields["attention_mask"], expected_targets=micro_targets,
                )
                (result.loss_sum_nats / expected_targets).backward()
                total_loss_sum += float(result.loss_sum_nats.detach().item())

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(max_grad_norm), error_if_nonfinite=True,
            )
            if not bool(torch.isfinite(grad_norm).item()):
                raise RuntimeError("HF gradient norm is nonfinite")
            if any(parameter.grad is not None and parameter.grad.device != device for parameter in model.parameters()):
                raise RuntimeError("HF gradients escaped ROCm cuda:0")
            learning_rate_used = [float(group["lr"]) for group in optimizer.param_groups]
            update_attempted = True
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            gpu_finished.record()
            torch.cuda.synchronize(device)
            gpu_seconds_this_update = float(gpu_started.elapsed_time(gpu_finished)) / 1000.0
            if not math.isfinite(gpu_seconds_this_update) or gpu_seconds_this_update < 0:
                raise RuntimeError("ROCm event timer returned an invalid optimizer-update duration")
            metadata = {
                "step": step,
                "actual_targets": expected_targets,
                "delivery_id": delivery["delivery_id"],
                "snapshot_id": delivery["snapshot_id"],
                "tokenizer_sha256": delivery["tokenizer_sha256"],
                "preprocessing_sha256": delivery["preprocessing_sha256"],
                "selection_policy_sha256": delivery["selection_policy_sha256"],
                "plan_id": plan["plan_id"],
                "batch_id": batch_id,
                "read_receipt_id": read_receipt["receipt_id"],
                "source_record_ids": sorted({row["record_id"] for row in delivery["record_refs"]}),
                "window_ids": sorted(row["window_id"] for row in delivery["window_refs"]),
                "training_demand_support": ({
                    "capability_ids": supported_capability_ids,
                    "demand_ids": supported_demand_ids,
                    "window_support": window_support,
                    "interpretation": "retrieval_support_only_not_semantic_or_learning_effect_evidence",
                } if demand_conditioned else None),
                "training_graph_lineage": ({
                    "evidence_bundle_id": delivery["training_graph_lineage"]["evidence_bundle_id"],
                    "evidence_bundle_sha256": delivery["training_graph_lineage"]["evidence_bundle_sha256"],
                    "lineage_sha256": delivery["training_graph_lineage"]["lineage_sha256"],
                    "selected_bundle_count": len(delivery["training_graph_lineage"]["selected_bundles"]),
                    "selected_bundles": [
                        {
                            "bundle_id": row["bundle_id"],
                            "claim_id": row["claim_id"],
                            "relation_index": row["relation_index"],
                            "demand_key": row["demand_key"],
                            "source_record_id": row["source_record_id"],
                            "target_record_id": row["target_record_id"],
                            "definition_window_id": row["definition_window_id"],
                            "usage_window_id": row["usage_window_id"],
                            "roles": list(row["roles"]),
                        }
                        for row in delivery["training_graph_lineage"]["selected_bundles"]
                    ],
                    "selected_relation_indices": sorted({
                        row["relation_index"] for row in delivery["training_graph_lineage"]["selected_bundles"]
                    }),
                    "semantic_support": "not_evaluated",
                } if isinstance(delivery.get("training_graph_lineage"), dict) else None),
                "loader_cursor": {
                    "step": step, "plan_id": plan["plan_id"],
                    "batch_id": batch_id, "delivery_id": delivery["delivery_id"],
                },
                "parent_checkpoint_sha256": parent_checkpoint_sha256,
                "parent_checkpoint_receipt_id": parent_checkpoint_receipt_id,
                "campaign_binding": campaign_binding,
                "campaign_progress": ({
                    **campaign_progress,
                    "completed_updates_after": step,
                    "cumulative_optimizer_targets_after": (
                        campaign_progress["cumulative_optimizer_targets_before"] + expected_targets
                    ),
                    "gpu_seconds_this_update": gpu_seconds_this_update,
                    "cumulative_gpu_seconds_after": (
                        float(campaign_progress["cumulative_gpu_seconds_before"])
                        + gpu_seconds_this_update
                    ),
                } if campaign_progress is not None else None),
                "optimizer_class": f"{type(optimizer).__module__}.{type(optimizer).__qualname__}",
                "scheduler_class": None if scheduler is None else (
                    f"{type(scheduler).__module__}.{type(scheduler).__qualname__}"
                ),
                "learning_rate_used": learning_rate_used,
                "learning_rate_next": [float(group["lr"]) for group in optimizer.param_groups],
            }
            payload = checkpoint_encoder(model, optimizer, scheduler, metadata)
            if (not isinstance(payload, HFCheckpointPayload) or not payload.checkpoint_bytes
                    or any(_SHA256.fullmatch(value) is None for value in (
                        payload.model_sha256, payload.optimizer_sha256, payload.rng_sha256,
                        payload.metadata_sha256,
                    )) or payload.metadata_sha256 != _canonical_sha256(metadata)):
                raise ValueError("HF checkpoint encoder returned an invalid payload or component digest")
            receipt = fence.commit_update(
                actual_device=str(device), model_sha256=payload.model_sha256,
                optimizer_sha256=payload.optimizer_sha256, rng_sha256=payload.rng_sha256,
                checkpoint_path=checkpoint_path, checkpoint_bytes=payload.checkpoint_bytes,
                step=step, parent_checkpoint_sha256=parent_checkpoint_sha256,
            )
    except BaseException as exc:
        if update_attempted:
            raise UncertainOptimizerUpdateError(
                "HF optimizer update ran but durable RAG5 commit failed; discard model state and recover the last committed checkpoint",
            ) from exc
        raise
    return {
        "step": step,
        "effective_targets": expected_targets,
        "mean_nll_nats_per_target": total_loss_sum / expected_targets,
        "grad_norm_before_clip": float(grad_norm.detach().item()),
        "learning_rate_used": metadata["learning_rate_used"],
        "learning_rate_next": metadata["learning_rate_next"],
        "gpu_seconds_this_update": gpu_seconds_this_update,
        "campaign_progress": metadata["campaign_progress"],
        "checkpoint_sha256": receipt["checkpoint_sha256"],
        "receipt": receipt,
        "model_must_be_reloaded": False,
    }
