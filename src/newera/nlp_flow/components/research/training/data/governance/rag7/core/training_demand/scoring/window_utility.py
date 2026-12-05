"""Compute checkpoint-bound raw learner/window features on ROCm cuda:0."""
from __future__ import annotations

import hashlib
import json
import math
import time
from typing import Any

from .....runtime.gpu import require_model_on_rocm_cuda0, require_rocm_cuda0


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value: Any, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def score_training_windows(
    model,
    windows: list[dict[str, Any]],
    *,
    learner_checkpoint_sha256: str,
    tokenizer_sha256: str,
    base_loss_by_window: dict[str, float] | None = None,
    max_batch_size: int = 1,
) -> dict[str, Any]:
    """Score exact target masks and return uncalibrated features, not utility claims.

    All model tensors and forwards are explicitly bound to ROCm ``cuda:0``. The
    returned window score is intentionally absent until an intervention-calibrated
    model has been registered; cosine/loss alone are not causal training utility.
    """
    import torch
    import torch.nn.functional as functional

    checkpoint_hash = _digest(learner_checkpoint_sha256, "learner_checkpoint_sha256")
    tokenizer_hash = _digest(tokenizer_sha256, "tokenizer_sha256")
    if not isinstance(windows, list) or not windows or len(windows) > 4096:
        raise ValueError("scoring requires 1..4096 governed windows")
    if isinstance(max_batch_size, bool) or not isinstance(max_batch_size, int) or not 1 <= max_batch_size <= 4:
        raise ValueError("max_batch_size must be in [1,4]")
    if str(getattr(torch, "__version__", "")).endswith("+cpu") or not torch.cuda.is_available():
        raise RuntimeError("ROCm PyTorch with a visible cuda:0 device is required; CPU fallback is disabled")
    require_rocm_cuda0(torch, "cuda:0")
    require_model_on_rocm_cuda0(torch, model, name="training-window scorer model")
    if not callable(getattr(model, "forward", None)):
        raise TypeError("learner must expose a causal-language-model forward method")
    seen: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for row in windows:
        if not isinstance(row, dict):
            raise ValueError("each candidate window must be a governed mapping")
        window_id = row.get("governance_window_id") or row.get("window_id")
        if not isinstance(window_id, str) or not window_id or window_id in seen:
            raise ValueError("window identities must be unique and nonempty")
        seen.add(window_id)
        if row.get("tokenizer_sha256", tokenizer_hash) != tokenizer_hash:
            raise PermissionError("window tokenizer differs from the pinned learner tokenizer")
        input_ids = row.get("input_ids")
        labels = row.get("labels")
        attention = row.get("attention_mask")
        if not all(isinstance(value, torch.Tensor) for value in (input_ids, labels, attention)):
            raise TypeError("window input_ids, labels and attention_mask must be torch tensors")
        if input_ids.ndim != 1 or labels.shape != input_ids.shape or attention.shape != input_ids.shape:
            raise ValueError("each window must have aligned one-dimensional tensors")
        if input_ids.numel() < 2 or int(labels[1:].ne(-100).sum().item()) < 1:
            raise ValueError("window must contain at least one causally supervised target")
        normalized.append(row)

    was_training = bool(model.training)
    model.eval()
    raw_features: list[dict[str, Any]] = []
    forward_batches = 0
    started = time.perf_counter()
    try:
        with torch.inference_mode():
            for start in range(0, len(normalized), max_batch_size):
                batch = normalized[start:start + max_batch_size]
                ids = torch.stack([row["input_ids"] for row in batch]).to("cuda:0", non_blocking=False)
                labels = torch.stack([row["labels"] for row in batch]).to("cuda:0", non_blocking=False)
                attention = torch.stack([row["attention_mask"] for row in batch]).to("cuda:0", non_blocking=False)
                output = model(input_ids=ids, attention_mask=attention, use_cache=False)
                forward_batches += 1
                logits = getattr(output, "logits", None)
                if not isinstance(logits, torch.Tensor) or str(logits.device) != "cuda:0":
                    raise RuntimeError("learner forward did not return logits on cuda:0")
                targets = labels[:, 1:]
                mask = targets.ne(-100) & attention[:, :-1] & attention[:, 1:]
                losses = functional.cross_entropy(
                    logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                    targets.reshape(-1), reduction="none", ignore_index=-100,
                ).reshape(targets.shape)
                sums = (losses * mask).sum(dim=1)
                counts = mask.sum(dim=1)
                values = torch.stack((sums, counts.to(sums.dtype)), dim=1).detach().cpu().tolist()
                for row, pair in zip(batch, values, strict=True):
                    window_id = row.get("governance_window_id") or row.get("window_id")
                    denominator = int(pair[1])
                    if denominator < 1 or not math.isfinite(float(pair[0])):
                        raise RuntimeError("learner produced an invalid token-normalized window loss")
                    current_loss = float(pair[0]) / denominator
                    baseline = None if base_loss_by_window is None else base_loss_by_window.get(window_id)
                    if baseline is not None and (
                        isinstance(baseline, bool) or not isinstance(baseline, (int, float))
                        or not math.isfinite(float(baseline)) or float(baseline) < 0
                    ):
                        raise ValueError("baseline window loss must be finite and nonnegative")
                    quality = row.get("quality_score")
                    if quality is not None and (
                        isinstance(quality, bool) or not isinstance(quality, (int, float))
                        or not math.isfinite(float(quality))
                    ):
                        raise ValueError("quality_score must be finite when supplied")
                    raw_features.append({
                        "window_id": window_id,
                        "record_id": row.get("governance_record_ids"),
                        "content_sha256": row.get("governance_content_sha256"),
                        "target_count": denominator,
                        "loss_sum_nats": float(pair[0]),
                        "current_nll_nats_per_target": current_loss,
                        "baseline_nll_nats_per_target": None if baseline is None else float(baseline),
                        "baseline_minus_current_nll": None if baseline is None else float(baseline) - current_loss,
                        "quality_score": None if quality is None else float(quality),
                        "exposure_count": int(row.get("governance_exposure", 0)),
                        "demand_support": row.get("demand_support", "unverified"),
                        "learner_checkpoint_sha256": checkpoint_hash,
                        "tokenizer_sha256": tokenizer_hash,
                        "utility_status": "raw_features_uncalibrated",
                    })
    finally:
        model.train(was_training)
    torch.cuda.synchronize("cuda:0")
    measured_forward_ms = (time.perf_counter() - started) * 1000
    payload = {
        "schema_version": 1,
        "scoring_type": "rocm_causal_window_raw_features",
        "learner_checkpoint_sha256": checkpoint_hash,
        "tokenizer_sha256": tokenizer_hash,
        "requested_device": "cuda:0",
        "actual_model_device": "cuda:0",
        "rocm_hip_version": str(torch.version.hip),
        "gpu_name": torch.cuda.get_device_name("cuda:0"),
        "forward_batches": forward_batches,
        "measured_forward_ms": measured_forward_ms,
        "candidate_count": len(raw_features),
        "utility_claim": "none_without_registered_intervention_calibration",
        "features": raw_features,
    }
    return {**payload, "report_sha256": hashlib.sha256(_canonical(payload)).hexdigest()}
