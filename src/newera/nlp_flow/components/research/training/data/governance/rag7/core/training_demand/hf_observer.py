"""Produce hash-bound, target-token-normalized metrics from standard HF causal LMs."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Iterable

from .metrics import MetricObservation, MetricSpec
from ....runtime.training_snapshot import artifact_sha256


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/+-]{0,127}$")
_MAX_JSON_BYTES = 4 * 1024 * 1024


def _read_json(path: Path, field: str) -> tuple[dict[str, Any], str]:
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{field} must be a regular file")
    raw = path.read_bytes()
    if len(raw) > _MAX_JSON_BYTES:
        raise ValueError(f"{field} exceeds its size limit")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"{field} must contain a JSON object")
    return value, hashlib.sha256(raw).hexdigest()


def _require_rocm_cuda0(model: Any, torch: Any):
    """Fail closed unless the model is wholly resident on the registered ROCm device."""
    if torch.version.hip is None or not torch.cuda.is_available():
        raise RuntimeError("HF development evaluation requires the installed ROCm PyTorch runtime")
    parameters = list(model.parameters())
    if not parameters:
        raise ValueError("HF causal model has no parameters")
    devices = {parameter.device for parameter in parameters}
    if devices != {torch.device("cuda:0")}:
        raise RuntimeError("HF causal model parameters must be resident only on ROCm cuda:0")
    return torch.device("cuda:0")


def _metadata_rows(value: Any, batch_size: int, field: str, *, nested: bool = False) -> list[Any]:
    if batch_size == 1 and (isinstance(value, str) or (nested and isinstance(value, (list, tuple))
                                                       and all(isinstance(item, str) for item in value))):
        rows = [value]
    elif isinstance(value, (list, tuple)) and len(value) == batch_size:
        rows = list(value)
    else:
        raise ValueError(f"batch metadata {field} must align with every evaluated sequence")
    if nested:
        result = []
        for row in rows:
            identifiers = [row] if isinstance(row, str) else row
            if (not isinstance(identifiers, (list, tuple)) or not identifiers
                    or any(not isinstance(item, str) or _IDENTIFIER.fullmatch(item) is None for item in identifiers)
                    or len(set(identifiers)) != len(identifiers)):
                raise ValueError(f"batch metadata {field} must contain unique stable identifiers per sequence")
            result.append(tuple(identifiers))
        return result
    if any(not isinstance(row, str) or _IDENTIFIER.fullmatch(row) is None for row in rows):
        raise ValueError(f"batch metadata {field} must contain stable identifiers")
    return rows


def _objective_contract(config: dict[str, Any], *, checkpoint_sha256: str, suite_id: str,
                        suite_sha256: str, split: str) -> dict[tuple[str, str], str]:
    if config.get("schema_version") != 2:
        raise ValueError("HF observer requires registered training-demand evaluation config v2")
    if (config.get("checkpoint_sha256") != checkpoint_sha256
            or config.get("evaluation_suite_sha256") != suite_sha256
            or config.get("evaluation_suite_id") != suite_id
            or config.get("evaluation_split") != split):
        raise PermissionError("HF observer inputs differ from the registered checkpoint, suite, or split")
    objectives = config.get("objectives")
    if not isinstance(objectives, list) or not objectives or len(objectives) > 64:
        raise ValueError("registered evaluation config requires 1..64 objectives")
    result = {}
    for objective in objectives:
        if not isinstance(objective, dict) or not isinstance(objective.get("capability_id"), str):
            raise ValueError("registered evaluation objective is malformed")
        capability = objective["capability_id"]
        metric_id = objective.get("metric_id")
        spec = MetricSpec.from_dict(objective.get("metric_spec"))
        if (not _IDENTIFIER.fullmatch(capability) or spec.metric_id != metric_id
                or spec.checkpoint_sha256 != checkpoint_sha256 or spec.suite_id != suite_id
                or spec.direction != "lower_is_better" or spec.unit not in {"nats/token", "bits/token"}
                or spec.aggregation != "token_weighted_mean"
                or spec.denominator != "supervised_target_tokens"):
            raise PermissionError("HF NLL objective must bind this checkpoint/suite and causal target-token semantics")
        key = (capability, metric_id)
        if key in result or any(known_capability == capability for known_capability, _ in result):
            raise ValueError("HF NLL observation requires one unique metric per capability")
        result[key] = spec.unit
    return result


def hf_evaluation_window_sha256(
    *, window_id: str, record_id: str, source_family: str, capability_id: str, split: str,
    input_ids: list[int], labels: list[int], attention_mask: list[int | bool],
) -> str:
    """Bind the actual causal inputs, target mask, and provenance of one evaluation row."""
    payload = {
        "window_id": window_id, "record_id": record_id, "source_family": source_family,
        "capability_id": capability_id, "split": split, "input_ids": input_ids,
        "labels": labels, "attention_mask": [bool(value) for value in attention_mask],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _frozen_windows(suite: dict[str, Any], split: str, *, required: bool) -> dict[str, str] | None:
    windows = suite.get("window_payload_sha256")
    if windows is None and not required:
        return None
    if (suite.get("split") != split or not isinstance(windows, dict) or not windows
            or any(_IDENTIFIER.fullmatch(window) is None or not isinstance(digest, str)
                   or _SHA256.fullmatch(digest) is None for window, digest in windows.items())):
        raise PermissionError("evaluation requires a nonempty hash-bound window manifest for this split")
    return windows


def _evaluate_loaded_hf_causal_lm(
    model: Any,
    batches: Iterable[dict[str, Any]],
    *,
    evaluation_id: str,
    checkpoint_path: Path,
    suite_path: Path,
    evaluation_config_path: Path,
    split: str,
    require_frozen_windows: bool = False,
) -> dict[str, Any]:
    """Score only frozen development/validation targets and emit compiler-ready v2 metrics.

    Each batch must include ``input_ids``, ``labels``, ``attention_mask``,
    ``governance_record_ids``, ``governance_source_family`` and
    ``governance_capability_ids``. Capability assignment is supplied by the
    registered evaluator; it is never inferred from retrieval rank or model loss.
    """
    import torch
    import torch.nn.functional as functional

    if not isinstance(evaluation_id, str) or _IDENTIFIER.fullmatch(evaluation_id) is None:
        raise ValueError("evaluation_id must be a stable identifier")
    if split not in {"development", "validation"}:
        raise PermissionError("HF training-demand observation cannot consume test or final splits")
    config, config_sha256 = _read_json(evaluation_config_path, "evaluation config")
    suite, suite_sha256 = _read_json(suite_path, "evaluation suite")
    checkpoint_sha256 = artifact_sha256(checkpoint_path)
    suite_id = config.get("evaluation_suite_id")
    if not isinstance(suite_id, str) or _IDENTIFIER.fullmatch(suite_id) is None:
        raise ValueError("evaluation suite ID is missing or malformed")
    if suite.get("suite_id") != suite_id:
        raise PermissionError("evaluation suite artifact declares a different suite ID")
    units = _objective_contract(config, checkpoint_sha256=checkpoint_sha256,
                                suite_id=suite_id, suite_sha256=suite_sha256, split=split)
    expected_windows = _frozen_windows(
        suite, split, required=require_frozen_windows or config.get("require_frozen_windows") is True,
    )
    device = _require_rocm_cuda0(model, torch)

    totals: dict[tuple[str, str], float] = {key: 0.0 for key in units}
    token_counts: dict[tuple[str, str], int] = {key: 0 for key in units}
    records: dict[tuple[str, str], set[str]] = {key: set() for key in units}
    families: dict[tuple[str, str], set[str]] = {key: set() for key in units}
    seen_windows: set[str] = set()
    was_training = bool(model.training)
    model.eval()
    try:
        with torch.inference_mode():
            for batch in batches:
                if not isinstance(batch, dict):
                    raise TypeError("HF development batches must be mappings")
                required = {"input_ids", "labels", "attention_mask", "governance_record_ids",
                            "governance_source_family", "governance_capability_ids", "governance_window_id",
                            "governance_split"}
                if not required <= set(batch):
                    raise ValueError("HF evaluation batch is missing governed target or capability metadata")
                input_ids = torch.as_tensor(batch["input_ids"], device=device)
                labels = torch.as_tensor(batch["labels"], device=device)
                attention = torch.as_tensor(batch["attention_mask"], device=device, dtype=torch.bool)
                if (input_ids.ndim != 2 or labels.shape != input_ids.shape or attention.shape != input_ids.shape
                        or input_ids.shape[1] < 2):
                    raise ValueError("HF evaluation tensors must share [batch, sequence] shape with sequence >= 2")
                batch_size = input_ids.shape[0]
                record_ids = _metadata_rows(batch["governance_record_ids"], batch_size, "governance_record_ids")
                source_families = _metadata_rows(batch["governance_source_family"], batch_size,
                                                 "governance_source_family")
                capabilities = _metadata_rows(batch["governance_capability_ids"], batch_size,
                                              "governance_capability_ids", nested=True)
                if any(len(capability_ids) != 1 for capability_ids in capabilities):
                    raise PermissionError(
                        "capability-specific HF NLL requires exactly one attributed capability per window; "
                        "shared-evidence windows cannot identify separate capability gaps"
                    )
                window_ids = _metadata_rows(batch["governance_window_id"], batch_size, "governance_window_id")
                split_values = _metadata_rows(batch["governance_split"], batch_size, "governance_split")
                if any(value != split for value in split_values):
                    raise PermissionError("batch split identity differs from the registered development split")
                if len(set(window_ids)) != len(window_ids) or seen_windows.intersection(window_ids):
                    raise ValueError("development evaluation repeats a governed window")
                if bool(torch.any((labels != -100) & ~attention).item()):
                    raise ValueError("padding positions cannot be supervised evaluation targets")
                if bool(torch.any((labels[:, 1:] != -100) & ~attention[:, :-1]).item()):
                    raise ValueError("causal target has no attended predecessor token")
                if expected_windows is not None:
                    rows = zip(window_ids, record_ids, source_families, capabilities,
                               input_ids.tolist(), labels.tolist(), attention.tolist(), strict=True)
                    for window, record, family, capability, tokens, target, mask in rows:
                        digest = hf_evaluation_window_sha256(
                            window_id=window, record_id=record, source_family=family, capability_id=capability[0],
                            split=split, input_ids=tokens, labels=target, attention_mask=mask,
                        )
                        if expected_windows.get(window) != digest:
                            raise PermissionError("evaluation window differs from the frozen suite payload")
                seen_windows.update(window_ids)

                output = model(input_ids=input_ids, attention_mask=attention)
                logits = output.logits if hasattr(output, "logits") else output[0]
                if logits.ndim != 3 or logits.shape[:2] != input_ids.shape:
                    raise ValueError("HF model logits must match [batch, sequence, vocabulary]")
                shifted_logits = logits[:, :-1, :].float().contiguous()
                shifted_labels = labels[:, 1:].contiguous()
                per_token = functional.cross_entropy(
                    shifted_logits.view(-1, shifted_logits.shape[-1]), shifted_labels.view(-1),
                    reduction="none", ignore_index=-100,
                ).view(batch_size, -1)
                target_mask = shifted_labels != -100
                per_sequence_sum = (per_token * target_mask).sum(dim=1).detach().cpu().tolist()
                per_sequence_count = target_mask.sum(dim=1).detach().cpu().tolist()
                for index, (record_id, family, capability_ids, nll_sum, target_count) in enumerate(zip(
                    record_ids, source_families, capabilities, per_sequence_sum, per_sequence_count, strict=True,
                )):
                    if target_count == 0:
                        continue
                    for capability_id in capability_ids:
                        key = next((candidate for candidate in units if candidate[0] == capability_id), None)
                        if key is None:
                            raise PermissionError("batch capability is absent from the registered objective set")
                        totals[key] += float(nll_sum)
                        token_counts[key] += int(target_count)
                        records[key].add(record_id)
                        families[key].add(family)
    finally:
        model.train(was_training)

    if expected_windows is not None and seen_windows != expected_windows.keys():
        raise PermissionError("evaluation did not score the complete frozen window manifest")
    rows = []
    for key, unit in sorted(units.items()):
        observation = MetricObservation.token_nll(
            nll_sum_nats=totals[key], target_tokens=token_counts[key],
            record_count=len(records[key]), source_family_count=len(families[key]), unit=unit,
        )
        rows.append({
            "capability_id": key[0], "metric_id": key[1], "value": observation.value,
            "unit": observation.unit, "aggregation": observation.aggregation,
            "denominator": observation.denominator, "record_count": observation.record_count,
            "query_count": observation.query_count, "source_family_count": observation.source_family_count,
        })
    return {
        "schema_version": 2,
        "evaluation_id": evaluation_id,
        "checkpoint_sha256": checkpoint_sha256,
        "evaluation_suite_id": suite_id,
        "evaluation_suite_sha256": suite_sha256,
        "evaluation_config_sha256": config_sha256,
        "split": split,
        "metrics": rows,
    }


def _load_hf_causal_lm_checkpoint(checkpoint_path: Path):
    import torch

    if torch.version.hip is None or not torch.cuda.is_available():
        raise RuntimeError("HF development evaluation requires the installed ROCm PyTorch runtime")
    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.is_symlink() or not (checkpoint_path.is_dir() or checkpoint_path.is_file()):
        raise ValueError("HF checkpoint must be a local directory or a regular checkpoint bundle file")
    checkpoint_sha256 = artifact_sha256(checkpoint_path)
    try:
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        raise RuntimeError("install the declared HF evaluation extra before evaluating a checkpoint") from exc
    from ....runtime.training_backend.checkpoint_bundle import materialized_hf_model_directory

    with materialized_hf_model_directory(checkpoint_path) as model_directory:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_directory), local_files_only=True, trust_remote_code=False,
        )
    model.to(torch.device("cuda:0"))
    _require_rocm_cuda0(model, torch)
    if artifact_sha256(checkpoint_path) != checkpoint_sha256:
        raise RuntimeError("HF checkpoint changed while it was being loaded")
    return model


def evaluate_hf_causal_lm(
    batches: Iterable[dict[str, Any]],
    *,
    evaluation_id: str,
    checkpoint_path: Path,
    suite_path: Path,
    evaluation_config_path: Path,
    split: str,
    require_frozen_windows: bool = False,
) -> dict[str, Any]:
    """Load the hash-bound local HF checkpoint and evaluate it on ROCm cuda:0.

    ``trust_remote_code`` and network access are disabled. The public production
    entrypoint owns checkpoint loading so callers cannot accidentally report a
    different in-memory model under the registered checkpoint digest.
    """
    if split not in {"development", "validation"}:
        raise PermissionError("HF training-demand observation cannot consume test or final splits")
    if not isinstance(evaluation_id, str) or _IDENTIFIER.fullmatch(evaluation_id) is None:
        raise ValueError("evaluation_id must be a stable identifier")
    checkpoint_path = Path(checkpoint_path)
    model = _load_hf_causal_lm_checkpoint(checkpoint_path)
    return _evaluate_loaded_hf_causal_lm(
        model, batches, evaluation_id=evaluation_id, checkpoint_path=checkpoint_path,
        suite_path=suite_path, evaluation_config_path=evaluation_config_path, split=split,
        require_frozen_windows=require_frozen_windows,
    )


def write_hf_evaluation_metrics(report: dict[str, Any], path: Path) -> str:
    """Atomically write a compiler-ready metrics artifact and return its SHA-256."""
    required = {"schema_version", "evaluation_id", "checkpoint_sha256", "evaluation_suite_id",
                "evaluation_suite_sha256", "evaluation_config_sha256", "split", "metrics"}
    if (not isinstance(report, dict) or set(report) != required or report.get("schema_version") != 2
            or not isinstance(report.get("evaluation_id"), str)
            or _IDENTIFIER.fullmatch(report["evaluation_id"]) is None
            or report.get("split") not in {"development", "validation"}
            or not isinstance(report.get("metrics"), list) or not 1 <= len(report["metrics"]) <= 256):
        raise ValueError("only a complete development/validation v2 HF metrics report can be published")
    for name in ("checkpoint_sha256", "evaluation_suite_sha256", "evaluation_config_sha256"):
        if not isinstance(report.get(name), str) or _SHA256.fullmatch(report[name]) is None:
            raise ValueError(f"metrics report {name} must be a lowercase SHA-256 digest")
    observed_keys = set()
    for row in report["metrics"]:
        observation = MetricObservation.from_v2_row(row)
        key = (row["capability_id"], row["metric_id"])
        if (not all(isinstance(value, str) and _IDENTIFIER.fullmatch(value) is not None for value in key)
                or key in observed_keys or observation.unit not in {"nats/token", "bits/token"}
                or observation.aggregation != "token_weighted_mean"):
            raise ValueError("metrics report rows must contain unique causal NLL observations")
        observed_keys.add(key)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
           + "\n").encode("utf-8")
    temporary = destination.with_name(destination.name + f".{os.getpid()}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(temporary, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, destination)
        temporary.unlink()
        directory_fd = os.open(destination.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return hashlib.sha256(raw).hexdigest()


def evaluate_and_record_hf_causal_lm(
    connection: Any,
    batches: Iterable[dict[str, Any]],
    *,
    evaluation_id: str,
    checkpoint_path: Path,
    checkpoint_step: int,
    suite_path: Path,
    evaluation_config_path: Path,
    metrics_path: Path,
    split: str,
    trace_id: str,
    actor: str,
    recorded_at_utc: str,
) -> dict[str, Any]:
    """Evaluate, immutably publish metrics, and append the existing hash-bound ledger event."""
    report = evaluate_hf_causal_lm(
        batches, evaluation_id=evaluation_id, checkpoint_path=checkpoint_path,
        suite_path=suite_path, evaluation_config_path=evaluation_config_path, split=split,
    )
    metrics_sha256 = write_hf_evaluation_metrics(report, metrics_path)
    from ..evaluation import record_evaluation_artifact

    event_id = record_evaluation_artifact(
        connection,
        evaluation_id=evaluation_id,
        checkpoint_path=checkpoint_path,
        checkpoint_step=checkpoint_step,
        evaluation_suite_id=report["evaluation_suite_id"],
        evaluation_suite_path=suite_path,
        evaluation_config_path=evaluation_config_path,
        metrics_path=metrics_path,
        split=split,
        trace_id=trace_id,
        actor=actor,
        recorded_at_utc=recorded_at_utc,
    )
    return {"evaluation_id": evaluation_id, "metrics_sha256": metrics_sha256,
            "event_id": event_id, "report": report}
