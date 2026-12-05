"""Independent audit of open-split v3 matched-baseline traces and aggregates."""
from __future__ import annotations

import hashlib
import json
import math
import random
import stat
from collections import defaultdict
from pathlib import Path
from typing import Any

from ....runtime.context import current_runtime_context

from .generator import SCHEMA_VERSION
from .verifier import _safe_path, _verify_task


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_open_tasks(root: Path, manifest: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    tasks: dict[str, dict[str, Any]] = {}
    hashes: dict[str, str] = {}
    families: dict[str, set[str]] = {"train": set(), "validation": set()}
    for split in ("train", "validation"):
        spec = manifest["splits"][split]
        path = _safe_path(root, spec["payload_path"])
        payload = path.read_bytes()
        digest = _sha256(payload)
        if digest != spec.get("sha256"):
            raise ValueError(f"{split} benchmark bytes differ from the frozen manifest")
        hashes[split] = digest
        rows = [json.loads(line) for line in payload.splitlines() if line]
        if len(rows) != spec.get("task_count"):
            raise ValueError(f"{split} task count differs from the benchmark manifest")
        for row in rows:
            if row.get("split") != split or row.get("task_id") in tasks:
                raise ValueError("open benchmark task has a split mismatch or duplicate identity")
            _verify_task(row)
            tasks[row["task_id"]] = row
            families[split].add(row["source_family"])
    if families["train"] & families["validation"]:
        raise ValueError("baseline evaluation input has source-family overlap")
    return tasks, hashes


def _metrics(expected: dict[str, Any], prediction: dict[str, Any]) -> dict[str, Any]:
    fields = tuple(expected)
    answered = [field for field in fields if field in prediction]
    correct = [field for field in answered if prediction[field] == expected[field]]
    return {
        "strict_exact": prediction == expected,
        "required_fields": len(fields),
        "answered_fields": len(answered),
        "correct_fields": len(correct),
    }


def _family_ci(rows: list[dict[str, Any]], *, seed: int, replicates: int) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["source_family"]].append(row)
    names = sorted(groups)
    if not names:
        raise ValueError("family-cluster interval requires at least one source family")
    observed = sum(int(row["metrics"]["strict_exact"]) for row in rows) / len(rows)
    rng = random.Random(seed)
    samples = []
    for _ in range(replicates):
        selected = [rng.choice(names) for _ in names]
        sample = [row for family in selected for row in groups[family]]
        samples.append(sum(int(row["metrics"]["strict_exact"]) for row in sample) / len(sample))
    ordered = sorted(samples)
    low = ordered[min(len(ordered) - 1, round(0.025 * (len(ordered) - 1)))]
    high = ordered[min(len(ordered) - 1, round(0.975 * (len(ordered) - 1)))]
    return {
        "estimate": observed,
        "ci95_low": low,
        "ci95_high": high,
        "source_families": len(names),
        "bootstrap_replicates": replicates,
        "bootstrap_seed": seed,
    }


def _summaries(rows: list[dict[str, Any]], methods: tuple[str, ...], *,
               seed: int, replicates: int) -> dict[str, Any]:
    by_method_split: dict[str, Any] = {}
    by_method_task_split: dict[str, Any] = {}
    by_method: dict[str, Any] = {}
    for method in methods:
        method_rows = [row for row in rows if row["method"] == method]
        exact = sum(int(row["metrics"]["strict_exact"]) for row in method_rows)
        fields = sum(row["metrics"]["required_fields"] for row in method_rows)
        answered = sum(row["metrics"]["answered_fields"] for row in method_rows)
        correct = sum(row["metrics"]["correct_fields"] for row in method_rows)
        by_method[method] = {
            "tasks": len(method_rows), "exact": exact,
            "strict_exact_accuracy": exact / len(method_rows),
            "required_fields": fields, "answered_fields": answered, "correct_fields": correct,
            "field_coverage": answered / fields, "answered_field_accuracy": correct / answered if answered else 0.0,
        }
        for split in ("train", "validation"):
            subset = [row for row in method_rows if row["split"] == split]
            subset_exact = sum(int(row["metrics"]["strict_exact"]) for row in subset)
            subset_fields = sum(row["metrics"]["required_fields"] for row in subset)
            subset_answered = sum(row["metrics"]["answered_fields"] for row in subset)
            subset_correct = sum(row["metrics"]["correct_fields"] for row in subset)
            ci_seed = int(_sha256(f"{seed}:{method}:{split}".encode())[:8], 16)
            by_method_split[f"{method}:{split}"] = {
                "tasks": len(subset), "exact": subset_exact,
                "strict_exact_accuracy": subset_exact / len(subset),
                "required_fields": subset_fields, "answered_fields": subset_answered,
                "correct_fields": subset_correct,
                "field_coverage": subset_answered / subset_fields,
                "answered_field_accuracy": subset_correct / subset_answered if subset_answered else 0.0,
                "family_cluster_ci95": _family_ci(subset, seed=ci_seed, replicates=replicates),
            }
            for task_type in sorted({row["task_type"] for row in subset}):
                task_rows = [row for row in subset if row["task_type"] == task_type]
                task_exact = sum(int(row["metrics"]["strict_exact"]) for row in task_rows)
                key = f"{method}:{task_type}:{split}"
                by_method_task_split[key] = {
                    "tasks": len(task_rows), "exact": task_exact,
                    "strict_exact_accuracy": task_exact / len(task_rows),
                    "source_families": len({row["source_family"] for row in task_rows}),
                }
    return {
        "by_method": by_method,
        "by_method_split": by_method_split,
        "by_method_task_split": by_method_task_split,
    }


def verify_v3_baseline_run(*, benchmark_root: Path, output_root: Path,
                           protocol_path: Path) -> dict[str, Any]:
    """Verify trace integrity, exact open-task coverage, scores, and sealed-split isolation."""
    base = benchmark_root.resolve(strict=True)
    out = output_root.resolve(strict=True)
    runtime = current_runtime_context()
    data_root = runtime.data_root.resolve()
    if not out.is_relative_to(data_root) or output_root.is_symlink():
        raise PermissionError("baseline audit output must be a non-symlink directory under .data")
    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)
    if (protocol.get("schema_version") != "newera-rag7-v3-matched-baseline-protocol-v1"
            or protocol.get("status") != "frozen_before_execution"
            or protocol.get("benchmark_schema") != SCHEMA_VERSION
            or protocol.get("splits") != ["train", "validation"]
            or protocol.get("sealed_final_policy") != "never_open_or_hash"):
        raise PermissionError("v3 baseline verifier requires its frozen open-only protocol")
    methods = tuple(item["id"] for item in protocol.get("methods", []))
    if not methods or len(methods) != len(set(methods)):
        raise ValueError("frozen baseline method identities are malformed")
    repository_root = runtime.require_project_root()
    implementation_paths = {
        "baseline_sha256": Path(__file__).with_name("baselines.py"),
        "runner_sha256": repository_root / "project/scripts/data/corpus/rag7/benchmark_v3/run_matched_baselines.py",
        "verifier_sha256": Path(__file__),
    }
    implementation_hashes = {
        key: _sha256(path.read_bytes()) for key, path in implementation_paths.items()
    }
    if protocol.get("implementation_sha256") != implementation_hashes:
        raise PermissionError("baseline verifier source differs from the frozen implementation hashes")
    tasks, split_hashes = _load_open_tasks(base, json.loads((base / "benchmark_manifest.json").read_text()))
    for split in ("train", "validation"):
        split_tasks = [row for row in tasks.values() if row["split"] == split]
        if (len(split_tasks) != protocol["tasks_per_split"][split]
                or len({row["source_family"] for row in split_tasks})
                != protocol["source_families_per_split"][split]):
            raise ValueError(f"{split} input differs from the frozen task/family counts")
    trace_path = out / "trace.jsonl"
    if (trace_path.is_symlink() or not trace_path.is_file()
            or stat.S_IMODE(trace_path.stat().st_mode) != 0o600):
        raise PermissionError("baseline run lacks its regular trace artifact")
    trace_bytes = trace_path.read_bytes()
    expected_pairs = {(task_id, method) for task_id in tasks for method in methods}
    observed_pairs: set[tuple[str, str]] = set()
    rows: list[dict[str, Any]] = []
    previous = "0" * 64
    for line_number, line in enumerate(trace_bytes.splitlines(), 1):
        event = json.loads(line)
        event_hash = event.pop("event_sha256", None)
        if event.get("sequence") != line_number - 1 or event.get("previous_event_sha256") != previous:
            raise ValueError("baseline trace sequence or hash-chain predecessor is invalid")
        if event_hash != _sha256(_canonical(event)):
            raise ValueError("baseline trace event digest mismatch")
        previous = event_hash
        task_id, method = event.get("task_id"), event.get("method")
        pair = (task_id, method)
        if pair not in expected_pairs or pair in observed_pairs:
            raise ValueError("baseline trace contains an unexpected or duplicate task/method pair")
        observed_pairs.add(pair)
        task = tasks[task_id]
        if any(event.get(field) != task[field] for field in ("split", "source_family", "task_type")):
            raise ValueError("baseline trace task metadata differs from the registered open split")
        prediction = event.get("prediction")
        metrics = event.get("metrics")
        if set(event) & {"question", "events", "graph", "expected", "source_text", "payload"}:
            raise ValueError("baseline trace contains task text or source payload fields")
        if not isinstance(prediction, dict) or metrics != _metrics(task["expected"], prediction):
            raise ValueError("baseline trace metrics do not independently match its prediction and label")
        cost = event.get("cost")
        if (not isinstance(cost, dict)
                or any(type(cost.get(key)) is not int or cost[key] < 0
                       for key in ("retrieved_nodes", "edge_visits", "reasoning_rounds"))
                or not isinstance(cost.get("elapsed_ms_descriptive"), (int, float))
                or not math.isfinite(cost["elapsed_ms_descriptive"])
                or cost["elapsed_ms_descriptive"] < 0):
            raise ValueError("baseline trace has malformed operation counts or descriptive timing")
        rows.append({
            "task_id": task_id, "method": method, "split": task["split"],
            "source_family": task["source_family"], "task_type": task["task_type"],
            "metrics": metrics,
        })
    if observed_pairs != expected_pairs:
        raise ValueError("baseline trace does not contain every registered open task and method")
    if len(rows) != protocol.get("expected_run_count"):
        raise ValueError("baseline trace row count differs from the frozen protocol")

    report_path = out / "report.json"
    run_manifest_path = out / "run_manifest.json"
    for path in (report_path, run_manifest_path):
        if path.is_symlink() or not path.is_file():
            raise PermissionError("baseline output is missing a regular report or run manifest")
    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes)
    run_manifest = json.loads(run_manifest_path.read_bytes())
    if (stat.S_IMODE(out.stat().st_mode) != 0o700
            or any(stat.S_IMODE(path.stat().st_mode) != 0o600 for path in (report_path, run_manifest_path))):
        raise PermissionError("baseline run artifacts must be owner-only")
    expected_summaries = _summaries(
        rows, methods, seed=protocol["bootstrap"]["seed"],
        replicates=protocol["bootstrap"]["replicates"],
    )
    artifact_bindings = {
        "protocol_sha256": _sha256(protocol_bytes),
        "train_payload_sha256": split_hashes["train"],
        "validation_payload_sha256": split_hashes["validation"],
        "trace_sha256": _sha256(trace_bytes),
        "report_sha256": _sha256(report_bytes),
    }
    checks = {
        "run_count_matches": len(rows) == protocol["expected_run_count"],
        "summaries_match": all(report.get(key) == value for key, value in expected_summaries.items()),
        "report_identity_matches": (
            report.get("schema_version") == "newera-rag7-v3-matched-baseline-report-v1"
            and report.get("protocol_sha256") == _sha256(protocol_bytes)
            and report.get("implementation_sha256") == implementation_hashes
            and report.get("input_sha256") == split_hashes
            and report.get("trace_sha256") == _sha256(trace_bytes)
            and report.get("run_count") == len(rows)
            and report.get("task_count") == len(tasks)
            and report.get("method_count") == len(methods)
        ),
        "run_manifest_binds_artifacts": (
            run_manifest.get("schema_version") == "newera-rag7-v3-baseline-run-manifest-v1"
            and run_manifest.get("protocol_sha256") == _sha256(protocol_bytes)
            and run_manifest.get("benchmark_open_split_sha256") == split_hashes
            and run_manifest.get("trace_sha256") == _sha256(trace_bytes)
            and run_manifest.get("report_sha256") == _sha256(report_bytes)
            and run_manifest.get("run_count") == len(rows)
        ),
        "split_family_disjoint": len({row["source_family"] for row in tasks.values()
                                      if row["split"] == "train"}.intersection(
                                          row["source_family"] for row in tasks.values()
                                          if row["split"] == "validation")) == 0,
        "final_payload_opened": run_manifest.get("final_payload_opened") is False,
        "final_payload_hashed": run_manifest.get("final_payload_hashed") is False,
        "final_seed_opened": run_manifest.get("final_seed_opened") is False,
    }
    if not all(checks.values()):
        raise ValueError("v3 baseline independent audit failed one or more contract checks")
    return {
        "status": "pass",
        "schema_version": "newera-rag7-v3-baseline-independent-audit-v1",
        "checks": checks,
        "artifacts": artifact_bindings,
        "method_count": len(methods),
        "task_count": len(tasks),
        "final_content_access": "none_declared; this verifier only opens train and validation payloads",
        "scope_limit": "structured synthetic methods; no natural-language RAG or external agent reproduction",
    }
