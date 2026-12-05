#!/usr/bin/env python3
"""Snapshot, retrieve, compile and audit NewEra training-data governance."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import resource
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from newera.nlp_flow.components.research.training.data.governance.policy.access import search_content  # noqa: E402
from newera.nlp_flow.components.research.training.data.governance.policy.contract import (  # noqa: E402
    Purpose,
    ROUTE_BY_PURPOSE,
    decide_access,
    local_reviewer_id,
)
from newera.nlp_flow.components.research.training.data.governance.provenance.snapshot import (  # noqa: E402
    check_snapshot,
    current_snapshot,
)
from newera.nlp_flow.components.research.training.data.governance.runtime.store import GovernanceStore  # noqa: E402
from newera.nlp_flow.components.research.training.data.governance.runtime.retrieval import (  # noqa: E402
    LocalE5Embedder,
    index_embeddings,
    reciprocal_rank_fusion,
    search_hybrid,
)
from newera.nlp_flow.components.research.training.data.governance.runtime.generation import (  # noqa: E402
    LocalEvidenceGenerator,
)
from newera.nlp_flow.components.research.training.data.governance.runtime.gpu import (  # noqa: E402
    require_rocm_cuda0,
)
from newera.nlp_flow.components.research.training.data.governance.runtime.training_snapshot import (  # noqa: E402
    compile_training_snapshot,
)
from newera.nlp_flow.components.research.training.data.governance.routing.tools import (  # noqa: E402
    coverage_report, route_explanation,
)

MANAGER = ROOT / "project/scripts/data/manage_training_data.py"
DB = ROOT / ".data/training_data_catalog/governance.sqlite"
SNAPSHOT = ROOT / ".data/training_data_catalog/governance_snapshot.json"
EMBEDDING_MODEL = ROOT / ".data/training_data_catalog/models/multilingual-e5-small-614241f622f53c4eeff9890bdc4f31cfecc418b3"
EMBEDDING_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
MINILM_RERANKER_MODEL = ROOT / ".data/diagnostics/rag_product_release/q05_minilm_f130f2b/model"
MINILM_RERANKER_TREE_SHA256 = "57210564175a6efcbb36b0434f684b75dc2f9629d440d3197b6b3a8e350b0be3"
MIXEDBREAD_RERANKER_MODEL = ROOT / ".data/diagnostics/rag_product_release/q05_mxbai_b5c6e9d/model"
MODERNBERT_RERANKER_MODEL = ROOT / ".data/diagnostics/rag_product_release/q05_gte_f7481e6/model"
LATEON_RERANKER_MODEL = ROOT / ".data/diagnostics/rag_product_release/q05_lateon_62911e1/model"
GENERATION_MODEL = ROOT / ".data/training_data_catalog/models/qwen2.5-0.5b-instruct-7ae557604adf67be50417f59c2c2f167def9a775"
GENERATION_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def manager_module():
    spec = importlib.util.spec_from_file_location("governance_rag_catalog_manager", MANAGER)
    if spec is None or spec.loader is None:
        raise RuntimeError("catalog manager unavailable")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def read_json(path: Path, *, expected_sha256: str | None = None) -> Any:
    if expected_sha256 is None:
        raw = path.read_bytes()
    else:
        with path.open("rb") as stream:
            raw = stream.read(4 * 1024 * 1024 + 1)
        if len(raw) > 4 * 1024 * 1024:
            raise PermissionError("digest-bound JSON input exceeds its limit")
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise PermissionError("JSON input differs from its recorded digest")
    return json.loads(raw)


def publish_proposal_at_generation(store: GovernanceStore, proposal: dict[str, Any],
                                   output_path: Path, expected_generation: int, *,
                                   authorization_check: Callable[[], None]) -> None:
    """Publish only if generation and live authorization remain valid at the file-replace boundary.

    SQLite serializes the final database checks and filesystem replacement. The external
    authorization profile cannot participate in a cross-filesystem transaction, so callers
    must repeat this check at later compile and training-consumption boundaries as well.
    """
    if proposal.get("store_generation") != expected_generation:
        raise PermissionError("proposal generation does not match its publication fence")
    publish_json_at_generation(
        store, proposal, output_path, expected_generation,
        authorization_check=authorization_check,
    )


def publish_json_at_generation(store: GovernanceStore, payload: dict[str, Any],
                                output_path: Path | None, expected_generation: int, *,
                                authorization_check: Callable[[], None]) -> None:
    """Publish a query result under a brief final generation and authorization fence."""
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        rendered = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        if output_path is not None:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output_path.parent,
                                             prefix=f".{output_path.name}.", suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(rendered)
                stream.flush()
                os.fsync(stream.fileno())
        if store.connection.in_transaction:
            raise RuntimeError("JSON publication requires a clean SQLite transaction boundary")
        store.connection.execute("BEGIN IMMEDIATE")
        try:
            if store.generation() != expected_generation:
                raise PermissionError("governance store changed during candidate retrieval; discard stale result")
            authorization_check()
            if store.generation() != expected_generation:
                raise PermissionError("governance store changed during final authorization; discard stale result")
            if output_path is None:
                print(rendered, end="", flush=True)
            else:
                if temporary is None:
                    raise RuntimeError("JSON staging file was not created")
                os.replace(temporary, output_path)
                temporary = None
            store.connection.commit()
        except BaseException:
            store.connection.rollback()
            raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def latency_summary(values: list[float]) -> dict[str, float | None]:
    """Report nearest-rank percentiles without adding a statistics dependency."""
    if not values:
        return {"count": 0, "p50_ms": None, "p95_ms": None, "max_ms": None}
    ordered = sorted(values)

    def nearest_rank(percentile: float) -> float:
        return ordered[max(0, math.ceil(percentile * len(ordered)) - 1)]

    return {"count": len(values), "p50_ms": round(nearest_rank(0.50), 3),
            "p95_ms": round(nearest_rank(0.95), 3), "max_ms": round(ordered[-1], 3)}


def benchmark_real_retrieval(payload: dict[str, Any], *, state: dict[str, Any],
                             datasets: dict[str, dict[str, Any]], routes: dict[str, dict[str, Any]],
                             embedder: LocalE5Embedder, store: GovernanceStore) -> dict[str, Any]:
    """Measure CPU governance/FTS and mandatory batched ROCm neural retrieval.

    Optional machine-gold fields score exact target chunks and source records. They
    are accepted only as aligned opaque IDs; report output contains hashes and
    per-query outcomes, never query text, chunk IDs, or source payload.
    """
    queries = payload.get("queries")
    repetitions = payload.get("repetitions", 5)
    limit = payload.get("limit", 10)
    if (not isinstance(queries, list) or not queries or len(queries) > 1000
            or not all(isinstance(query, str) and query.strip() for query in queries)):
        raise ValueError("benchmark input needs 1-1000 nonempty query strings")
    if not isinstance(repetitions, int) or not 1 <= repetitions <= 25:
        raise ValueError("benchmark repetitions must be in [1,25]")
    if not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError("benchmark result limit must be in [1,100]")
    gold_chunks = payload.get("gold_chunk_ids")
    gold_records = payload.get("gold_record_ids")
    evaluation_clusters = payload.get("evaluation_clusters")
    if gold_chunks is not None:
        if (not isinstance(gold_chunks, list) or len(gold_chunks) != len(queries)
                or not all(isinstance(item, list) and item
                           and all(isinstance(value, str) and value for value in item)
                           for item in gold_chunks)):
            raise ValueError("machine gold needs a nonempty target-chunk list for every query")
        if (not isinstance(gold_records, list) or len(gold_records) != len(queries)
                or not all(isinstance(item, list) and item
                           and all(isinstance(value, str) and value for value in item)
                           for item in gold_records)):
            raise ValueError("machine gold needs a nonempty target-record list for every query")
        if (not isinstance(evaluation_clusters, list) or len(evaluation_clusters) != len(queries)
                or not all(isinstance(item, dict)
                           and isinstance(item.get("source_family_sha256"), str)
                           and isinstance(item.get("template_id"), str)
                           for item in evaluation_clusters)):
            raise ValueError("machine gold needs source-family and template clusters")
    elif gold_records is not None or evaluation_clusters is not None:
        raise ValueError("machine-gold records and clusters require gold_chunk_ids")
    split_scope = payload.get("split_scope")
    if split_scope is not None and (
        not isinstance(split_scope, list) or not split_scope
        or not all(isinstance(split, str) and split for split in split_scope)
    ):
        raise ValueError("split_scope must be a nonempty list of split names")
    if str(embedder.device) != "cuda:0":
        raise RuntimeError("retrieval benchmark requires the encoder to execute on ROCm cuda:0")
    if store.generation() != state["governance_database"]["generation"]:
        raise PermissionError("governance store changed after the retrieval benchmark snapshot was checked")

    purpose = Purpose.AUDIT_CONTENT_REVIEW
    reviewer_id = local_reviewer_id()
    decision_started = time.perf_counter()
    decisions = []
    for record in store.searchable_records(set(datasets)):
        if split_scope is not None and record["split"] not in split_scope:
            continue
        dataset = datasets[record["dataset_id"]]
        scoped = {**record, "content_access": dataset.get("content_access"),
                  "dataset_access_valid_until": dataset.get("access_valid_until")}
        decisions.append(decide_access(
            scoped, routes, purpose, split=record["split"], reviewer_id=reviewer_id,
        ))
    decision_elapsed_ms = (time.perf_counter() - decision_started) * 1000
    allowed_record_ids = {decision.record_id for decision in decisions if decision.allowed}
    denied_count = sum(not decision.allowed for decision in decisions)
    if not allowed_record_ids:
        raise PermissionError("retrieval benchmark has no records authorized for audit review")
    store.record_access_decisions(decisions, query="[governance retrieval benchmark]")
    request_hash = hashlib.sha256(json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()

    fts_batch_latencies: list[float] = []
    encode_batch_latencies: list[float] = []
    dense_batch_latencies: list[float] = []
    fusion_latencies: list[float] = []
    hybrid_batch_latencies: list[float] = []
    result_counts = {"fts": 0, "dense": 0, "hybrid": 0, "citationless_hybrid": 0,
                     "scope_violations": 0}
    quality_rows: list[dict[str, Any]] = []
    sample_count = 0
    process_cpu_started = time.process_time()
    import torch

    device = embedder.device
    dense_search_device = "cuda:0"
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    # Warm the encoder and GPU-resident matrix outside measured repeats.
    warmup_vectors = embedder.encode_queries_device(queries[:min(len(queries), embedder.batch_size)])
    warmup_started = time.perf_counter()
    warmup_dense = store.search_embeddings_batch(
        warmup_vectors, decisions=decisions, purpose=purpose,
        model_revision=embedder.model_revision, limit=limit, device=dense_search_device,
    )
    dense_cache_build_ms = (time.perf_counter() - warmup_started) * 1000
    if not warmup_dense or not any(warmup_dense):
        raise RuntimeError("mandatory ROCm dense warmup returned no authorized candidates")
    parity_count = min(3, len(queries))
    parity_fts_batch = store.search_batch(
        queries[:parity_count], decisions=decisions, purpose=purpose, limit=limit,
    )
    parity_fts_scalar = [
        store.search(query, decisions=decisions, purpose=purpose, limit=limit)
        for query in queries[:parity_count]
    ]
    parity_dense_scalar = [
        store.search_embeddings(
            warmup_vectors[index], decisions=decisions, purpose=purpose,
            model_revision=embedder.model_revision, limit=limit, device=dense_search_device,
        )
        for index in range(parity_count)
    ]
    batch_scalar_parity = {
        "query_count": parity_count,
        "fts_exact_chunk_order_matches": sum(
            [hit["id"] for hit in batch] == [hit["id"] for hit in scalar]
            for batch, scalar in zip(parity_fts_batch, parity_fts_scalar, strict=True)
        ),
        "dense_exact_chunk_order_matches": sum(
            [hit["id"] for hit in batch] == [hit["id"] for hit in scalar]
            for batch, scalar in zip(warmup_dense[:parity_count], parity_dense_scalar, strict=True)
        ),
        "comparison_device": "cuda:0 for dense; CPU SQLite FTS for lexical",
    }
    if (batch_scalar_parity["fts_exact_chunk_order_matches"] != parity_count
            or batch_scalar_parity["dense_exact_chunk_order_matches"] != parity_count):
        raise RuntimeError("batched and scalar retrieval paths disagree on the parity queries")
    # Discard warmup counters, then collect CUDA event timings for measured work only.
    embedder.device_execution_report()
    store.dense_device_execution_report()
    embedder.enable_device_telemetry()
    store.enable_dense_gpu_telemetry()
    torch.cuda.reset_peak_memory_stats(device)

    # Query encoding and exact dense ranking run as batches. The CPU handles only
    # authorization, SQLite/FTS, metadata joins, citation checks, and RRF fusion.
    measured_started = time.perf_counter()
    process_cpu_started = time.process_time()
    for repetition_index in range(repetitions):
        if store.generation() != state["governance_database"]["generation"]:
            raise PermissionError("store generation changed during retrieval benchmark")
        sample_started = time.perf_counter()
        stage_started = time.perf_counter()
        query_vectors = embedder.encode_queries_device(queries)
        torch.cuda.synchronize(device)
        encode_batch_latencies.append((time.perf_counter() - stage_started) * 1000)
        stage_started = time.perf_counter()
        dense_batch = store.search_embeddings_batch(
            query_vectors, decisions=decisions, purpose=purpose,
            model_revision=embedder.model_revision, limit=limit, device=dense_search_device,
        )
        torch.cuda.synchronize(device)
        dense_batch_latencies.append((time.perf_counter() - stage_started) * 1000)
        if len(dense_batch) != len(queries):
            raise RuntimeError("batched GPU dense result count does not match query count")
        stage_started = time.perf_counter()
        lexical_batch = []
        for offset in range(0, len(queries), 100):
            lexical_batch.extend(store.search_batch(
                queries[offset:offset + 100], decisions=decisions,
                purpose=purpose, limit=limit,
            ))
        fts_batch_latencies.append((time.perf_counter() - stage_started) * 1000)
        if len(lexical_batch) != len(queries):
            raise RuntimeError("authorized FTS batch result count does not match query count")
        hybrid_batch = []
        for query, lexical, dense in zip(queries, lexical_batch, dense_batch, strict=True):
            stage_started = time.perf_counter()
            hybrid = reciprocal_rank_fusion(lexical, dense, limit=limit)
            fusion_latencies.append((time.perf_counter() - stage_started) * 1000)
            hybrid_batch.append(hybrid)
            if any(hit.get("record_stable_id") not in allowed_record_ids
                   for hit in [*lexical, *dense, *hybrid]):
                result_counts["scope_violations"] += 1
            result_counts["fts"] += int(bool(lexical))
            result_counts["dense"] += int(bool(dense))
            result_counts["hybrid"] += int(bool(hybrid))
            result_counts["citationless_hybrid"] += sum("citation" not in hit for hit in hybrid)
        if gold_chunks is not None and repetition_index == 0:
            for index, (lexical, dense, hybrid) in enumerate(
                zip(lexical_batch, dense_batch, hybrid_batch, strict=True),
            ):
                target_chunks = set(gold_chunks[index])
                target_records = set(gold_records[index])
                methods = {"fts": lexical, "dense": dense, "hybrid": hybrid}
                method_metrics = {}
                for method, hits in methods.items():
                    chunk_ranks = [rank for rank, hit in enumerate(hits, 1)
                                   if hit.get("id") in target_chunks]
                    record_ranks = [rank for rank, hit in enumerate(hits, 1)
                                    if hit.get("record_stable_id") in target_records]
                    method_metrics[method] = {
                        "target_chunk_hit_at_1": int(bool(chunk_ranks and chunk_ranks[0] <= 1)),
                        "target_chunk_hit_at_5": int(bool(chunk_ranks and chunk_ranks[0] <= 5)),
                        "target_chunk_hit_at_10": int(bool(chunk_ranks and chunk_ranks[0] <= 10)),
                        "target_chunk_reciprocal_rank_at_10": (
                            1.0 / chunk_ranks[0] if chunk_ranks and chunk_ranks[0] <= 10 else 0.0
                        ),
                        "target_record_hit_at_5": int(bool(record_ranks and record_ranks[0] <= 5)),
                    }
                quality_rows.append({
                    "query_sha256": hashlib.sha256(queries[index].encode("utf-8")).hexdigest(),
                    "source_family_sha256": evaluation_clusters[index]["source_family_sha256"],
                    "template_id": evaluation_clusters[index]["template_id"],
                    "methods": method_metrics,
                })
        sample_count += len(queries)
        hybrid_batch_latencies.append((time.perf_counter() - sample_started) * 1000)

    if store.generation() != state["governance_database"]["generation"]:
        raise PermissionError("store generation changed before retrieval benchmark completion")
    encoder_execution = embedder.device_execution_report()
    dense_execution = store.dense_device_execution_report()
    expected_encoder_batches = math.ceil(len(queries) / embedder.batch_size) * repetitions
    if (encoder_execution["actual_model_device"] != "cuda:0"
            or encoder_execution["forward_batches"] != expected_encoder_batches
            or encoder_execution["forward_examples"] != len(queries) * repetitions
            or encoder_execution["measured_gpu_forward_ms"] <= 0
            or dense_execution["matrix_multiply_and_topk_batches"] != repetitions
            or dense_execution["query_vectors_scored"] != len(queries) * repetitions
            or dense_execution["measured_gpu_dense_ms"] <= 0):
        raise RuntimeError("mandatory GPU execution telemetry did not confirm all measured neural work")
    accelerator_memory = {
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }
    if accelerator_memory["peak_allocated_bytes"] <= 0:
        raise RuntimeError("ROCm benchmark completed without observed GPU memory allocation")
    model_revision = embedder.model_revision
    authorized_scope = store._authorized_record_ids(decisions, purpose.value)
    store._set_authorized_scope(authorized_scope)
    authorized_chunk_count = int(store.connection.execute(
            "SELECT count(*) FROM chunks c JOIN records r ON r.id=c.record_stable_id "
            "JOIN governance_authorized_scope s ON s.record_id=c.record_stable_id "
            "AND s.dataset_id=c.dataset_id AND s.split=c.split "
            "WHERE c.revoked=0 AND r.revoked=0 AND length(trim(c.content))>0"
        ).fetchone()[0])
    embedding_count = int(store.connection.execute(
        "SELECT count(*) FROM chunk_embeddings e JOIN chunks c ON c.id=e.chunk_id "
        "JOIN records r ON r.id=c.record_stable_id "
        "JOIN governance_authorized_scope s ON s.record_id=c.record_stable_id "
        "AND s.dataset_id=c.dataset_id AND s.split=c.split "
        "WHERE e.model_revision=? AND c.revoked=0 AND r.revoked=0", (model_revision,),
    ).fetchone()[0])
    total_embedding_count = int(store.connection.execute(
        "SELECT count(*) FROM chunk_embeddings WHERE model_revision=?", (model_revision,),
    ).fetchone()[0])
    chunk_count = int(store.connection.execute("SELECT count(*) FROM chunks WHERE revoked=0").fetchone()[0])
    record_count = int(store.connection.execute("SELECT count(*) FROM records WHERE revoked=0").fetchone()[0])
    return {
        "schema_version": "newera-real-governance-retrieval-benchmark-v3",
        "status": "pass" if result_counts["scope_violations"] == 0
        and result_counts["citationless_hybrid"] == 0 else "fail",
        "snapshot_id": state["snapshot_id"],
        "registry_sha256": state["registry_sha256"],
        "store_generation": store.generation(),
        "scope": purpose.value,
        "split_scope": sorted(split_scope) if split_scope is not None else "all_authorized_splits",
        "reviewer_identity_bound": True,
        "records_in_store": record_count,
        "chunks_in_store": chunk_count,
        "authorized_nonempty_chunks": authorized_chunk_count,
        "embedded_chunks_for_model": embedding_count,
        "total_embeddings_for_model": total_embedding_count,
        "embedding_coverage": round(embedding_count / max(authorized_chunk_count, 1), 6),
        "embedding_coverage_scope": "active nonempty chunks in the effective authorized split scope",
        "model_revision": model_revision,
        "device": str(embedder.device),
        "dense_search_device": dense_search_device,
        "dense_search_algorithm": "batched_rocm_exact_cosine_stable_gpu_top_k_payload_fetch",
        "gpu_execution_required": True,
        "cpu_neural_fallback": False,
        "authorization_decision_count": len(decisions),
        "authorized_record_count": len(allowed_record_ids),
        "denied_record_count": denied_count,
        "authorization_decision_build_ms": round(decision_elapsed_ms, 3),
        "query_count": len(queries),
        "unique_query_count": len(set(queries)),
        "measurement_count": sample_count,
        "repetitions": repetitions,
        "encode_batch_size": embedder.batch_size,
        "dense_cache_build_ms": round(dense_cache_build_ms, 3),
        "result_limit": limit,
        "benchmark_request_sha256": request_hash,
        "query_provenance": payload.get("query_provenance"),
        "query_hashes": [hashlib.sha256(query.encode("utf-8")).hexdigest() for query in queries],
        "batch_scalar_parity": batch_scalar_parity,
        "retrieval_latency_ms": {
            "fts_batch": latency_summary(fts_batch_latencies),
            "query_embedding_batch": latency_summary(encode_batch_latencies),
            "dense_search_batch": latency_summary(dense_batch_latencies),
            "rrf_fusion": latency_summary(fusion_latencies),
            "hybrid_batch_end_to_end_after_authorization": latency_summary(hybrid_batch_latencies),
        },
        "result_coverage": result_counts,
        "machine_gold_retrieval": ({
            "status": "measured_exact_target_retrieval",
            "query_count": len(quality_rows),
            "gold_kind": "machine-derived exact symbol-definition chunk and source record",
            "per_query_outcomes": quality_rows,
            "human_semantic_review": False,
            "answer_quality_claim": False,
        } if gold_chunks is not None else None),
        "elapsed_seconds": round(time.perf_counter() - measured_started, 3),
        "process_cpu_seconds": round(time.process_time() - process_cpu_started, 3),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "accelerator_memory": accelerator_memory,
        "device_execution": {
            "gpu_required": True,
            "requested_device": "cuda:0",
            "actual_device": torch.cuda.get_device_name(device),
            "rocm_hip_version": str(torch.version.hip),
            "embedding": encoder_execution,
            "dense_search": dense_execution,
            "gpu_kernels_confirmed": True,
            "cpu_fallback_count": 0,
        },
        "measurement_limits": [
            "Audit-content review retrieval only; no record is admitted to a training route.",
            "Latency is measured after one authorization-decision construction; each query revalidates decisions at store boundaries.",
            "SQLite, policy checks, FTS, metadata joins, and result fusion remain CPU control-plane work.",
            "This benchmark measures retrieval and citation presence, not answer correctness or training utility.",
        ],
    }


def ensure_fresh(kgraph_root: Path | None, *, snapshot_path: Path | None = None,
                 request_payload: dict[str, Any] | None = None, model_path: Path | None = None,
                 expected_snapshot_sha256: str | None = None) -> dict[str, Any]:
    selected = SNAPSHOT if snapshot_path is None else snapshot_path
    if not selected.is_file():
        raise PermissionError("governance index has no current snapshot; run governance_snapshot.py build")
    stored = read_json(selected, expected_sha256=expected_snapshot_sha256)
    from newera.nlp_flow.components.research.training.data.governance.product.catalog.scoped_snapshot import (
        SCHEMA, build_scoped_snapshot, validate_scoped_request,
    )

    if isinstance(stored, dict) and stored.get("schema") == SCHEMA:
        if not isinstance(request_payload, dict) or model_path is None:
            raise PermissionError("scoped snapshot is only valid for an explicit train/audit query")
        validate_scoped_request(stored, request_payload, model_path=model_path, root=ROOT, max_records=100)
        scope = stored["scope"]
        current = build_scoped_snapshot(ROOT, DB, dataset_ids=scope["dataset_ids"], record_ids=scope["record_ids"])
        if stored.get("snapshot_id") != current["snapshot_id"]:
            raise PermissionError("scoped governance snapshot is stale")
        return current
    from newera.nlp_flow.components.research.training.data.governance.product.catalog.snapshot_worker import (
        _guard_legacy_builder,
    )

    _guard_legacy_builder()
    current = current_snapshot(kgraph_root=kgraph_root)
    freshness = check_snapshot(stored, current=current)
    if freshness["status"] != "fresh":
        raise PermissionError("governance index has no current snapshot; run governance_snapshot.py build")
    return current


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("query", "answer", "embed", "benchmark-retrieval", "propose", "freeze-pool", "compile", "consume", "revoke", "grant-local",
                                           "review-enqueue", "review-decide", "review-list", "audit"))
    parser.add_argument("--input", type=Path, help="proposal, run event, revocation, or query JSON")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--snapshot", type=Path, help="select a staged governance snapshot instead of the default")
    parser.add_argument("--control-fts", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--input-sha256", help=argparse.SUPPRESS)
    parser.add_argument("--snapshot-sha256", help=argparse.SUPPRESS)
    parser.add_argument("--retry-of", help=argparse.SUPPRESS)
    parser.add_argument("--kgraph", type=Path, default=Path("kgraph"))
    parser.add_argument("--reviewer-id", help="declared reviewer identity for audit-content indexing")
    parser.add_argument("--local-authorization-profile", type=Path,
                        help="short-lived, exact-scope user-session profile for local research routes")
    parser.add_argument("--status", choices=("pending", "approved", "rejected", "needs_evidence"))
    parser.add_argument("--model-path", type=Path, default=EMBEDDING_MODEL)
    parser.add_argument("--embedding-profile", choices=("window-mean", "prefix-weighted", "gte-modernbert"),
                        default="window-mean", help="embedding profile for embed and record_hybrid")
    parser.add_argument("--gte-embedding-path", type=Path,
                        help="pinned local GTE ModernBERT embedding snapshot for the gte-modernbert profile")
    parser.add_argument("--reranker", choices=("consensus", "long-context", "modernbert-full", "lateon"),
                        help="select a local reranker for record_hybrid")
    parser.add_argument("--extra-rerank-candidates", type=int, default=0,
                        help="append this many distinct records from the existing branches for reranking")
    parser.add_argument("--minilm-reranker-path", type=Path, default=MINILM_RERANKER_MODEL)
    parser.add_argument("--mixedbread-reranker-path", type=Path, default=MIXEDBREAD_RERANKER_MODEL)
    parser.add_argument("--modernbert-reranker-path", type=Path, default=MODERNBERT_RERANKER_MODEL)
    parser.add_argument("--lateon-reranker-path", type=Path, default=LATEON_RERANKER_MODEL)
    parser.add_argument("--deep-lateon-depth", type=int, choices=range(1501), default=0, metavar="0..1500",
                        help="score this many distinct authorized vector records before selecting output evidence")
    parser.add_argument("--device", default="cuda:0",
                        help="mandatory ROCm device for all embedding and dense-search math")
    parser.add_argument("--encode-batch-size", type=int, default=16,
                        help="maximum passages per embedding forward batch")
    parser.add_argument("--write-batch-size", type=int, default=2048,
                        help="maximum chunks per atomic embedding-store transaction")
    parser.add_argument("--progress-every", type=int, default=4096,
                        help="persist and print indexing progress after this many chunks")
    parser.add_argument("--max-chunks", type=int,
                        help="cap this embed run for bounded indexing; omitted means all remaining chunks")
    return parser


def _record_embedder(args: argparse.Namespace) -> LocalE5Embedder:
    if args.embedding_profile == "gte-modernbert":
        from newera.nlp_flow.components.research.training.data.governance.product.index.dense_profiles.modernbert import (
            ModernBertEmbedder,
        )

        return ModernBertEmbedder(args.gte_embedding_path, device=args.device, batch_size=args.encode_batch_size)
    encoder = LocalE5Embedder
    if args.embedding_profile == "prefix-weighted":
        from newera.nlp_flow.components.research.training.data.governance.product.index.dense_profiles import (
            PrefixWeightedE5Embedder,
        )

        encoder = PrefixWeightedE5Embedder
    return encoder(args.model_path, model_revision=EMBEDDING_REVISION, device=args.device,
                   batch_size=args.encode_batch_size)


def _lateon_encoder(args: argparse.Namespace) -> Any:
    from newera.nlp_flow.components.research.training.data.governance.product.index.reranking.models import (
        late_interaction,
    )

    return late_interaction.LateOnEncoder(args.lateon_reranker_path, device=args.device)


def _record_reranker(args: argparse.Namespace) -> Any:
    if args.reranker == "lateon":
        from newera.nlp_flow.components.research.training.data.governance.product.index.reranking.models.late_interaction.record_reranker import (  # noqa: E501
            LateOnRecordReranker,
        )

        return LateOnRecordReranker(_lateon_encoder(args))
    if args.reranker == "modernbert-full":
        from newera.nlp_flow.components.research.training.data.governance.product.index.reranking.models.long_context import (
            FullPoolModernBertReranker,
            ModernBertCrossEncoderReranker,
        )

        return FullPoolModernBertReranker(ModernBertCrossEncoderReranker(args.modernbert_reranker_path))
    from newera.nlp_flow.components.research.training.data.governance.product.index.reranking import (
        LocalCrossEncoderReranker,
    )
    from newera.nlp_flow.components.research.training.data.governance.product.index.reranking.models import (
        ConsensusCrossEncoderReranker,
        MixedbreadCrossEncoderReranker,
    )

    minilm = LocalCrossEncoderReranker(args.minilm_reranker_path, expected_tree_sha256=MINILM_RERANKER_TREE_SHA256,
                                      batch_size=16)
    consensus = ConsensusCrossEncoderReranker(minilm, MixedbreadCrossEncoderReranker(args.mixedbread_reranker_path))
    if args.reranker == "long-context":
        from newera.nlp_flow.components.research.training.data.governance.product.index.reranking.models.long_context import (
            LongContextCascadeReranker,
            ModernBertCrossEncoderReranker,
        )

        return LongContextCascadeReranker(consensus, ModernBertCrossEncoderReranker(args.modernbert_reranker_path))
    return consensus


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    args.device = args.device.strip().lower()
    if args.action in {"embed", "benchmark-retrieval", "answer"}:
        import torch

        try:
            args.device = str(require_rocm_cuda0(torch, args.device))
        except RuntimeError as error:
            parser.error(str(error))
    return execute(args, parser)


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.deep_lateon_depth and (args.reranker != "lateon" or args.embedding_profile != "gte-modernbert"
                                   or args.extra_rerank_candidates):
        parser.error("--deep-lateon-depth requires --reranker lateon and --embedding-profile gte-modernbert")
    if args.extra_rerank_candidates and not args.reranker:
        parser.error("--extra-rerank-candidates requires --reranker")
    if args.reranker and (args.action != "query" or args.control_fts):
        parser.error("reranking requires a record_hybrid query")
    if args.embedding_profile != "window-mean" and (args.action not in {"embed", "query"} or args.control_fts):
        parser.error(f"{args.embedding_profile} embeddings require embed or a record_hybrid query")
    if (args.embedding_profile == "gte-modernbert") != (args.gte_embedding_path is not None):
        parser.error("the gte-modernbert embedding profile and --gte-embedding-path must be supplied together")
    if args.control_fts:
        if (args.action != "query" or args.snapshot is None or args.input is None or args.output is None
                or any(not isinstance(v, str) or re.fullmatch(r"[0-9a-f]{64}", v) is None
                       for v in (args.input_sha256, args.snapshot_sha256))
                or (args.retry_of is not None and re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", args.retry_of) is None)):
            raise PermissionError("controlled FTS requires a digest-bound scoped query and output")
    elif args.input_sha256 is not None or args.snapshot_sha256 is not None or args.retry_of is not None:
        raise ValueError("input digests are reserved for controlled FTS")
    input_path = args.input if args.input is None or args.input.is_absolute() else ROOT / args.input
    output_path = args.output if args.output is None or args.output.is_absolute() else ROOT / args.output
    kgraph = args.kgraph if (args.kgraph / "epsilongraph").is_dir() else None

    def selected_snapshot(request: dict[str, Any] | None = None) -> dict[str, Any]:
        if args.snapshot is None:
            return ensure_fresh(kgraph)
        path = args.snapshot if args.snapshot.is_absolute() else ROOT / args.snapshot
        stored = read_json(path, expected_sha256=args.snapshot_sha256 if args.control_fts else None)
        if isinstance(stored, dict) and stored.get("schema") == "newera-scoped-audit-snapshot-v1":
            if args.action != "query":
                raise PermissionError("scoped snapshot may only be used for audit queries")
            if args.control_fts:
                scoped_model = ROOT / stored.get("model_path", "")
                return ensure_fresh(kgraph, snapshot_path=path, request_payload=request, model_path=scoped_model,
                                    expected_snapshot_sha256=args.snapshot_sha256)
            return ensure_fresh(kgraph, snapshot_path=path, request_payload=request, model_path=args.model_path)
        if args.control_fts:
            raise PermissionError("controlled FTS requires a scoped audit snapshot")
        return ensure_fresh(kgraph, snapshot_path=path)

    if args.action == "audit":
        from newera.nlp_flow.components.research.training.data.governance.product.catalog.snapshot_worker import (
            _guard_legacy_builder,
        )

        _guard_legacy_builder()
        result = current_snapshot(kgraph_root=kgraph)
        snapshot_path = SNAPSHOT if args.snapshot is None else (
            args.snapshot if args.snapshot.is_absolute() else ROOT / args.snapshot
        )
        if snapshot_path.is_file():
            result["freshness"] = check_snapshot(read_json(snapshot_path), current=result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if args.action == "embed":
        if (args.encode_batch_size < 1 or args.write_batch_size < 1 or args.progress_every < 1
                or (args.max_chunks is not None and args.max_chunks < 1)):
            parser.error("embedding batch sizes, --progress-every, and --max-chunks must be positive")
        state = selected_snapshot()
        inventory, routes, errors = manager_module().build_catalog(
            ROOT / "project/configs/data/training_data_registry.json", verify_hashes=False
        )
        if errors or inventory["registry_sha256"] != state["registry_sha256"]:
            raise PermissionError("catalog changed before embedding index update")
        datasets = {item["id"]: item for item in inventory["datasets"]}
        embedder = _record_embedder(args)
        with GovernanceStore(DB) as store:
            if store.generation() != state["governance_database"]["generation"]:
                raise PermissionError("governance store changed after the embedding snapshot was checked")
            decisions = []
            for record in store.searchable_records(set(datasets)):
                dataset = datasets[record["dataset_id"]]
                scoped = {**record, "content_access": dataset.get("content_access"),
                          "dataset_access_valid_until": dataset.get("access_valid_until")}
                decision = decide_access(
                    scoped, routes, Purpose.AUDIT_CONTENT_REVIEW, split=record["split"],
                    reviewer_id=args.reviewer_id or local_reviewer_id(),
                )
                decisions.append(decision)
            store.record_access_decisions(decisions, query="[governance embedding index]")
            candidates = store.embedding_candidates(model_revision=embedder.model_revision,
                                                    decisions=decisions,
                                                    purpose=Purpose.AUDIT_CONTENT_REVIEW)
            candidate_count = len(candidates)
            if args.max_chunks is not None:
                candidates = candidates[:args.max_chunks]
            started = time.perf_counter()
            embedder.enable_device_telemetry()
            progress: dict[str, Any] = {
                "status": "indexing", "snapshot_id": state["snapshot_id"],
                "starting_store_generation": store.generation(),
                "model_revision": embedder.model_revision, "device": str(embedder.device),
                "purpose": Purpose.AUDIT_CONTENT_REVIEW.value,
                "candidate_chunks_available": candidate_count,
                "run_chunk_limit": args.max_chunks, "chunks_indexed": 0,
                "candidate_chunks_left_after_run": candidate_count,
                "encode_batch_size": args.encode_batch_size,
                "write_batch_size": args.write_batch_size,
                "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "evidence_boundary": "audit-only vector indexing; no training grants or optimizer updates",
            }

            def save_progress(*, status: str) -> None:
                progress["status"] = status
                progress["elapsed_seconds"] = round(time.perf_counter() - started, 3)
                progress["chunks_per_second"] = round(
                    progress["chunks_indexed"] / max(progress["elapsed_seconds"], 1e-9), 3,
                )
                progress["store_generation"] = store.generation()
                progress["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                if output_path:
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
                    temporary.write_text(
                        json.dumps(progress, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
                    )
                    os.replace(temporary, output_path)

            next_progress_at = min(args.progress_every, len(candidates))

            def report_progress(completed: int, total: int) -> None:
                nonlocal next_progress_at
                progress["chunks_indexed"] = completed
                progress["candidate_chunks_left_after_run"] = max(0, candidate_count - completed)
                if completed >= next_progress_at or completed == total:
                    save_progress(status="indexing")
                    print(json.dumps({"status": "indexing", "chunks_indexed": completed,
                                      "candidate_chunks_available": candidate_count,
                                      "chunks_per_second": progress["chunks_per_second"],
                                      "store_generation": progress["store_generation"]}),
                          file=sys.stderr, flush=True)
                    next_progress_at = completed + args.progress_every

            try:
                indexed = index_embeddings(
                    store, candidates, embedder, decisions=decisions,
                    purpose=Purpose.AUDIT_CONTENT_REVIEW,
                    batch_size=args.write_batch_size, progress_callback=report_progress,
                )
            except BaseException as error:
                progress["error_type"] = type(error).__name__
                save_progress(status="interrupted_partial")
                raise
            resulting_generation = store.generation()
            device_execution = embedder.device_execution_report()
            forward_windows = device_execution["forward_windows"]
            forward_batches = device_execution["forward_batches"]
            if candidates and (device_execution["actual_model_device"] != "cuda:0"
                               or device_execution["forward_examples"] != len(candidates)
                               or forward_windows < len(candidates)
                               or not math.ceil(forward_windows / embedder.batch_size) <= forward_batches <= forward_windows
                               or device_execution["measured_gpu_forward_ms"] <= 0):
                raise RuntimeError("embedding index did not confirm mandatory ROCm encoder execution")
            denied = [{"dataset_id": decision.dataset_id, "record_id": decision.record_id,
                       "reason": decision.reason} for decision in decisions if not decision.allowed]
            elapsed_seconds = time.perf_counter() - started
            remaining_after_run = max(0, candidate_count - indexed)
            result = {"status": "indexed_subset_pending" if remaining_after_run else "indexed",
                  "snapshot_id": state["snapshot_id"],
                  "store_generation": resulting_generation,
                  "rebuild_snapshot_required": resulting_generation !=
                  state["governance_database"]["generation"],
                  "model_revision": embedder.model_revision, "device": str(embedder.device),
                  "encode_batch_size": embedder.batch_size,
                  "write_batch_size": args.write_batch_size,
                  "candidate_chunks_available": candidate_count,
                  "run_chunk_limit": args.max_chunks,
                  "chunks_indexed": indexed,
                  "candidate_chunks_left_after_run": remaining_after_run,
                  "elapsed_seconds": round(elapsed_seconds, 3),
                  "chunks_per_second": round(indexed / max(elapsed_seconds, 1e-9), 3),
                  "gpu_execution_required": True, "cpu_neural_fallback": False,
                  "device_execution": device_execution,
                  "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  "purpose": Purpose.AUDIT_CONTENT_REVIEW.value,
                  "denied_datasets": denied}
        rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(rendered, encoding="utf-8")
        else:
            print(rendered, end="")
        return 0
    if args.action == "benchmark-retrieval":
        if input_path is None or output_path is None:
            parser.error("benchmark-retrieval requires --input benchmark.json and --output report.json")
        state = selected_snapshot()
        inventory, routes, errors = manager_module().build_catalog(
            ROOT / "project/configs/data/training_data_registry.json", verify_hashes=False,
        )
        if errors or inventory["registry_sha256"] != state["registry_sha256"]:
            raise PermissionError("catalog changed before retrieval benchmark")
        embedder = LocalE5Embedder(args.model_path, model_revision=EMBEDDING_REVISION,
                                   device=args.device, batch_size=args.encode_batch_size)
        with GovernanceStore(DB) as store:
            result = benchmark_real_retrieval(
                read_json(input_path), state=state,
                datasets={item["id"]: item for item in inventory["datasets"]},
                routes=routes, embedder=embedder, store=store,
            )
        result["gpu_contention_allowed"] = True
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": result["status"], "query_count": result["query_count"],
                          "store_generation": result["store_generation"],
                          "report": str(output_path)}, indent=2))
        return 0 if result["status"] == "pass" else 1
    if args.action == "grant-local":
        if args.local_authorization_profile is None:
            parser.error("grant-local requires --local-authorization-profile")
        state = selected_snapshot()
        profile_path = (args.local_authorization_profile if args.local_authorization_profile.is_absolute()
                        else ROOT / args.local_authorization_profile).resolve()
        with GovernanceStore(DB) as store:
            if store.generation() != state["governance_database"]["generation"]:
                raise PermissionError("governance store changed after grant profile was checked")
            result = store.install_local_research_route_grant(
                profile_path=profile_path, created=datetime.now(UTC).isoformat(timespec="seconds")
            )
        print(json.dumps({**result, "snapshot_id_before_grant": state["snapshot_id"],
                          "snapshot_rebuild_required": True}, ensure_ascii=False, indent=2))
        return 0
    if args.action == "propose":
        if input_path is None or output_path is None:
            parser.error("propose requires --input request.json and --output proposal.json")
        state = selected_snapshot()
        inventory, routes, errors = manager_module().build_catalog(
            ROOT / "project/configs/data/training_data_registry.json", verify_hashes=False,
            local_authorization_profile=args.local_authorization_profile,
        )
        if errors or inventory["registry_sha256"] != state["registry_sha256"]:
            raise PermissionError("catalog changed while preparing training candidates")
        request = read_json(input_path)
        route_id = request.get("route")
        if not isinstance(route_id, str) or route_id not in routes:
            raise ValueError("propose requires a registered target route")
        purpose_by_route = {route: purpose for purpose, route in ROUTE_BY_PURPOSE.items()}
        if route_id not in purpose_by_route:
            raise PermissionError("route has no training purpose and cannot produce a training proposal")
        query = request.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("propose requires a nonempty retrieval query")
        retrieval_limit = request.get("limit", 100)
        if (not isinstance(retrieval_limit, int) or isinstance(retrieval_limit, bool)
                or not 1 <= retrieval_limit <= 100):
            raise ValueError("propose limit must be an integer in [1,100]")
        purpose = Purpose.TRAINING_SELECTION
        datasets = {item["id"]: item for item in inventory["datasets"]}
        with GovernanceStore(DB) as store:
            available = store.training_records()
            candidates = [record for record in available.values()
                          if record.get("dataset_id") in datasets]
            candidate_ids = sorted(record["id"] for record in candidates)
            if store.generation() != state["governance_database"]["generation"]:
                raise PermissionError("governance store changed after the candidate snapshot was checked")
            retrieval_method = request.get("retrieval", "fts")
            retrieval_args = {"datasets": datasets, "routes": routes, "purpose": purpose,
                              "splits": {dataset_id: "train" for dataset_id in datasets},
                              "task_route": route_id, "limit": retrieval_limit}
            model_revision = None
            if retrieval_method == "hybrid":
                embedder = LocalE5Embedder(args.model_path, model_revision=EMBEDDING_REVISION,
                                           device=args.device, batch_size=args.encode_batch_size)
                model_revision = embedder.model_revision
                hits, decisions = search_hybrid(store, query, embedder=embedder, **retrieval_args)
            elif retrieval_method == "fts":
                hits, decisions = search_content(store, query, **retrieval_args)
            else:
                raise ValueError("proposal retrieval must be fts or hybrid")
            hit_ids = {hit["record_stable_id"] for hit in hits}
            proposal = {
                "route": route_id, "purpose": purpose_by_route[route_id].value,
                "candidate_ids": candidate_ids,
                "records": [{"id": record_id, "sampling_weight": 1.0}
                            for record_id in sorted(hit_ids)],
                "plan": request.get("plan"),
                "tokenizer_path": request.get("tokenizer_path"),
                "preprocessing_path": request.get("preprocessing_path"),
                "retrieval": {"query_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
                              "method": retrieval_method,
                              "limit": retrieval_limit, "model_revision": model_revision,
                              "candidate_hits": hits,
                              "denied_or_excluded": [{"record_id": decision.record_id,
                                                      "dataset_id": decision.dataset_id,
                                                      "reason": decision.reason}
                                                     for decision in decisions if not decision.allowed]},
                "governance_snapshot_id": state["snapshot_id"],
                "store_generation": state["governance_database"]["generation"],
                "registry_sha256": inventory["registry_sha256"],
            }
            proposal["status"] = "proposal_ready" if hit_ids else "no_authorized_candidates"
            selected_decisions = [decision for decision in decisions if decision.record_id in hit_ids]

            def recheck_selected_records() -> None:
                authorized = store._authorized_record_ids(selected_decisions, purpose.value)
                if not hit_ids.issubset(authorized):
                    raise PermissionError("proposal contains records outside the current authorized scope")

            publish_proposal_at_generation(
                store, proposal, output_path, state["governance_database"]["generation"],
                authorization_check=recheck_selected_records,
            )
        print(json.dumps({"status": proposal["status"], "candidate_count": len(candidate_ids),
                          "selected_count": len(proposal["records"]), "path": str(output_path)},
                         ensure_ascii=False, indent=2))
        return 0

    if args.action == "freeze-pool":
        if input_path is None or output_path is None:
            parser.error("freeze-pool requires --input request.json and --output pool_proposal.json")
        if args.local_authorization_profile is None:
            parser.error("freeze-pool requires --local-authorization-profile")
        state = selected_snapshot()
        profile_path = (args.local_authorization_profile if args.local_authorization_profile.is_absolute()
                        else ROOT / args.local_authorization_profile).resolve()
        inventory, routes, errors = manager_module().build_catalog(
            ROOT / "project/configs/data/training_data_registry.json", verify_hashes=False,
            local_authorization_profile=profile_path,
        )
        if errors or inventory["registry_sha256"] != state["registry_sha256"]:
            raise PermissionError("catalog or local route changed before pool compilation")
        request = read_json(input_path)
        route_id = request.get("route")
        dataset_id = request.get("dataset_id")
        query = request.get("query")
        retrieval_limit = request.get("retrieval_limit", 100)
        target_tokens = request.get("target_tokens_per_run", 262144)
        if (route_id != "causal_pretraining" or dataset_id != "nlp_code_engineering_pilot_v5"
                or not isinstance(query, str) or not query.strip()
                or not isinstance(retrieval_limit, int) or not 1 <= retrieval_limit <= 100
                or target_tokens != 262144):
            raise ValueError("freeze-pool request must match the exact RAG4 route, dataset, query and token budget")
        profile_scope = (inventory.get("local_authorization") or {}).get("scope", {})
        if (profile_scope.get("dataset_id") != dataset_id or profile_scope.get("route") != route_id
                or profile_scope.get("training_run_authorized") is not True):
            raise PermissionError("local authorization profile does not bind the requested pool")
        preprocessing_path = request.get("preprocessing_path")
        tokenizer_path = request.get("tokenizer_path")
        if not isinstance(preprocessing_path, str) or not isinstance(tokenizer_path, str):
            raise ValueError("freeze-pool must bind tokenizer and preprocessing artifacts")
        dataset = next(item for item in inventory["datasets"] if item["id"] == dataset_id)
        datasets = {dataset_id: dataset}
        with GovernanceStore(DB) as store:
            if store.generation() != state["governance_database"]["generation"]:
                raise PermissionError("governance store changed after the pool snapshot was checked")
            available = store.training_records()
            pool_records = sorted(
                (row for row in available.values()
                 if row.get("dataset_id") == dataset_id and row.get("split") == "train"
                 and row.get("usage") == "training"
                 and Purpose.CAUSAL_PRETRAINING.value in row.get("allowed_uses", [])),
                key=lambda row: row["id"],
            )
            if not pool_records:
                raise PermissionError("current local route has no authorized train records")
            pool_ids = [row["id"] for row in pool_records]
            embedder = LocalE5Embedder(args.model_path, model_revision=EMBEDDING_REVISION,
                                       device=args.device, batch_size=args.encode_batch_size)
            hits, decisions = search_hybrid(
                store, query, datasets=datasets, routes=routes,
                purpose=Purpose.TRAINING_SELECTION, splits={dataset_id: "train"},
                task_route=route_id, limit=retrieval_limit, embedder=embedder,
            )
            allowed_ids = {decision.record_id for decision in decisions if decision.allowed}
            if not set(pool_ids) <= allowed_ids:
                raise PermissionError("not every frozen pool row passed current route/use authorization")
            pool_id_set = set(pool_ids)
            pool_decisions = [decision for decision in decisions if decision.record_id in pool_id_set]
            ranked_records = []
            seen_ranked: set[str] = set()
            for hit in hits:
                record_id = hit.get("record_stable_id")
                if record_id in seen_ranked or record_id not in pool_id_set:
                    continue
                ranked_records.append({
                    "record_id": record_id,
                    "rank": len(ranked_records) + 1,
                    "evidence_chunk_id": hit["id"],
                    "evidence_chunk_sha256": hit["content_sha256"],
                })
                seen_ranked.add(record_id)
                if len(ranked_records) >= retrieval_limit:
                    break
            if not ranked_records:
                raise PermissionError("the frozen route pool has no RAG-ranked records")
            if store.generation() != state["governance_database"]["generation"]:
                raise PermissionError("governance store changed during pool ranking")
            pool_sha256 = hashlib.sha256(json.dumps(
                pool_ids, separators=(",", ":")
            ).encode("utf-8")).hexdigest()
            proposal = {
                "schema_version": "newera-governed-adaptive-pool-proposal-v1",
                "status": "pool_ready_for_compile", "route": route_id,
                "purpose": Purpose.CAUSAL_PRETRAINING.value,
                "candidate_ids": pool_ids, "candidate_pool_ids_sha256": pool_sha256,
                "records": [{"id": record_id, "sampling_weight": 1.0} for record_id in pool_ids],
                "plan": {
                    "seed": 19, "max_tokens": target_tokens, "max_examples": len(pool_ids),
                    "max_exposures": 1, "packing": {"sequence_length": 512,
                    "strategy": "record_boundary"}, "sampler_version": "weighted-cyclic-v1",
                },
                "tokenizer_path": tokenizer_path, "preprocessing_path": preprocessing_path,
                "governance_snapshot_id": state["snapshot_id"], "store_generation": store.generation(),
                "local_authorization": {
                    "kind": "user_session_instruction_not_external_signature",
                    "profile_sha256": inventory["local_authorization"]["profile_sha256"],
                    "valid_until_utc": inventory["local_authorization"]["valid_until_utc"],
                    "external_checkpoint_or_model_release": False,
                },
                "static_rag_ranking": {
                    "query_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
                    "method": "hybrid", "model_revision": embedder.model_revision,
                    "governance_snapshot_id": state["snapshot_id"],
                    "store_generation": store.generation(), "candidate_ids_sha256": pool_sha256,
                    "ranked_records": ranked_records,
                    "unranked_policy": "remaining eligible train records stay in the pool with deterministic uniform fallback",
                },
                "pool_source": "all currently authorized nlp_code_engineering_pilot_v5 train rows",
                "pool_count": len(pool_ids), "ranked_count": len(ranked_records),
                "candidate_selection_by_rag": False,
            }

            def recheck_pool_authorization() -> None:
                live_authorized = store._authorized_record_ids(
                    pool_decisions, Purpose.TRAINING_SELECTION.value,
                )
                if not pool_id_set.issubset(live_authorized):
                    raise PermissionError("frozen pool changed outside the current authorized route scope")

            publish_proposal_at_generation(
                store, proposal, output_path, state["governance_database"]["generation"],
                authorization_check=recheck_pool_authorization,
            )
        print(json.dumps({"status": "pool_ready_for_compile", "pool_count": len(pool_ids),
                          "ranked_count": len(ranked_records), "pool_sha256": pool_sha256,
                          "path": str(output_path)}, ensure_ascii=False, indent=2))
        return 0

    if args.action == "compile":
        if input_path is None or output_path is None:
            parser.error("compile requires --input proposal.json and --output snapshot.json")
        state = selected_snapshot()
        registry = ROOT / "project/configs/data/training_data_registry.json"
        if args.local_authorization_profile is None:
            parser.error("compile requires --local-authorization-profile for the local pilot route")
        inventory, routes, errors = manager_module().build_catalog(
            registry, verify_hashes=False,
            local_authorization_profile=args.local_authorization_profile,
        )
        if errors:
            raise RuntimeError(f"catalog audit failed: {errors[:8]}")
        if inventory["registry_sha256"] != state["registry_sha256"]:
            raise PermissionError("catalog changed during snapshot compilation")
        proposal = read_json(input_path)
        local_profile_sha256 = (inventory.get("local_authorization") or {}).get("profile_sha256")
        if local_profile_sha256:
            proposal["local_authorization"] = {
                "kind": "user_session_instruction_not_external_signature",
                "profile_sha256": local_profile_sha256,
                "valid_until_utc": inventory["local_authorization"]["valid_until_utc"],
                "external_checkpoint_or_model_release": False,
            }
        tokenizer_path = Path(proposal.get("tokenizer_path", ""))
        preprocessing_path = Path(proposal.get("preprocessing_path", ""))
        if not tokenizer_path.is_absolute():
            tokenizer_path = ROOT / tokenizer_path
        if not preprocessing_path.is_absolute():
            preprocessing_path = ROOT / preprocessing_path
        with GovernanceStore(DB) as store:
            if store.generation() != state["governance_database"]["generation"]:
                raise PermissionError("governance store changed after the training snapshot was checked")
            retrieval = proposal.get("retrieval")
            hits = retrieval.get("candidate_hits", []) if isinstance(retrieval, dict) else []
            chunk_ids = [hit["id"] for hit in hits if isinstance(hit, dict) and isinstance(hit.get("id"), str)] \
                if isinstance(hits, list) else []
            static_rank = proposal.get("static_rag_ranking")
            if isinstance(static_rank, dict):
                chunk_ids.extend(item["evidence_chunk_id"] for item in static_rank.get("ranked_records", [])
                                 if isinstance(item, dict) and isinstance(item.get("evidence_chunk_id"), str))
            chunk_ids = list(dict.fromkeys(chunk_ids))
            available_records = store.training_records()
            training = compile_training_snapshot(
                proposal, routes=routes, governance_snapshot_id=state["snapshot_id"],
                tokenizer_path=tokenizer_path, preprocessing_path=preprocessing_path,
                available_records=available_records,
                store_generation=state["governance_database"]["generation"],
                available_chunks=store.chunk_lineage(chunk_ids),
            )
            selected_ids = {item["id"] for item in training["records"]}
            selected_decisions = [
                decide_access(
                    available_records[record_id], routes, Purpose.TRAINING_SELECTION,
                    split=available_records[record_id].get("split"),
                    row_allowed_uses=available_records[record_id].get("allowed_uses"),
                    task_route=training["route"],
                )
                for record_id in sorted(selected_ids)
            ]

            def recheck_compiled_snapshot() -> None:
                authorized = store._authorized_record_ids(
                    selected_decisions, Purpose.TRAINING_SELECTION.value,
                )
                if not selected_ids.issubset(authorized):
                    raise PermissionError("compiled snapshot is outside the current authorized route scope")
                store.store_snapshot(
                    training["snapshot_id"], "training", training, training["created_at_utc"],
                    [(item["id"], item["sampling_weight"]) for item in training["records"]],
                )
                store.load_training_snapshot(
                    training["snapshot_id"], current_snapshot_id=state["snapshot_id"],
                )

            publish_json_at_generation(
                store, training, output_path, state["governance_database"]["generation"],
                authorization_check=recheck_compiled_snapshot,
            )
        print(json.dumps({"status": "compiled", "snapshot_id": training["snapshot_id"],
                          "records": training["record_count"], "path": str(output_path)}, indent=2))
        return 0

    if args.action == "review-list":
        state = selected_snapshot()
        with GovernanceStore(DB) as store:
            start_generation = state["governance_database"]["generation"]
            if store.generation() != start_generation:
                raise PermissionError("governance store changed after the query snapshot was checked")
            result = {"snapshot_id": state["snapshot_id"],
                      "reviews": store.list_reviews(status=args.status)}
        rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(rendered, encoding="utf-8")
        else:
            print(rendered, end="")
        return 0

    if input_path is None:
        parser.error(f"{args.action} requires --input")
    payload = read_json(input_path, expected_sha256=args.input_sha256 if args.control_fts else None)
    if args.control_fts and (not isinstance(payload, dict) or payload.get("retrieval") != "fts"):
        raise PermissionError("controlled FTS cannot execute a neural retrieval mode")
    state = selected_snapshot(payload)
    with GovernanceStore(DB) as store:
        start_generation = state["governance_database"]["generation"]
        if store.generation() != start_generation:
            raise PermissionError("governance store changed after the query snapshot was checked")
        if args.action in {"query", "answer"}:
            query_data_version = int(store.connection.execute("PRAGMA data_version").fetchone()[0])
            if payload.get("purpose") == "metadata_discovery":
                raise PermissionError("metadata discovery does not return corpus text")
            registry = ROOT / "project/configs/data/training_data_registry.json"
            if state.get("schema") == "newera-scoped-audit-snapshot-v1":
                from newera.nlp_flow.components.research.training.data.governance.product.catalog.scoped_snapshot import (
                    scoped_catalog,
                )

                inventory, routes = scoped_catalog(ROOT, state["scope"]["dataset_ids"])
                errors = []
            else:
                inventory, routes, errors = manager_module().build_catalog(
                    registry, verify_hashes=False,
                    local_authorization_profile=args.local_authorization_profile,
                )
            if errors or inventory["registry_sha256"] != state["registry_sha256"]:
                raise PermissionError("catalog changed during query")
            from newera.nlp_flow.components.research.training.data.governance.product.search.dependencies import (
                capture_catalog_fence, recheck_catalog_fence,
            )
            catalog_fence = capture_catalog_fence(ROOT, state, inventory)
            datasets = {item["id"]: item for item in inventory["datasets"]}
            allowed_uses = payload.get("row_allowed_uses", {})
            retrieval = payload.get("retrieval", "fts")
            if args.reranker and retrieval != "record_hybrid":
                raise ValueError("reranking requires a record_hybrid query")
            if args.embedding_profile != "window-mean" and retrieval != "record_hybrid":
                raise ValueError(f"{args.embedding_profile} embeddings require a record_hybrid query")
            if args.embedding_profile == "gte-modernbert" and payload.get("query_language") != "en":
                raise ValueError("the gte-modernbert embedding profile requires query_language=en")
            model_revision = None
            if retrieval == "record_hybrid":
                if args.action != "query":
                    raise ValueError("record_hybrid is currently available only for query")
                from newera.nlp_flow.components.research.training.data.governance.product.search import search_records
                retrieval_data_version = int(store.connection.execute("PRAGMA data_version").fetchone()[0])

                loaded_embedders = []

                def load_record_embedder():
                    embedder = _record_embedder(args)
                    loaded_embedders.append(embedder)
                    return embedder

                reranking = {}
                if args.deep_lateon_depth:
                    reranking = {
                        "retrieval_profile": "general_text", "query_language": payload.get("query_language"),
                        "deep_lateon_depth": args.deep_lateon_depth,
                        "deep_lateon_factory": lambda: _lateon_encoder(args),
                    }
                elif args.reranker:
                    from newera.nlp_flow.components.research.training.data.governance.product.search.fusion import (
                        RetrievalPolicy,
                    )

                    reranking = {
                        "reranker_factory": lambda: _record_reranker(args),
                        "query_language": payload.get("query_language"),
                        "extra_rerank_candidates": args.extra_rerank_candidates,
                        "retrieval_policy": RetrievalPolicy(
                            profile_id="general_text", candidate_budget=payload.get("candidate_limit", 50),
                            result_limit=payload.get("limit", 10), branch_weights=(("dense", 0.92), ("lexical", 0.08)),
                            symbol_search=False, symbol_priority="none",
                        ),
                    }
                hits, decisions, search_generation = search_records(
                    store, payload["query"], datasets=datasets, routes=routes,
                    purpose=payload["purpose"], splits=payload.get("splits", {}),
                    row_allowed_uses=allowed_uses, reviewer_id=payload.get("reviewer_id"),
                    task_route=payload.get("task_route"), record_ids=payload.get("record_ids"), limit=payload.get("limit", 10),
                    candidate_limit=payload.get("candidate_limit", 50), embedder_factory=load_record_embedder,
                    **reranking,
                )
                if search_generation != start_generation:
                    raise PermissionError("record search used a different governance generation")
                if (args.embedding_profile != "window-mean" and loaded_embedders
                        and decisions.retrieval_receipt["branch_candidate_counts"]["dense"] == 0):
                    raise RuntimeError(f"no authorized {args.embedding_profile} vectors; build the selected embedding profile first")
                model_revision = loaded_embedders[0].model_revision if loaded_embedders else None
            elif retrieval == "hybrid":
                embedder = LocalE5Embedder(args.model_path, model_revision=EMBEDDING_REVISION,
                                           device=args.device, batch_size=args.encode_batch_size)
                hits, decisions = search_hybrid(
                    store, payload["query"], datasets=datasets, routes=routes,
                    purpose=payload["purpose"], splits=payload.get("splits", {}),
                    row_allowed_uses=allowed_uses, reviewer_id=payload.get("reviewer_id"),
                    task_route=payload.get("task_route"), limit=payload.get("limit", 10),
                    embedder=embedder, record_ids=payload.get("record_ids"),
                )
                model_revision = embedder.model_revision
            elif retrieval == "fts":
                hits, decisions = search_content(
                    store, payload["query"], datasets=datasets, routes=routes,
                    purpose=payload["purpose"], splits=payload.get("splits", {}),
                    row_allowed_uses=allowed_uses, reviewer_id=payload.get("reviewer_id"),
                    task_route=payload.get("task_route"), limit=payload.get("limit", 10),
                    record_ids=payload.get("record_ids"),
                )
            else:
                raise ValueError("retrieval must be fts, hybrid or record_hybrid")
            result = {"snapshot_id": state["snapshot_id"], "hits": hits,
                      "retrieval": retrieval,
                      "model_revision": model_revision,
                      "decisions": [decision.__dict__ for decision in decisions
                                    if retrieval != "record_hybrid" or decision.allowed]}
            if args.reranker:
                result["retrieval_receipt"] = decisions.retrieval_receipt
            task_route = payload.get("task_route")
            if retrieval == "record_hybrid":
                coverage_data_version = None
                integrity_data_version = None
                include_coverage = payload.get("include_index_coverage", False)
                if not isinstance(include_coverage, bool):
                    raise ValueError("include_index_coverage must be boolean")
                if include_coverage:
                    if model_revision is None:
                        raise PermissionError("index coverage requires an authorized scope and a loaded encoder")
                    from newera.nlp_flow.components.research.training.data.governance.product.catalog.inventory import (
                        audit_index_coverage,
                    )

                    coverage_data_version = int(store.connection.execute("PRAGMA data_version").fetchone()[0])
                    result["index_coverage"] = audit_index_coverage(
                        store, decisions=decisions, purpose=payload["purpose"],
                        record_ids=payload.get("record_ids"), model_revision=model_revision,
                    )
                verify_records = payload.get("verify_record_integrity", False)
                if not isinstance(verify_records, bool):
                    raise ValueError("verify_record_integrity must be boolean")
                if verify_records:
                    from newera.nlp_flow.components.research.training.data.governance.product.graph.evidence import (
                        verify_record_digests,
                    )

                    integrity_data_version = int(store.connection.execute("PRAGMA data_version").fetchone()[0])
                    result["record_integrity"] = verify_record_digests(
                        store, hits, decisions=decisions, purpose=payload["purpose"], generation=start_generation,
                    )
                from newera.nlp_flow.components.research.training.data.governance.product.graph.projection import (
                    find_impact, find_paths, project_search_graph,
                )

                graph = project_search_graph(store, hits, decisions=decisions, purpose=payload["purpose"],
                                             generation=start_generation, snapshot_id=state["snapshot_id"],
                                             related_limit=payload.get("graph_related_limit", 0),
                                             include_embeddings=payload.get("graph_include_embeddings", False))
                graph_data_version = graph.pop("_connection_data_version")
                if coverage_data_version is not None and coverage_data_version != graph_data_version:
                    raise PermissionError("database changed between coverage and graph projection")
                if integrity_data_version is not None and integrity_data_version != graph_data_version:
                    raise PermissionError("database changed between record reconstruction and graph projection")
                if retrieval_data_version != graph_data_version:
                    raise PermissionError("database changed between record retrieval and graph projection")
                requested_paths = payload.get("graph_paths", [])
                if not isinstance(requested_paths, list) or len(requested_paths) > 10:
                    raise ValueError("graph_paths must contain at most 10 endpoint pairs")
                paths = []
                for pair in requested_paths:
                    if (not isinstance(pair, dict) or not isinstance(pair.get("source"), str)
                            or not isinstance(pair.get("target"), str)):
                        raise ValueError("graph path endpoints must be strings")
                    paths.append(find_paths(graph, pair["source"], pair["target"], max_hops=pair.get("max_hops", 3)))
                graph["requested_paths"] = paths
                impact_requests = payload.get("graph_impact", [])
                if not isinstance(impact_requests, list) or len(impact_requests) > 10:
                    raise ValueError("graph_impact must contain at most 10 requests")
                impacts = []
                for request in impact_requests:
                    if not isinstance(request, dict) or not isinstance(request.get("source"), str):
                        raise ValueError("graph impact request requires a source node")
                    impacts.append(find_impact(graph, request["source"], max_hops=request.get("max_hops", 3),
                                               max_nodes=request.get("max_nodes", 100)))
                graph["requested_impacts"] = impacts
                result["graph"] = graph
                from newera.nlp_flow.components.research.training.data.governance.product.graph.evidence import verify_spans

                result["span_checks"] = verify_spans(hits, payload.get("verify_spans", []))
                result["tools"] = {}
            else:
                graph_path = ROOT / "project/scripts/data/corpus/query_governance_graph.py"
                graph_spec = importlib.util.spec_from_file_location("governance_rag_graph", graph_path)
                if graph_spec is None or graph_spec.loader is None:
                    raise RuntimeError("governance graph query module unavailable")
                graph_module = importlib.util.module_from_spec(graph_spec)
                graph_spec.loader.exec_module(graph_module)
                graph_inventory = inventory
                if state.get("schema") == "newera-scoped-audit-snapshot-v1":
                    graph_inventory = {**inventory, "registry": "project/configs/data/training_data_registry.json",
                                       "routes": {}, "status": "scoped_partial"}
                graph = graph_module.make_graph(graph_inventory)
                graph_errors = graph_module.validate_graph(graph)
                if graph_errors:
                    raise RuntimeError(f"governance graph is invalid: {graph_errors[:8]}")
                graph_retrieval = graph_module.retrieve(
                    graph, payload.get("question", payload["query"]),
                    limit=min(10, max(1, int(payload.get("limit", 5)))),
                    hops=1,
                )
                tools = {}
                if task_route:
                    tools["route"] = route_explanation(inventory, task_route,
                                                         payload.get("dataset_id"))
                if payload.get("intent") == "coverage":
                    tools["coverage"] = coverage_report(inventory)
                if payload.get("intent") == "checkpoint" and payload.get("checkpoint_id"):
                    tools["checkpoint"] = store.checkpoint_lineage(payload["checkpoint_id"])
                if payload.get("dataset_id") and payload.get("evidence_path_template"):
                    result["evidence_paths"] = graph_module.evidence_paths(
                        graph, payload["dataset_id"], template=payload["evidence_path_template"],
                        gate_name=payload.get("gate"),
                        token_budget=int(payload.get("evidence_token_budget", 1024)),
                        max_paths=int(payload.get("evidence_path_limit", 10)),
                        query=payload.get("question", payload.get("query")),
                    )
                result["graph"] = graph_retrieval
                result["tools"] = tools
            result["trace"] = {
                "actor_id": payload.get("reviewer_id"), "purpose": payload.get("purpose"),
                "task_route": task_route, "split_scope": payload.get("splits", {}),
                "policy_version": decisions[0].policy_version if decisions else None,
                "governance_snapshot_id": state["snapshot_id"],
                "store_generation": store.generation(), "registry_sha256": inventory["registry_sha256"],
                "stages": ([retrieval, "record_scope_authorization", "evidence_assembly"]
                           if retrieval == "record_hybrid" else
                           ["catalog_tools", "graph_metadata_retrieval", retrieval,
                            "record_scope_authorization", "evidence_assembly"]),
                "outcome": ("authorized_evidence_found" if hits else
                            "authorized_no_relevant_records" if any(d.allowed for d in decisions) else
                            "no_authorized_record_scope"),
            }
            if args.action == "answer":
                tool_decision = {
                    "authorized_datasets": sorted(decision.dataset_id for decision in decisions if decision.allowed),
                    "denied_datasets": [{"dataset_id": decision.dataset_id, "reason": decision.reason}
                                        for decision in decisions if not decision.allowed],
                    "snapshot_id": state["snapshot_id"],
                }
                generator = LocalEvidenceGenerator(GENERATION_MODEL, model_revision=GENERATION_REVISION)
                result["answer"] = generator.answer(
                    payload.get("question", payload.get("query", "")),
                    tool_decision=tool_decision, evidence=hits,
                    max_new_tokens=payload.get("max_new_tokens", 256),
                    citation_mode=payload.get("citation_mode", "membership"),
                )
                result["generation_model_revision"] = generator.model_revision
            if store.generation() != start_generation:
                raise PermissionError("governance store changed during query; discard mixed-generation results")
            hit_ids = {hit.get("record_stable_id") for hit in hits
                       if isinstance(hit, dict) and isinstance(hit.get("record_stable_id"), str)}
            if retrieval == "record_hybrid":
                hit_ids.update(node["record_stable_id"] for node in graph["nodes"] if node["kind"] == "record")
            selected_decisions = [decision for decision in decisions if decision.record_id in hit_ids]

            def recheck_query_hits() -> None:
                if int(store.connection.execute("PRAGMA data_version").fetchone()[0]) != query_data_version:
                    raise PermissionError("governance store changed during query; discard stale result")
                recheck_catalog_fence(catalog_fence)
                if retrieval == "record_hybrid":
                    if int(store.connection.execute("PRAGMA data_version").fetchone()[0]) != graph_data_version:
                        raise PermissionError("governance store changed since graph projection")
                authorized = store._authorized_record_ids(selected_decisions, str(payload["purpose"]))
                if not hit_ids.issubset(authorized):
                    raise PermissionError("query result contains records outside the current authorized scope")

            publish_json_at_generation(
                store, result, output_path, start_generation,
                authorization_check=recheck_query_hits,
            )
            return 0
        elif args.action == "consume":
            store.load_training_snapshot(payload["snapshot_id"], current_snapshot_id=state["snapshot_id"])
            event_id = store.record_consumption(
                run_id=payload["run_id"], checkpoint_id=payload.get("checkpoint_id"),
                snapshot_id=payload["snapshot_id"], records=payload["records"],
                step_start=payload.get("step_start"), step_end=payload.get("step_end"),
                state=payload["state"], created=datetime.now(UTC).isoformat(timespec="seconds"),
                current_snapshot_id=state["snapshot_id"],
                attempt_id=payload.get("attempt_id"),
            )
            result = {"status": "recorded", "event_id": event_id}
        elif args.action == "review-enqueue":
            review_id = store.enqueue_review(
                dataset_id=payload["dataset_id"], record_stable_id=payload["record_stable_id"],
                upstream_revision=payload["upstream_revision"], issue=payload["issue"],
                created=datetime.now(UTC).isoformat(timespec="seconds"),
            )
            result = {"status": "queued", "review_id": review_id,
                      "snapshot_id": state["snapshot_id"]}
        elif args.action == "review-decide":
            result = store.decide_review(
                review_id=payload["review_id"], reviewer_id=payload["reviewer_id"],
                decision=payload["decision"], reason=payload["reason"],
                evidence_refs=payload.get("evidence_refs", []), valid_until=payload["valid_until"],
                created=datetime.now(UTC).isoformat(timespec="seconds"),
            )
            result["snapshot_id"] = state["snapshot_id"]
        else:
            if args.action != "revoke":
                raise ValueError(args.action)
            affected = store.revoke(payload["subject_id"], payload["reason"], payload["event_id"],
                                    datetime.now(UTC).isoformat(timespec="seconds"))
            result = {"status": "revoked", "subject_id": payload["subject_id"],
                      "affected_runs": affected,
                      "warning": "This blocks future access; it does not erase information learned by trained weights."}
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
