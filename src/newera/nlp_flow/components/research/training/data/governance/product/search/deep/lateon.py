"""Exact deep record selection within the live authorization fence."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
from typing import Any, Callable

from ...index.reranking.models.late_interaction import LateOnEncoder, rank_token_evidence
from ...index.reranking.models.late_interaction.lateon import MODEL_REVISION, MODEL_TREE_SHA256
from ....runtime.store import GovernanceStore, _dense_block_topk, _load_dense_index

MAX_DEEP_RECORDS = 1500


def select_deep_records(
    store: GovernanceStore, *, query: str, vector: Any, model_revision: str,
    scope: dict, decisions: list, purpose: str, encoder_factory: Callable[[], LateOnEncoder],
    depth: int, keep: int, fence: Callable[[], None],
) -> tuple[list[dict], dict]:
    """Max-rank distinct records by dense chunks, then score all admitted evidence with LateOn."""
    import torch

    fence()
    store._set_authorized_scope(scope)
    matrix, chunk_ids = _load_dense_index(store.connection, model_revision, int(vector.numel()))
    if not len(chunk_ids):
        raise RuntimeError("deep LateOn requires an authorized dense index")
    references = dict(store.connection.execute(
        "SELECT c.id, c.record_stable_id FROM chunks c JOIN records r ON r.id=c.record_stable_id "
        "JOIN governance_authorized_scope s ON s.record_id=c.record_stable_id "
        "AND s.dataset_id=c.dataset_id AND s.split=c.split "
        "JOIN chunk_embeddings e ON e.chunk_id=c.id AND e.model_revision=? "
        "WHERE r.revoked=0 AND c.revoked=0", (model_revision,),
    ))
    if len(references) != len(chunk_ids):
        raise PermissionError("deep candidate identity inventory differs from the authorized dense index")
    record_count = len(set(references.values()))
    depth = min(depth, record_count)
    duplicate_budget = len(chunk_ids) - record_count
    _, positions = _dense_block_topk(
        torch.nn.functional.normalize(vector.float().view(1, -1), dim=1), matrix,
        limit=depth + duplicate_budget,
    )
    ordered_records = list(dict.fromkeys(references[str(chunk_ids[index])]
                                        for index in positions[0].tolist()))[:depth]
    del matrix
    if len(ordered_records) != depth:
        raise RuntimeError("exact dense deep retrieval lost distinct records")
    fence()

    chunk_order = []
    for offset in range(0, len(ordered_records), 400):
        group = ordered_records[offset:offset + 400]
        placeholders = ",".join("?" for _ in group)
        chunk_order.extend(store.connection.execute(
            "SELECT c.id, c.record_stable_id FROM chunks c JOIN records r ON r.id=c.record_stable_id "
            "JOIN governance_authorized_scope s ON s.record_id=c.record_stable_id "
            "AND s.dataset_id=c.dataset_id AND s.split=c.split "
            f"WHERE r.revoked=0 AND c.revoked=0 AND c.record_stable_id IN ({placeholders}) ORDER BY c.id",
            group,
        ).fetchall())
    by_record = defaultdict(list)
    for chunk_id, owner in chunk_order:
        by_record[owner].append(chunk_id)
    if set(by_record) != set(ordered_records):
        raise PermissionError("deep records lost their live evidence")
    if sum(map(len, by_record.values())) > MAX_DEEP_RECORDS * 8:
        raise ValueError("deep LateOn evidence exceeds the per-request encoding budget")

    # Read exactly the selected evidence through the existing authorization primitive.
    ordered_chunks = [chunk for record in ordered_records for chunk in by_record[record]]
    rows = {}
    for offset in range(0, len(ordered_chunks), 1024):
        fence()
        keys = ordered_chunks[offset:offset + 1024]
        batch = store.read_authorized_chunk_batch(
            keys, decisions=decisions, purpose=purpose, limit=1024, include_citation=True,
        )
        rows.update((row["id"], row) for row in batch)
    ordered = [rows[key] for key in ordered_chunks if rows[key]["content"].strip()]
    if {row["record_stable_id"] for row in ordered} != set(ordered_records):
        raise PermissionError("deep records require nonempty authorized evidence")
    if store._authorized_record_ids(decisions, purpose) != scope:
        raise PermissionError("deep evidence authorization changed before model initialization")
    fence()
    model = encoder_factory()
    if not isinstance(model, LateOnEncoder):
        raise TypeError("deep ranking requires the pinned LateOn encoder")
    (query_tokens,), query_ms = model.encode([query], kind="query")
    record_order = {key: index for index, key in enumerate(ordered_records)}
    token_bank = []
    document_ms = 0.0
    for offset in range(0, len(ordered), 128):
        fence()
        vectors, elapsed = model.encode([row["content"] for row in ordered[offset:offset + 128]], kind="document")
        token_bank.extend(vector.detach().cpu().numpy() for vector in vectors)
        document_ms += elapsed
    owners = [record_order[row["record_stable_id"]] for row in ordered]
    ranking, winners, maxsim_ms = rank_token_evidence(query_tokens, token_bank, owners, depth)
    fence()
    if not (len(ranking) == len(winners) == depth and query_ms > 0 and document_ms > 0 and maxsim_ms > 0):
        raise RuntimeError("deep LateOn did not score the complete authorized pool on ROCm")
    binding = [[row["id"], row["content_sha256"]] for row in ordered]
    return [ordered[index] for index in winners[:keep]], {
        "schema": "newera-authorized-deep-lateon-v1", "depth": depth,
        "chunk_count": len(ordered), "model_revision": MODEL_REVISION, "model_tree_sha256": MODEL_TREE_SHA256,
        "pool_order_sha256": sha256(json.dumps(ordered_records, separators=(",", ":")).encode()).hexdigest(),
        "evidence_sha256": sha256(json.dumps(binding, separators=(",", ":")).encode()).hexdigest(),
        "device": str(model.device), "query_gpu_ms": query_ms, "document_gpu_ms": document_ms,
        "maxsim_gpu_ms": maxsim_ms,
    }
