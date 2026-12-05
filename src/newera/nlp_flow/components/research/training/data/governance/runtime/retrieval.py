"""Policy-scoped hybrid retrieval with a pinned local multilingual E5 encoder."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from ..policy.access import search_content, search_content_batch
from ..policy.contract import AccessDecision, Purpose
from .gpu import require_rocm_cuda0
from .store import GovernanceStore

DENSE_QUERY_BATCH_SIZE = 16
E5_MAX_SEQUENCE_TOKENS = 512
E5_PASSAGE_WINDOW_OVERLAP = 128
E5_MAX_TEXT_WINDOWS = 64
E5_ENCODER_REVISION = "query-passage-window-mean-512-overlap-128-max64-v2"


def _window_spans(token_count: int, window_size: int, overlap: int) -> list[tuple[int, int]]:
    """Cover every input token with bounded, deterministic overlapping windows."""
    if (isinstance(token_count, bool) or not isinstance(token_count, int) or token_count < 0
            or isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1
            or isinstance(overlap, bool) or not isinstance(overlap, int)
            or not 0 <= overlap < window_size):
        raise ValueError("invalid token-window dimensions")
    if token_count == 0:
        return [(0, 0)]
    step = window_size - overlap
    spans = []
    start = 0
    while start < token_count:
        end = min(start + window_size, token_count)
        spans.append((start, end))
        if end == token_count:
            break
        start += step
    if len(spans) > E5_MAX_TEXT_WINDOWS:
        raise ValueError("text exceeds the registered E5 window cap; split the source before encoding")
    return spans


def _prepare_text_windows(tokenizer: Any, text: str, *, prefix: str) -> list[dict[str, list[int]]]:
    """Tokenize complete text and prepare E5-sized windows without truncation."""
    if not isinstance(text, str) or not text.strip() or len(text.encode("utf-8")) > 8 * 1024 * 1024:
        raise ValueError("embedding text must contain 1..8 MiB of UTF-8 text")
    # SentencePiece handles spaces differently at the end and inside an input.
    # Tokenize the natural prefixed form first so short inputs match E5 exactly.
    full_ids = tokenizer.encode(prefix + text, add_special_tokens=False, verbose=False)
    prefix_ids = tokenizer.encode(prefix.rstrip(), add_special_tokens=False, verbose=False)
    if full_ids[:len(prefix_ids)] != prefix_ids:
        raise ValueError("E5 tokenizer did not preserve the canonical prefix boundary")
    body_ids = full_ids[len(prefix_ids):]
    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    body_window_size = E5_MAX_SEQUENCE_TOKENS - special_tokens - len(prefix_ids)
    if body_window_size < 1:
        raise ValueError("E5 prefix and special tokens leave no room for input text")
    overlap = min(E5_PASSAGE_WINDOW_OVERLAP, body_window_size - 1)
    features = []
    for start, end in _window_spans(len(body_ids), body_window_size, overlap):
        input_ids = tokenizer.build_inputs_with_special_tokens(prefix_ids + body_ids[start:end])
        if len(input_ids) > E5_MAX_SEQUENCE_TOKENS:
            raise RuntimeError("tokenizer produced an input window beyond the E5 sequence limit")
        feature = {"input_ids": input_ids, "attention_mask": [1] * len(input_ids)}
        if "token_type_ids" in getattr(tokenizer, "model_input_names", ()):
            feature["token_type_ids"] = tokenizer.create_token_type_ids_from_sequences(
                prefix_ids + body_ids[start:end],
            )
        features.append(feature)
    return features


def _prepare_passage_windows(tokenizer: Any, text: str, *, prefix: str = "passage: ") -> list[dict[str, list[int]]]:
    """Compatibility helper for callers that prepare passage windows directly."""
    return _prepare_text_windows(tokenizer, text, prefix=prefix)


class Embedder(Protocol):
    model_revision: str

    def encode_queries(self, texts: list[str]) -> np.ndarray: ...

    def encode_passages(self, texts: list[str]) -> np.ndarray: ...


def local_model_fingerprint(model_path: Path) -> str:
    """Hash all local model/tokenizer files while excluding transient HF cache locks."""
    digest = hashlib.sha256()
    files = sorted(path for path in model_path.rglob("*")
                   if path.is_file() and ".cache" not in path.relative_to(model_path).parts)
    if not files:
        raise FileNotFoundError(f"local model snapshot contains no files: {model_path}")
    for path in files:
        digest.update(path.relative_to(model_path).as_posix().encode("utf-8") + b"\0")
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


class LocalE5Embedder:
    """Local-only E5 encoder whose neural computation is mandatory ROCm GPU work."""

    def __init__(self, model_path: Path, *, model_revision: str, device: str = "cuda:0",
                 batch_size: int = 16):
        if not model_path.is_dir() or not (model_path / "model.safetensors").is_file():
            raise FileNotFoundError(
                f"pinned local E5 revision {model_revision} is missing or incomplete at {model_path}; "
                "governed retrieval is offline-only. Download that exact revision into this directory, "
                "including model.safetensors and tokenizer files, then rebuild the scoped snapshot."
            )
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as error:
            raise RuntimeError("install the optional governance-rag dependencies to enable vectors") from error
        self.device = require_rocm_cuda0(torch, device)
        if model_revision not in model_path.name:
            raise ValueError("local model path does not match the pinned repository revision")
        self.model_revision = (
            f"{model_revision}+sha256:{local_model_fingerprint(model_path)}+{E5_ENCODER_REVISION}"
        )
        self.batch_size = batch_size
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False,
        )
        self._model = AutoModel.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False,
        ).to(self.device).eval()
        if any(parameter.device != self.device for parameter in self._model.parameters()):
            raise RuntimeError("E5 model parameters did not remain on mandatory ROCm cuda:0")
        self._forward_events: list[tuple[Any, Any]] = []
        self._track_device_events = False
        self._forward_batches = 0
        self._forward_examples = 0
        self._forward_tokens = 0
        self._forward_windows = 0

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        """Encode complete queries and copy to host only at the explicit storage boundary."""
        return self.encode_queries_device(texts).detach().cpu().numpy()

    def encode_queries_device(self, texts: list[str]) -> Any:
        """Encode complete queries as bounded windows and retain vectors on ROCm."""
        return self._encode_windowed_device(texts, prefix="query: ", input_kind="query")

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self.encode_passages_device(texts).detach().cpu().numpy()

    def encode_passages_device(self, texts: list[str]) -> Any:
        """Encode every passage token using overlapping windows; aggregate each passage on ROCm."""
        return self._encode_windowed_device(texts, prefix="passage: ", input_kind="passage")

    def _encode_windowed_device(self, texts: list[str], *, prefix: str, input_kind: str) -> Any:
        """Encode full query or passage text with bounded windows and GPU aggregation."""
        if not texts:
            return self._torch.empty((0, 384), dtype=self._torch.float32, device=self.device)
        torch = self._torch
        passage_vectors: list[Any | None] = [None] * len(texts)
        group_limit = max(E5_MAX_TEXT_WINDOWS, min(256, self.batch_size * 4))
        pending_features: list[dict[str, list[int]]] = []
        pending_owners: list[int] = []

        def flush_group() -> None:
            if not pending_features:
                return
            owner_windows: dict[int, list[Any]] = {}
            for offset in range(0, len(pending_features), self.batch_size):
                feature_batch = pending_features[offset:offset + self.batch_size]
                encoded = self._tokenizer.pad(feature_batch, padding=True, return_tensors="pt")
                token_count = int(encoded["attention_mask"].sum().item())
                inputs = encoded.to(self.device)
                if any(value.device != self.device for value in inputs.values()):
                    raise RuntimeError(f"E5 {input_kind} window tensors did not reach mandatory ROCm cuda:0")
                event_start = event_end = None
                if self._track_device_events:
                    event_start = torch.cuda.Event(enable_timing=True)
                    event_end = torch.cuda.Event(enable_timing=True)
                    event_start.record()
                with torch.inference_mode():
                    hidden = self._model(**inputs).last_hidden_state
                    mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                    pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                if event_end is not None:
                    event_end.record()
                if pooled.device != self.device:
                    raise RuntimeError(f"E5 {input_kind}-window vectors left mandatory ROCm cuda:0")
                for local_index, vector in enumerate(pooled.float().unbind(dim=0)):
                    owner = pending_owners[offset + local_index]
                    owner_windows.setdefault(owner, []).append(vector)
                if event_start is not None and event_end is not None:
                    self._forward_events.append((event_start, event_end))
                self._forward_batches += 1
                self._forward_tokens += token_count
            for owner, windows in owner_windows.items():
                if passage_vectors[owner] is not None:
                    raise RuntimeError(f"a {input_kind} was split across bounded GPU aggregation groups")
                stacked = torch.stack(windows)
                passage_vectors[owner] = torch.nn.functional.normalize(stacked.mean(dim=0), p=2, dim=0)
            self._forward_windows += len(pending_features)
            pending_features.clear()
            pending_owners.clear()

        for owner, text in enumerate(texts):
            passage_features = _prepare_text_windows(self._tokenizer, text, prefix=prefix)
            if len(passage_features) > group_limit:
                raise ValueError(f"{input_kind} window inventory exceeds the registered aggregation bound")
            if pending_features and len(pending_features) + len(passage_features) > group_limit:
                flush_group()
            pending_features.extend(passage_features)
            pending_owners.extend([owner] * len(passage_features))
        flush_group()

        if any(vector is None for vector in passage_vectors):
            raise RuntimeError(f"{input_kind} token window inventory is incomplete")
        vectors = torch.stack([vector for vector in passage_vectors if vector is not None])
        if (vectors.shape != (len(texts), 384) or vectors.device != self.device
                or not bool(torch.isfinite(vectors).all().item())):
            raise RuntimeError("E5 returned malformed aggregated passage vectors")
        self._forward_examples += len(texts)
        return vectors

    def device_execution_report(self) -> dict[str, Any]:
        """Return measured encoder work and clear the bounded CUDA event history."""
        self._torch.cuda.synchronize(self.device)
        elapsed_ms = sum(start.elapsed_time(end) for start, end in self._forward_events)
        report = {
            "requested_device": str(self.device),
            "actual_model_device": str(next(self._model.parameters()).device),
            "rocm_hip_version": str(self._torch.version.hip),
            "gpu_name": self._torch.cuda.get_device_name(self.device),
            "forward_batches": self._forward_batches,
            "forward_examples": self._forward_examples,
            "forward_windows": self._forward_windows,
            "forward_tokens": self._forward_tokens,
            "measured_gpu_forward_ms": round(elapsed_ms, 3),
        }
        self._forward_events.clear()
        self._forward_batches = self._forward_examples = self._forward_tokens = self._forward_windows = 0
        self._track_device_events = False
        return report

    def enable_device_telemetry(self) -> None:
        """Capture CUDA events for one bounded, explicitly measured run."""
        self._forward_events.clear()
        self._forward_batches = self._forward_examples = self._forward_tokens = self._forward_windows = 0
        self._track_device_events = True


def index_embeddings(store: GovernanceStore, chunks: list[dict[str, Any]], embedder: Embedder,
                     *, decisions, purpose: Purpose | str, batch_size: int = 2048,
                     progress_callback: Callable[[int, int], None] | None = None) -> int:
    """Embed admitted content in bounded, independently committed batches.

    A failed encode or write leaves earlier batches available for an idempotent
    resume. Each write revalidates the live record grant at the store boundary.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not chunks:
        return 0
    indexed = 0
    for offset in range(0, len(chunks), batch_size):
        batch = chunks[offset:offset + batch_size]
        vectors = embedder.encode_passages([item["content"] for item in batch])
        if vectors.shape[0] != len(batch):
            raise ValueError("embedding count does not match indexed chunks")
        indexed += store.store_embeddings(
            ((chunk["id"], vector) for chunk, vector in zip(batch, vectors, strict=True)),
            model_revision=embedder.model_revision, decisions=decisions, purpose=purpose,
        )
        if progress_callback is not None:
            progress_callback(indexed, len(chunks))
    return indexed


def reciprocal_rank_fusion(lexical: list[dict[str, Any]], dense: list[dict[str, Any]],
                           *, limit: int = 10, rrf_k: int = 60) -> list[dict[str, Any]]:
    """Fuse each chunk's first occurrence per branch, retaining original ranks."""
    if (type(limit) is not int or not 1 <= limit <= 100
            or type(rrf_k) is not int or rrf_k < 1):
        raise ValueError("invalid result limit or RRF constant")
    merged: dict[str, dict[str, Any]] = {}
    evidence_bindings: dict[str, dict[str, Any]] = {}
    for branch, rows in (("lexical", lexical), ("dense", dense)):
        if not isinstance(rows, list):
            raise ValueError("ranked branches must be lists")
        seen: set[str] = set()
        for rank, row in enumerate(rows, start=1):
            if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
                raise ValueError("ranked hits must have a nonempty chunk ID")
            previous = evidence_bindings.setdefault(row["id"], {})
            for field in ("record_stable_id", "dataset_id", "split", "start_char", "end_char",
                          "content_sha256", "content", "citation"):
                if field in row:
                    if field in previous and row[field] != previous[field]:
                        raise ValueError("duplicate chunk ID has inconsistent source evidence")
                    previous[field] = row[field]
            if row["id"] in seen:
                continue
            seen.add(row["id"])
            item = merged.setdefault(row["id"], {**row, "lexical_rank": None,
                                                  "dense_rank": None, "rrf_score": 0.0})
            item[f"{branch}_rank"] = rank
            item["rrf_score"] += 1.0 / (rrf_k + rank)
            if branch == "dense":
                item["dense_score"] = row["dense_score"]
    return sorted(merged.values(), key=lambda row: (-row["rrf_score"], row["id"]))[:limit]


def _recheck_hybrid_scope(store: GovernanceStore, decisions: list[AccessDecision], purpose: Purpose | str,
                          generation: int, data_version: int) -> None:
    """Discard lexical and dense candidates if the shared source view changed."""
    purpose_value = purpose.value if isinstance(purpose, Purpose) else str(purpose)
    if (store.generation() != generation
            or store.connection.execute("PRAGMA data_version").fetchone()[0] != data_version):
        raise PermissionError("governance data changed during hybrid retrieval")
    store._authorized_record_ids(decisions, purpose_value)
    if (store.generation() != generation
            or store.connection.execute("PRAGMA data_version").fetchone()[0] != data_version):
        raise PermissionError("governance access changed during hybrid retrieval")


def search_hybrid(store: GovernanceStore, query: str, *, datasets: dict[str, dict[str, Any]],
                  routes: dict[str, dict[str, Any]], purpose: Purpose | str,
                  splits: dict[str, str], embedder: Embedder,
                  row_allowed_uses: dict[str, list[str]] | None = None,
                  reviewer_id: str | None = None, task_route: str | None = None,
                  limit: int = 10, rrf_k: int = 60,
                  record_ids: list[str] | None = None) -> tuple[list[dict[str, Any]], list[AccessDecision]]:
    """Authorize first, then recheck the scope after assembling hybrid results.

    Returning data is not atomic with a later revocation or external publication;
    callers must revalidate at their own publication boundary.
    """
    if not query.strip():
        return [], []
    generation = store.generation()
    data_version = store.connection.execute("PRAGMA data_version").fetchone()[0]
    lexical, decisions = search_content(
        store, query, datasets=datasets, routes=routes, purpose=purpose, splits=splits,
        row_allowed_uses=row_allowed_uses, reviewer_id=reviewer_id, task_route=task_route,
        limit=limit, record_ids=record_ids,
    )
    if not any(decision.allowed for decision in decisions):
        return [], decisions
    _recheck_hybrid_scope(store, decisions, purpose, generation, data_version)
    encode_on_device = getattr(embedder, "encode_queries_device", None)
    if encode_on_device is None:
        raise RuntimeError("hybrid retrieval requires a ROCm encoder with device-resident query vectors")
    query_vector = encode_on_device([query])
    dense = store.search_embeddings(query_vector[0], decisions=decisions, purpose=purpose,
                                    model_revision=embedder.model_revision, limit=limit,
                                    device=str(embedder.device))
    _recheck_hybrid_scope(store, decisions, purpose, generation, data_version)
    fused = reciprocal_rank_fusion(lexical, dense, limit=limit, rrf_k=rrf_k)
    _recheck_hybrid_scope(store, decisions, purpose, generation, data_version)
    return fused, decisions


def search_hybrid_batch(
    store: GovernanceStore,
    queries: list[str],
    *,
    datasets: dict[str, dict[str, Any]],
    routes: dict[str, dict[str, Any]],
    purpose: Purpose | str,
    splits: dict[str, str],
    embedder: Embedder,
    row_allowed_uses: dict[str, list[str]] | None = None,
    reviewer_id: str | None = None,
    task_route: str | None = None,
    limit: int = 10,
    rrf_k: int = 60,
    record_ids: list[str] | None = None,
) -> list[tuple[list[dict[str, Any]], list[AccessDecision]]]:
    """Batch local query encoding while retaining independent policy scopes.

    The common catalog scope is authorized once and every query still gets its
    own query-hash audit event and aligned lexical result. Since authorization
    does not depend on query text, the identical decision set can safely scope
    one dense batch; mismatched scopes fail closed. Results follow input order;
    whitespace-only queries produce empty results. Scope is rechecked after
    fusion, but callers must revalidate at any later publication boundary.
    """
    if not isinstance(queries, list) or any(not isinstance(query, str) for query in queries):
        raise TypeError("queries must be a list of strings")
    if not 1 <= limit <= 100 or rrf_k < 1:
        raise ValueError("invalid result limit or RRF constant")
    results: list[tuple[list[dict[str, Any]], list[AccessDecision]]] = []
    nonempty_indices: list[int] = []
    for query in queries:
        if not query.strip():
            results.append(([], []))
            continue
        results.append(([], []))
        nonempty_indices.append(len(results) - 1)

    if not nonempty_indices:
        return results
    generation = store.generation()
    data_version = store.connection.execute("PRAGMA data_version").fetchone()[0]
    lexical_results = search_content_batch(
        store,
        [queries[index] for index in nonempty_indices],
        datasets=datasets,
        routes=routes,
        purpose=purpose,
        splits=splits,
        row_allowed_uses=row_allowed_uses,
        reviewer_id=reviewer_id,
        task_route=task_route,
        limit=limit, record_ids=record_ids,
    )
    for result_index, lexical_result in zip(nonempty_indices, lexical_results, strict=True):
        results[result_index] = lexical_result

    common_decisions = results[nonempty_indices[0]][1]
    if any(results[index][1] != common_decisions for index in nonempty_indices[1:]):
        raise RuntimeError("batched dense retrieval requires one identical catalog authorization scope")
    if not any(decision.allowed for decision in common_decisions):
        return results
    _recheck_hybrid_scope(store, common_decisions, purpose, generation, data_version)
    encode_on_device = getattr(embedder, "encode_queries_device", None)
    if not callable(encode_on_device):
        raise RuntimeError("hybrid retrieval requires a ROCm encoder with device-resident query vectors")
    device = str(getattr(embedder, "device", ""))
    if not device:
        raise RuntimeError("hybrid retrieval requires an encoder with an explicit ROCm device")
    query_vectors = encode_on_device([queries[index] for index in nonempty_indices])
    shape = getattr(query_vectors, "shape", None)
    if (shape is None or len(shape) != 2 or shape[0] != len(nonempty_indices)
            or str(getattr(query_vectors, "device", "")) != device):
        raise RuntimeError("query encoder must return one device-resident vector per query")

    dense_results: list[list[dict[str, Any]]] = []
    for offset in range(0, len(nonempty_indices), DENSE_QUERY_BATCH_SIZE):
        dense_batch = store.search_embeddings_batch(
            query_vectors[offset:offset + DENSE_QUERY_BATCH_SIZE],
            decisions=common_decisions,
            purpose=purpose,
            model_revision=embedder.model_revision,
            limit=limit,
            device=device,
        )
        dense_results.extend(dense_batch)
    if len(dense_results) != len(nonempty_indices):
        raise RuntimeError("dense query batches returned a different number of result rows")
    _recheck_hybrid_scope(store, common_decisions, purpose, generation, data_version)
    for result_index, dense in zip(nonempty_indices, dense_results, strict=True):
        lexical, decisions = results[result_index]
        results[result_index] = (
            reciprocal_rank_fusion(lexical, dense, limit=limit, rrf_k=rrf_k), decisions,
        )
    _recheck_hybrid_scope(store, common_decisions, purpose, generation, data_version)
    return results
