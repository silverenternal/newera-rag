"""BM25S adapter for a bounded, already authorized in-memory chunk set."""
from __future__ import annotations

from importlib.metadata import version
from time import monotonic

from .tantivy_recall import _terms


def search_batch(queries: list[str], chunks: list[dict], limit: int) -> tuple[list[list[str]], dict]:
    import bm25s

    started = monotonic()
    documents = sorted((row["id"], list(_terms(row["content"]))) for row in chunks)
    if sum(len(terms) for _, terms in documents) > 1_000_000:
        raise ValueError("BM25S preview exceeds the token budget; choose fewer records")
    engine = None
    if any(terms for _, terms in documents):
        engine = bm25s.BM25(method="lucene")
        engine.index([terms for _, terms in documents], show_progress=False)
    build_ms = round((monotonic() - started) * 1000, 2)
    ranks = []
    for query in queries:
        terms = list(dict.fromkeys(_terms(query)))[:64]
        scores = engine.get_scores(terms) if engine is not None and terms else []
        rank = sorted((-float(score), key) for (key, _), score in zip(documents, scores) if score > 0)
        ranks.append([key for _, key in rank[:limit]])
    return ranks, {"engine": "bm25s", "version": version("bm25s"), "analyzer": "nfkc_words_han_bigrams_v1",
                   "indexed_chunks": len(documents), "query_count": len(queries), "build_ms": build_ms,
                   "search_ms": round((monotonic() - started) * 1000 - build_ms, 2)}
