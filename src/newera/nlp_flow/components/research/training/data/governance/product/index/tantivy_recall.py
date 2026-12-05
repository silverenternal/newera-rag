"""In-memory sparse recall over the chunks already admitted by NewEra."""

from __future__ import annotations

from dataclasses import replace
from importlib.metadata import version
import re
import unicodedata
from collections.abc import Sequence

from ..search.fusion import RetrievalPolicy

_HAN = re.compile(r"([一-鿿㐀-䶿]+)")
_WORDS = re.compile(r"[^\W_]+")


def with_sparse_branch(policy: RetrievalPolicy) -> RetrievalPolicy:
    weights = dict(policy.branch_weights)
    weights.setdefault("tantivy_sparse", 1.0)
    return replace(policy, branch_weights=tuple(weights.items()))


def _terms(text: str):
    for index, segment in enumerate(_HAN.split(unicodedata.normalize("NFKC", text).casefold())):
        if index % 2 and len(segment) > 1:
            yield from (segment[start:start + 2] for start in range(len(segment) - 1))
        else:
            yield from (word for word in _WORDS.findall(segment) if len(word) <= 40)


def search(query: str, chunks: Sequence[tuple[str, str]], *, limit: int) -> tuple[list[str], dict]:
    """Return only admitted chunk IDs; scores and text never leave this process."""
    try:
        import tantivy
    except ImportError as error:
        raise RuntimeError("Tantivy recall requires newera-rag[tantivy]") from error

    terms = list(dict.fromkeys(_terms(query)))[:32]
    receipt = {"engine": "tantivy", "version": version("tantivy"),
               "analyzer": "nfkc_words_han_bigrams_v1", "indexed_chunks": len(chunks), "candidate_limit": limit}
    if not chunks or not terms:
        return [], {**receipt, "returned_candidates": 0}
    documents = sorted(chunks)
    schema = (tantivy.SchemaBuilder().add_text_field("terms")
              .add_integer_field("ordinal", stored=True).build())
    index = tantivy.Index(schema)
    writer = index.writer(heap_size=64_000_000, num_threads=1)
    for ordinal, (_, content) in enumerate(documents):
        writer.add_document(tantivy.Document(terms=" ".join(_terms(content)), ordinal=ordinal))
    writer.commit()
    index.reload()
    clauses = []
    for term in terms:
        exact = tantivy.Query.term_query(schema, "terms", term)
        clauses.append((tantivy.Occur.Should, exact))
        if term.isascii() and term.isalpha() and 5 <= len(term) <= 32:
            fuzzy = tantivy.Query.fuzzy_term_query(schema, "terms", term, distance=1)
            clauses.append((tantivy.Occur.Should, tantivy.Query.boost_query(fuzzy, 0.2)))
    searcher = index.searcher()
    ranked = searcher.search(tantivy.Query.boolean_query(clauses), limit=len(documents), count=False)
    hits = [(-score, searcher.doc(address).get_first("ordinal")) for score, address in ranked.hits]
    result = [documents[ordinal][0] for _, ordinal in sorted(hits)[:limit]]
    return result, {**receipt, "returned_candidates": len(result)}
