# Local engine comparison and verifiable evidence

| Reference | What it does | What this NewEra iteration adopted |
| --- | --- | --- |
| [BM25S](https://arxiv.org/abs/2407.03618) | Builds a sparse score representation eagerly and supports several BM25 scoring variants. | Run Lucene-style BM25 in-process as an optional adapter. Reuse the index for all questions in one request, restricted to NewEra's current authorized selection. |
| [Jina Late Chunking](https://github.com/jina-ai/late-chunking) | Computes contextual dense embeddings before pooling chunk spans. | Preserve original chunk and span identities throughout retrieval and export. Late chunking itself needs a dense model and remains outside this CPU experiment. |
| [Microsoft DRIFT Search](https://microsoft.github.io/graphrag/examples_notebooks/drift_search/) | Combines local entity exploration with community summaries and follow-up queries. | Keep explicit alternate queries and expose their contributions. A later comparison should test automatic graph-assisted follow-up generation against that baseline. |
| [Haystack rankers](https://docs.haystack.deepset.ai/docs/rankers) | Offers relevance and diversification components. | Keep NewEra's record-level deduplication and separately prioritize distinct sources when allocating evidence bytes. |
| [LlamaIndex CitationQueryEngine](https://github.com/run-llama/llama_index/blob/main/llama-index-core/llama_index/core/query_engine/citation_query_engine.py) | Splits retrieved nodes into citation units for response synthesis. | Extract query-centered original spans and bind them to source offsets and digests. Offer a second live verification after export. |
| [RAGChecker](https://github.com/amazon-science/RAGChecker) | Evaluates retrieval and generation separately using claim-level checks. | Separate the experiment, source verification, and downstream claim evaluation. A verified excerpt proves source membership and byte identity. Whether the excerpt supports a generated claim remains a separate task. |

## Ten iterations

| Round | User task | Acceptance |
| --- | --- | --- |
| 1 | Combine BM25S with native CPU retrieval | An opted-in preview exposes both engine branches and accepts only chunk IDs in the authorized pool. |
| 2 | Recover Chinese partial words | BM25S with NewEra's Han-bigram analyzer finds `梯度裁剪` inside a longer unsegmented sentence. A query absent from the corpus returns no filler hits. |
| 3 | Reuse the index for alternate phrasings | Multiple query terms and aliases share one BM25S index. Aliases retain separate rank contributions. |
| 4 | Compare engines on identical data | Run SQLite, Tantivy, and BM25S against the same live catalog selection. Record each engine's elapsed time and number of index builds. |
| 5 | Use explicit relevance labels | Grade retrieved records per question, deduplicate repeated chunks from one record, and compute per-engine aggregate retrieval metrics. An ungraded question has no quality score. |
| 6 | Bound the evidence payload | Generate a package constrained by its UTF-8 text budget, preserving complete characters. |
| 7 | Anchor evidence around a term | A term hundreds of characters into a chunk remains visible. The absolute character interval reproduces the exact excerpt. |
| 8 | Share limited space across sources | Give distinct records the initial allocation before assigning space to repeated anchors from one source. |
| 9 | Recheck after export | Reopen the original authorized record scope and check content, offsets, source information, and digests. Reject altered offsets and revoked records. |
| 10 | Hand off the evidence | Export a JSON file that can be reverified and a Markdown file for review. Both use the same cited excerpts. |

On the two controlled questions and two ingested records in the automated test, nDCG@1 was 0.5 for SQLite and 1.0 for both Tantivy and BM25S. The difference came from one Chinese partial-word query and primarily demonstrates the analyzer's behavior. These figures do not characterize either engine's overall quality or speed. The browser exercised the same API on a real test SQLite catalog, with no GPU, model service, or hosted ranking endpoint.
