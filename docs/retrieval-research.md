# Retrieval research and acceptance

| Reference | What the implementation offers | What NewEra adopted or can compare |
| --- | --- | --- |
| [Anthropic Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval) | Context added before tokenization for BM25 and embeddings, followed by reranking | Use existing source metadata to add context deterministically. Keep the returned text, offsets and digest bound to the original chunk. Generated context and embedding-quality changes require separate evaluation. |
| [Haystack MultiRetriever](https://docs.haystack.deepset.ai/docs/multiretriever) | Multiple top-k candidate lists with reciprocal-rank fusion | Reuse a local scoped index for explicit query aliases. Give the user's original wording more weight and expose branch counts. |
| [LlamaIndex sentence windows](https://developers.llamaindex.ai/python/examples/node_postprocessor/metadatareplacementdemo/) | Attach surrounding sentences to a retrieved anchor | NewEra already returns separately identified neighboring excerpts. The new suppression pass reduces repeated emphasis from overlapping anchors while retaining their original spans. |
| [Microsoft GraphRAG](https://microsoft.github.io/graphrag/) | Entity-neighborhood search, community summaries, and DRIFT search across scopes | Relevant to NewEra's existing code-graph and source lineage workflows. Community summarization and a comparable graph-search benchmark remain separate work. |
| [Stanford ColBERT](https://github.com/stanford-futuredata/ColBERT) | Token-level late interaction and PLAID query execution | A candidate for a later dense reranking experiment. NewEra already has late-interaction code, and this CPU work leaves dense scoring behavior intact. |
| [Ragas metrics](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/) | Independent measures of retrieval and grounded answer quality | Judge retrieval against human grades before evaluating generated answers. The current benchmark covers retrieval. |
| [NIST evaluation of confidence intervals](https://www.nist.gov/publications/computing-confidence-intervals-common-ir-measures) and [ir-measures](https://ir-measur.es/en/latest/measures.html) | Bootstrap intervals and interchangeable evaluation providers | Bootstrap over paired questions, keep annotation coverage visible, and cross-check standard metrics through a separate provider. |

## Ten iterations

| Round | Operator-visible outcome | Acceptance |
| --- | --- | --- |
| 1 | Metadata-aware CPU recall | With the same selected record, `normalization` missed with content-only search and returned an original excerpt when path context was enabled. |
| 2 | Explicit query aliases | `normalize_batch` recovered a hit through its own branch. Duplicate aliases collapsed to one branch and unchanged corpus identity was observable. |
| 3 | Per-record result quota | A quota of one preserved the leading chunk and promoted the next eligible record into the Top-K. |
| 4 | Overlap folding | Two intervals sharing 90% of their shorter range collapsed to one anchor and the next disjoint chunk filled its place. |
| 5 | Retrieval receipts | The scoped content identity stayed stable when the retrieval options changed. Query identity, candidate counts and runtime were returned. |
| 6 | Multi-question paired scoring | Two blind judgments exported from the browser were imported together. The server reopened both publication pairs and recalculated the metrics. Duplicate questions were rejected. |
| 7 | Group slices | The same suite produced separate code and Chinese-query rows. |
| 8 | Uncertainty intervals | Repeated identical deltas gave a deterministic point interval. A one-case slice showed no interval. |
| 9 | Coverage-aware regression gate | Complete two-case coverage produced a threshold verdict. Reversing the two rankings triggered regression. Missing grades and a one-case suite produced insufficient evidence. |
| 10 | External interoperability | Exported qrels and rank runs use distinct topic IDs. ir-measures 0.4.3 independently reproduced P@K, RR@K and Judged@K from both exported runs in the controlled two-query suite. |

The CPU browser check used a populated local SQLite catalog and the regular API. The benchmark browser check used controlled published-result fixtures. These tests cover behavior and reproducibility. They do not measure overall retrieval quality or establish superiority on production corpora. Real GPU, large-corpus latency and held-out relevance evaluation remain unmeasured.
