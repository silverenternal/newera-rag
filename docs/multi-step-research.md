# Multi-step retrieval research

| Reference | Useful capability | NewEra decision |
| --- | --- | --- |
| [LlamaIndex Sub Question Query Engine](https://developers.llamaindex.ai/python/examples/query_engine/sub_question_query_engine/) and [question decomposition research](https://arxiv.org/abs/2507.00355) | Break a complex question into smaller retrievable units and combine their evidence | Make subquestions editable, state dependencies, and fence each step to the existing local audit selection. The current implementation does not use an LLM to decompose a query. |
| [GraphRAG DRIFT Search](https://microsoft.github.io/graphrag/examples_notebooks/drift_search/) and [DynaKRAG](https://arxiv.org/abs/2607.06507) | Gather evidence sequentially, with later questions informed by previous results | Require the user-defined bridge to appear in current authorized evidence. Return the actual bridge quote and stop dependents when their prerequisites are incomplete. |
| [Haystack PyversityRanker](https://docs.haystack.deepset.ai/docs/pyversityranker) and [Pyversity](https://github.com/Pringled/pyversity) | Trade some relevance rank for novelty among already retrieved results | Add optional local MMR over token features. Record before-and-after chunk IDs and validate the adapter output against the authorized candidate set. |
| [ALCE](https://github.com/princeton-nlp/ALCE) and [RAGChecker](https://github.com/amazon-science/RAGChecker) | Evaluate citation quality separately from answer quality | Reopen the authorized source scope for research replay, retain quote offsets and hashes, and report structural coverage. Semantic entailment and answer synthesis are outside this flow. |

## Ten improvements and acceptance

| Round | Improvement | Acceptance |
| --- | --- | --- |
| 1 | Editable dependency plans | An out-of-order plan ran in topological order. A cycle failed before retrieval. |
| 2 | Narrow sources per step | A step could query a subset of selected records. Expanding a step beyond the outer selection was denied. |
| 3 | Evidence-bound bridge terms | The exact word optimizer was recovered from the first source. The follow-up returned the optimizer checkpoint rather than a decoy about account recovery. |
| 4 | Stop dependent work when evidence is missing | A nonexistent bridge produced bridge_not_found. The step depending on it produced blocked_dependency without searching. |
| 5 | Fuse native and optional sparse retrieval | SQLite and BM25S candidates were counted independently and fused only within the step scope. |
| 6 | Reduce redundant results | On three controlled excerpts, MMR replaced the second duplicate with the distinct excerpt while keeping the first anchor. |
| 7 | Require source coverage | A one-source match under a two-source requirement produced partial. A query with no candidate produced no_hits. |
| 8 | Bind output to the plan and source scope | Exports contain step statuses, ordered candidate IDs, exact source excerpts and reproducible plan, scope and report fingerprints. Altering a saved result invalidated its receipt. |
| 9 | Recheck stale or withdrawn evidence | An unchanged run reproduced its receipt. A catalog scope change was detected. Revoked access prevented replay. |
| 10 | Hand off and resume in the browser | The authoring page ran the plan against a real SQLite catalog, exported JSON and Markdown, and confirmed a replay of the downloaded JSON. |

The test corpus contains a relevant optimizer checkpoint and an account-recovery decoy. A flat checkpoint query surfaced both records. The evidence-gated follow-up surfaced only the intended one once an earlier query supplied the explicit bridge term. This demonstrates one form of evidence control on a controlled fixture. No comparison against generative multi-hop systems or held-out corpus was run.
