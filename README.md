# NewEra RAG

NewEra RAG provides local retrieval against authorized, versioned source snapshots. The HTTP service submits queries, publishes results, and rechecks authorization when clients read excerpts and source evidence. The Python namespace remains `newera` for compatibility with existing clients such as Model Maven.

This repository contains the retrieval and governance runtime, its packaging tools, and default policy templates. Its initial registry is empty. Bring your own authorized sources, model weights, indexes, and runtime state.

## Install and initialize

Clone this repository and install with Python 3.11 or newer in a dedicated environment. The original NewEra distribution shares the same Python namespace, so give the standalone distribution its own environment.

```sh
git clone https://github.com/silverenternal/newera-rag.git
cd newera-rag
python -m venv .venv
. .venv/bin/activate
python -m pip install '.[governance-rag,governance-web]'
newera-governance --workspace "$PWD" doctor --profile web
newera-governance --workspace "$PWD" init
newera-governance --workspace "$PWD" --help
```

Use the CLI to prepare a scoped snapshot and its indexes. For an existing installation, rebuild or republish the snapshot against the standalone implementation and update the client's snapshot pin. Implementation hashes can differ after extraction. Optional graph export accepts a separate kgraph checkout through `--kgraph`.

Start the HTTP service using your prepared snapshot, private artifact directory and owner-only token file. Pass the GPU name expected by your scoped index runtime. The service binds to loopback.

```sh
newera-governance-http --workspace "$PWD" \
  --snapshot /absolute/path/to/snapshot.json \
  --artifact-dir /absolute/private/artifacts \
  --token-file /absolute/private/token \
  --expected-gpu-name 'GPU name' --port 8765
```

In Model Maven, set `MODEL_MAVEN_NEWERA_CONFIG` to an absolute path to a JSON file containing `endpoint` (for example `http://127.0.0.1:8765`), `token_file`, and `expected_snapshot_id`. **Test NewEra connection** checks the same authorized query and publication-read path used for repairs.

## Import local documents

Register a local-review collection with `newera-governance --workspace "$PWD" register-local --dataset lab-notes`. Open **接入本地资料** in the authenticated browser interface to add text, source code, and PDFs, including scanned documents with ruled tables. Review the extracted pages, tables and proposed changes, then search the committed batch and verify or download its evidence. Install the `pdf` extra for PDF text, `pdf-layout` for digital table extraction, or `pdf-scan` for scanned grids. OCR uses Poppler, Tesseract and locally installed language data. Existing references are retired when their content is replaced or explicitly withdrawn.

See the [document evidence workflow](docs/document-evidence.md), [scanned tables and cell references](docs/scan-table-evidence.md), [complex tables and cross-page evidence](docs/complex-table-evidence.md), and [local ingestion setup](docs/local-ingestion.md).

[Model engineering with document evidence](docs/model-maven-evidence.md) describes the Model Maven bridge and same-row table lookup.

## CPU evidence preview

Start `newera-governance-http` with the usual private artifact directory and token file. Omit both `--snapshot` and `--expected-gpu-name` when you only need CPU lookups. This workflow uses your populated, authorized catalog and its ingested text chunks. It does not require a dense index, model weights, or a GPU.

In **检索范围**, choose **所有已授权记录**, discover and select records, then open **检索原文**. NewEra runs SQLite FTS over an in-memory index of the selected chunks. Enable optional Tantivy to include Chinese partial words and typo-tolerant matching. Each hit shows its source, character offsets and digest, with a button for copying its source reference. The preview does not create a hybrid publication or change the active snapshot.

API clients can use `POST /v1/query/preview` with `dataset_id`, `record_ids`, `query`, optional `limit`, and optional `tantivy_recall`. Set `lookup_mode` to `text`, `path`, or `symbol`. Path and symbol searches accept `fuzzy_lookup: true` when RapidFuzz is installed. Set `include_context: true` to include adjacent chunks from the same record. Search covers up to 100 explicitly selected audit records, 2,048 chunks, and 8 MiB of text per request. Narrow the selection if the scope exceeds those limits.

### Improve recall and reduce repeated evidence

Open **召回与去重选项** under CPU evidence preview. You can index source paths and source families as a lightly weighted field, provide up to three alternate query strings, limit results from one record, and fold spans sharing at least 80% of the shorter interval. Alternate queries reuse the scoped SQLite index and contribute half the reciprocal-rank weight of the primary query. Tantivy, when enabled, still runs on the primary query. The original content, offsets and citations are preserved.

The optional API fields are `contextual_index`, `query_aliases`, `max_per_record`, and `suppress_overlap`. The retrieval receipt shows the scoped corpus fingerprint, query fingerprint, per-branch candidate counts, suppression counts and compute time.

### Three-engine CPU lab and evidence packages

Install `python -m pip install '.[governance-web,tantivy,bm25s]'` and restart NewEra to enable the two optional sparse adapters. In **检索原文**, opt into BM25S to add its candidates to NewEra's fusion. It uses local Unicode normalization and Han bigrams, sharing one in-memory index across a primary query and its aliases.

Open **CPU 引擎对照** with the records selected. Enter up to eight questions, one per line, or a JSON array such as `[{"query":"梯度裁剪","grades":{"<selected record ID>":2}}]`. Choose engines and run the experiment. The comparison keeps one authorized corpus, reports per-engine cost and record-level rank, and computes metrics for questions with explicit grades. **导出引擎对照 JSON** includes the scope fingerprint and per-question ranks. API clients can use `POST /v1/query/cpu-lab` with `dataset_id`, `record_ids`, `cases`, `engines`, and `cutoff`.

Set **可选证据包字节预算** between 256 and 8192 for a portable evidence bundle. NewEra selects exact source excerpts, distributes space across records, and binds offsets, source metadata, and content hashes. Download JSON for later verification or Markdown for reading. **核验证据包** accepts the exported JSON and performs a fresh authorization and content check. The API endpoints are `POST /v1/query/preview` with `evidence_budget` and `POST /v1/query/verify-evidence-pack` with the downloaded descriptor.

See [the research and test notes](docs/sparse-engines-and-evidence.md) for scope and limitations.

### Find a file or symbol

Select **文件名或路径** or **代码符号** in CPU evidence preview. Path lookup accepts a basename, filename, or trailing path and returns an excerpt anchored to the first available chunk in the record. Symbol lookup ranks parser-confirmed definitions ahead of textual mentions. NewEra checks Python, Rust or C++ definitions when the source and excerpt are suitable for the parser. A mention can still be useful when a chunk contains a call or an incomplete definition.

Install `python -m pip install '.[governance-web,tantivy,fuzzy]'` and restart the server to enable optional **RapidFuzz** name matching. This matches candidate names from the selected, authorized records. The displayed percentage measures string similarity. Select **附上同一记录的相邻片段** for one neighboring chunk on either side when available, with each excerpt's original offsets.

## Multi-step evidence research

Open **多步证据研究** after selecting authorized records. Enter one subquestion per line for independent searches. For dependencies, paste a JSON array such as:

```json
[
  {"id": "root", "query": "normalization"},
  {"id": "recovery", "query": "checkpoint", "depends_on": ["root"], "bridge_term": "optimizer"},
  {"id": "check", "query": "training", "depends_on": ["recovery"], "min_sources": 2}
]
```

Each step can narrow `record_ids` to a subset of the current selection. The whole plan allows up to eight steps. Cycles and unknown step references are rejected. A step can require several distinct sources, and later steps wait until every prerequisite meets its source requirement. An optional bridge term must match literal text in preceding evidence and in the follow-up's candidates, ignoring letter case. The report shows the exact preceding quote and differentiates missing bridges, empty retrieval, and insufficient source count.

SQLite runs by default. The `bm25s` extra enables local BM25S and rank fusion with SQLite. The `diversity` extra enables Pyversity MMR over local token fingerprints, using NewEra's candidate ordering and a user-selected strength. The result reports the original and final candidate IDs. No external API receives the questions or evidence.

Export JSON or Markdown from the research results. Upload the JSON to replay the original plan under current authorization. NewEra reports whether the receipt matches, the authorized scope changed, or results changed. A denied source or altered saved receipt fails verification. The API accepts the plan at `POST /v1/query/research` and the saved envelope at `POST /v1/query/research/replay`.

See [research comparisons and verification](docs/multi-step-research.md).

## Batch searches and ranking comparison

- **批量检索** runs up to six distinct questions, one per line, using the current source filters and retrieval options. Each successful query produces a separate publication that you can open and inspect. If a query fails, the remaining rows stay visible as unsubmitted and the failed request ID is shown when available.
- **对照两次检索** pins one publication as the baseline. Run another search or restore a result from history, then select **与当前结果对比**. The comparison shows shared, added and removed chunks, rank changes, and retrieval branch labels. The JSON export also contains record overlap, Jaccard overlap and changed effective settings. It contains source identifiers and ranks, with excerpts available only through the regular evidence view.
- **对照原生与 Tantivy** runs the current question twice under the same snapshot and filters, once with native retrieval and once with Tantivy enabled. It opens the comparison automatically so you can see which citations moved or appeared.
- API clients can send `{"baseline":{"request_id":"…","publication_id":"…"},"candidate":{"request_id":"…","publication_id":"…"}}` to `POST /v1/query/compare`. Both publications must pass current authorization and refer to the same snapshot. Ranking overlap describes how the result lists differ. Use relevance judgments to compare retrieval quality.

## Blind relevance review

After comparing two published runs for the same question and snapshot, open **盲评相关性**. NewEra pools the first 25 chunks from each run, removes duplicate chunk IDs and presents source excerpts independently of retrieval order. Mark each excerpt as irrelevant, partially relevant or directly responsive. Leave uncertain excerpts unjudged. Long excerpts are clipped at 800 characters in the review.

Set the cutoff and calculate P@K, RR@K, pooled recall, nDCG and Judged@K for both runs. The report shows annotation coverage so you can spot a thin judgment pool. The relevance threshold for binary metrics is grade 1. Unjudged chunks contribute zero gain, and pooled recall uses only the positively judged chunks in this pool. Results apply to the current question and pool.

The JSON export contains judgments and metrics. Import it into the same review to resume annotations. The separate TREC qrels and run downloads can be used with [ir-measures](https://ir-measur.es/en/latest/). Pass metrics such as `P@5 RR@5 nDCG(dcg='exp-log2')@5 Judged@5` to reproduce scoring where the selected ir-measures provider supports those configurations.

API clients can call `POST /v1/query/review` with the same two publication references as `/v1/query/compare`. Add `cutoff` (1–25) and `grades` (a mapping from pooled chunk ID to 0, 1 or 2) to score the current pool. The server rechecks access to both publications on every request.

### Compare across questions

Open **跨查询基准评测** and import up to 12 blind-review JSON downloads exported by this version. Add optional group labels in file order, select a common cutoff, and set the required nDCG delta and minimum judgment coverage. NewEra reopens each publication, checks that each pair refers to the same question and that all pairs belong to one current snapshot, and recalculates scores from the grades. It rejects duplicate questions. The results include query-average metrics, group slices, estimated paired 95% percentile-bootstrap intervals, and a coverage-aware threshold verdict.

The API endpoint is `POST /v1/query/benchmark`. Its `cases` carry the two publication references, `grades`, and optional `tag`. The top-level parameters are `cutoff`, `min_delta`, `min_coverage`, and `external_check`. Download the benchmark JSON or TREC files for independent analysis. To cross-check P@K, RR@K and Judged@K within NewEra, install `python -m pip install '.[governance-web,evaluation]'` and enable ir-measures. It reads the exported ranks and grades. NewEra determines the authorized candidate pool, computes the default report and applies the threshold.

See [the retrieval research and acceptance notes](docs/retrieval-research.md) for the comparisons and scope of validation.

## Optional Tantivy keyword recall

Install with `python -m pip install '.[governance-rag,governance-web,tantivy]'` and restart the service. Select **加强关键词召回（Tantivy）** on the query page, or include `"tantivy_recall": true` inside the `request` object sent to `POST /v1/query`.

NewEra still runs its native SQLite, vector and symbol retrieval. Tantivy adds a local sparse branch for Chinese bigrams, normalized keywords, and one-edit English typos. It builds a temporary in-memory index from chunks that passed NewEra's snapshot authorization and the request's source filters. NewEra fuses its candidate IDs with the native branches, verifies citations, and publishes the result. Returned chunks show `branch_ranks.tantivy_sparse` when the branch contributed. The effective query receipt records the engine version, analyzer, and candidate counts.

The option is off by default. It adds per-query indexing work and still uses the configured dense runtime. A request that enables the option on a server without the dependency returns `422 tantivy_not_installed` before a job is created.

A wheel installation can instead use installed-runtime mode. Set `NEWERA_RUNTIME_RESOURCE_ROOT` to the wheel's site-packages directory, `NEWERA_RUNTIME_DATA_ROOT` to a private writable directory, and `NEWERA_RUNTIME_REGISTRY_PATH` and `NEWERA_RUNTIME_ACCESS_POLICY_PATH` to your active JSON files. The distribution bundles templates under `newera/nlp_flow/components/research/training/data/governance/resources/templates`.

No code license has been declared for this extracted repository.
