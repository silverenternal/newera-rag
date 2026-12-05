# From a document to verifiable evidence

NewEra's main workflow is **connect → review extraction → search → verify and reuse**. Research, engine comparison and hybrid publishing use the same governed records and sit alongside this workflow.

## Try it

1. Follow the [local ingestion setup](local-ingestion.md) to initialize a workspace and register an expiring local review collection. Install `.[governance-web,pdf-layout]` for digital PDFs with ruled tables. To recognize scanned pages, put Poppler's `pdftoppm`, Tesseract and the desired Tesseract language data on the machine running NewEra.
2. In **接入本地资料**, load the authorized collections and choose files. Open **PDF 提取设置** to select up to three installed OCR languages or enable digital or scanned ruled-table extraction.
3. Click **预审变更** and open **检查页与表**. Each page reports the extraction method, warnings and a text sample. Check the write and retire lists before confirming.
4. Click **检索本批资料**. The query opens with the committed and unchanged batch records selected when the batch fits the 100-record search limit. Limit the result to digital pages, recognized scans, or structured tables when appropriate. For a table hit, open **查看表格与引用单元格** to reconstruct the complete authorized table and select cells for verification.
5. Select **核验本次证据** to check the current excerpts and sources, or download JSON and verify it later under **核验并复用证据**. JSON carries the selected quotes with their immutable source IDs, content digests, offsets, and available page or table location. Markdown is a reading copy.

For analytical work, use **研究与评测** for multi-step evidence research or CPU engine comparison. Hybrid indexing, publication comparison, cross-query benchmarks, and training review keep their existing workflow. The CPU path is available when a GPU snapshot has not been published.

## Ten optimization rounds

| Round | Delivered behavior |
| --- | --- |
| 1 | Authenticated runtime discovery reports optional PDF engines and installed OCR languages. |
| 2 | The default PDF parser keeps native text. Poppler and Tesseract extract text for pages with no text layer when the user enables OCR. |
| 3 | OCR records preserve the original page ordinal, chosen languages, page-relative recognition bounds, and mean word confidence. |
| 4 | pdfplumber extracts ruled digital tables as independently searchable records with their page, bounding box, rows and columns. |
| 5 | The import review shows extraction samples and omitted pages or table warnings before writing. |
| 6 | Approval binds extraction settings, text and provenance. Identical parts retain their IDs, and disabling a previously used extractor cannot silently retire its records. |
| 7 | A commit hands the batch selection to CPU search. Search can isolate digital pages, OCR pages or table records. |
| 8 | A table hit opens its complete row and cell structure after a fresh authorization check and record digest verification. |
| 9 | Portable evidence packs include the document provenance and verify cited records after unrelated writes. A revoked source still invalidates its citation. |
| 10 | The Web landing page leads from ingestion to verification. Multi-step research, engine evaluation, hybrid retrieval, and training review have visible branch entry points. |

## Research choices

- Docling models tables, reading order and bounding boxes as structured document components. RAGFlow's DeepDoc feeds OCR, table recognition and layout into downstream chunking. NewEra adopts separate page and table records so a quote has a clear provenance contract and can be retired through the same evidence system. [Docling](https://docling.ai/), [RAGFlow DeepDoc](https://github.com/infiniflow/ragflow/blob/main/docs/references/glossary.mdx)
- OCRmyPDF documents policies for pages that already carry text and for bounding OCR work. NewEra defaults to preserving text-bearing pages and uses a resource-bounded extractor, with Tesseract TSV providing recognition bounds and confidence. [OCRmyPDF advanced usage](https://github.com/ocrmypdf/OCRmyPDF/blob/main/docs/advanced.md), [Tesseract TSV](https://tesseract-ocr.github.io/tessdoc/Command-Line-Usage.html#tsv-output)
- pdfplumber exposes detected table rectangles and cell values; NewEra stores the serialized table as a native record and verifies it on read. GraphRAG shows the benefit of separate retrieval modes for deeper investigations; NewEra's current multi-step evidence research remains an optional branch within the local review product. [pdfplumber](https://github.com/jsvine/pdfplumber/blob/stable/README.md#extracting-tables), [GraphRAG query overview](https://microsoft.github.io/graphrag/query/overview/)

## API and limits

- `GET /v1/local-upload/capabilities` reports `pdf_text`, `pdf_tables`, and `ocr_languages`.
- Review and apply accept optional `pdf_options: {"tables": true, "ocr_languages": ["eng"]}`. Preserve those settings on apply. The review includes `page_report` and `extractions` for every submitted PDF. The receipt contains `records` and `kept_records` for the batch.
- `POST /v1/query/preview` accepts `document_kind` of `all`, `pdf_text`, `tesseract`, `pdfplumber`, `scan_grid`, or `table`. For a table hit, call `POST /v1/query/table` with `dataset_id` and the hit's stable `record_id`. The response contains row arrays, a citation and the reconstructed table digest.
- The preview exports version 2 packs. Verify via `POST /v1/query/verify-evidence-pack` with `dataset_id`, `record_ids`, and `pack`. For version 2, the record IDs can be the keys of `pack.source_groups`. Older packs still use their original scope and freshness rules.
- Page OCR runs locally on pages without extractable text. Scan-grid extraction can also OCR a raster-backed grid while preserving the existing page text. It is a transcription and can misread characters. Scanned tables can be searched as OCR text. Enabling scan grids also recovers rows and columns in complete, axis-aligned ruled tables. See [scan table evidence](scan-table-evidence.md) for cell-level verification and limits. PDF coordinates use a top-left origin, either normalized page fractions for OCR or PDF points for a table. Citation character offsets are offsets into the extracted artifact.
- The existing upload limits still apply. Each PDF allows 24 pages, up to 32 extracted tables in total and 8 per page, and a 512 KiB extracted-text budget. Large layouts are reported in the review. The PDF itself stays in the request and temporary process memory; NewEra retains extracted content and provenance in its governed catalog.
