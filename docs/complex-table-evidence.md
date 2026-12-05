# Complex scanned tables and cross-page evidence

NewEra uses the same workflow for complex scans and ordinary documents. **Import and review → find source text → open the table → select and verify cells**. The additional scan mode is opt-in.

## Use the workflow

1. Install the `pdf-scan` extra and configure Poppler, Tesseract and the desired local OCR languages, as in the [scan setup](scan-table-evidence.md).
2. In **接入本地资料**, enable scan tables, select an OCR language, and enable **尝试纠偏、合并格与无边框结构**. Run **预审变更**. Open **检查页与表** to review structural samples, inferred layouts, OCR warnings and likely page continuations.
3. Open **检索本批资料** and use **复杂扫描表格** to find inferred, merged or deskewed tables. Use **扫描表格** for all raster tables. **查看表格与引用单元格** renders actual row and column spans. The selected cell shows its page-relative source location.
4. For an adjacent candidate, choose **查看第 N 页续表候选** and verify the section yourself. Selections persist when switching between candidates. Select up to 16 populated cells across up to four pages of the same document, then verify or download the JSON. Each page keeps its own authorized table record, source geometry and digest.

## Ten optimization rounds

| Round | Delivered behavior |
| --- | --- |
| 1 | Expose opt-in processing on the existing review and commit endpoints and in the ingestion UI. |
| 2 | Estimate small in-plane tilt with bounded local projection scoring and retry OCR when a corrected page yields no words. |
| 3 | Map corrected table and cell locations back to the original rendered page, preserving quadrilaterals in citations. |
| 4 | Reconstruct horizontal or vertical rectangular merged cells only within a complete outer frame and with unambiguous divider evidence. |
| 5 | Display merged spans in preflight and evidence review. Export one cell reference for the merged anchor. |
| 6 | Propose borderless tables from repeated alignments and wide gutters, require consistent numeric evidence across data rows, and mark the result for review. |
| 7 | Filter complex scanned results within the existing CPU query. Preserve unchanged records and protect previous complex extractions when users change settings. |
| 8 | Show adjacent-section candidates based on page edges, repeated headers and aligned columns. Restrict query-time candidates to the current authorized selection. |
| 9 | Verify multi-page cell packages under one live authorization check, with each cell tied to its individual page record. |
| 10 | Preserve user selections while opening neighboring sections and verify downloaded JSON through the existing evidence UI. |

## Research and design choices

- Camelot's Stream and Network modes use whitespace and repeated alignment. Its learned parser addresses layouts that heuristics miss. NewEra's first borderless scan adapter uses conservative OCR alignment and exposes its proposals before commit. [Camelot parser internals](https://github.com/camelot-dev/camelot/blob/master/docs/user/how-it-works.rst)
- PaddleOCR separates orientation, unwarping and table structure. Tesseract likewise documents sensitivity to skew. NewEra implements bounded in-plane correction and explicitly carries the inverse projection into evidence. [PaddleOCR PP-StructureV3](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/PP-StructureV3.html), [Tesseract input quality](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)
- PubTables-v2 and POTATR treat page layouts and multi-page association as table-structure tasks. NewEra proposes links from explainable layout signals and preserves separately verifiable, page-local cell records in a shared package. [PubTables-v2](https://arxiv.org/abs/2512.10888), [POTATR](https://arxiv.org/abs/2606.09788)

## API

- Review and apply accept `pdf_options: {"scan_tables": true, "advanced_tables": true, "ocr_languages": ["eng"]}`. The review may carry `preview_spans` on a table sample and `continuation_candidates` on the document.
- Search accepts `document_kind: "complex_scan"`. A merged cell's position can contain `row_span` and `column_span`. Covered positions point to the one-based anchor under `covered_by`. Deskewed positions carry `quad` and a normalized bounding box in the original rendered page. For inferred cells, `location_kind: "recognized_text"` means the coordinates delimit the recognized words.
- Read a table using `POST /v1/query/table` with `dataset_id`, `record_id` and optional `record_ids`. The optional array is the authorized selection in which to look for adjacent candidates. A candidate identifies a table independently of whether it appeared in the keyword hits.
- Post `{"dataset_id":"lab","sections":[{"record_id":"...","cells":[[2,2]]},{"record_id":"...","cells":[[2,2]]}]}` to `/v1/query/table/evidence`. Send the returned pack with its dataset and selected record IDs to `/v1/query/verify-evidence-pack`. Previous single-table packages use the same verification route.

## Limits and interpretation

Deskew covers strong small-angle rotation within ±4°. Perspective distortion, curved pages and ambiguous or nonrectangular spans remain review cases. Borderless proposals target steady multi-column blocks with a text header and numeric data. Their coordinates delimit the recognized words. Continuation candidates require a repeated header and compatible page geometry. Each candidate remains a separate source section for the reviewer to check. Verification confirms stored source, value, location and live authorization. OCR and inferred structure still warrant review against the source.
