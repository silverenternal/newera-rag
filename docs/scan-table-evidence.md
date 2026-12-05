# Scanned table evidence

NewEra's review flow connects document ingestion, extraction review, retrieval and evidence verification. Scanned and digital tables share the same record and cell workflow.

## Use the workflow

1. Set up an expiring local audit collection as described in [local ingestion](local-ingestion.md). Install `.[governance-web,pdf-scan]` for scanned tables or add `pdf-layout` for digital PDF tables. The service uses local Poppler (`pdftoppm`), Tesseract and language data. It discovers the installed OCR languages at runtime.
2. In **接入本地资料**, load a collection and open **PDF 提取设置**. Select the OCR languages and enable **恢复扫描页的完整网格**. Choose a PDF and click **预审变更**. **检查页与表** shows table samples and warnings for incomplete grids, uncertain cell text, or words that cross cell boundaries.
3. Confirm the changes, then click **检索本批资料**. Under **文档范围**, choose **扫描表格**, **数字 PDF 表格**, or **全部结构化表格**. Open **查看表格与引用单元格** on a result. Matching values are highlighted. Click a populated cell to view its exact row, column and available page location.
4. Select up to 16 cells. **核验所选单元格** opens the receipt in **核验并复用证据**. **下载单元格证据** produces a JSON file that another authorized session can verify with the same evidence import control. The verifier reloads the current table and checks the chosen text, locations and immutable revision.

Research and cross-query evaluation sit alongside this flow. Hybrid index publication and training eligibility retain their own controls.

## Ten delivered improvements

| Round | Capability |
| --- | --- |
| 1 | Discover scanned-table support from the service's installed rasterizer, OCR tool, language packs and Pillow. |
| 2 | Detect multiple independent, fully ruled grids in a bounded raster page and preserve their reading order. |
| 3 | Remove confirmed grid lines before OCR, assign words by geometric overlap, and preserve empty cells. |
| 4 | Retain page OCR and report incomplete grids, unassigned words and low-confidence cells. A raster table can also be recovered on a page that already contains a text layer. |
| 5 | Preview extracted rows and columns before committing and bind their geometry to each immutable table record. |
| 6 | Search scanned and digital tables together or separately, with the committed batch selected in the primary workspace. |
| 7 | Open a result as a selectable grid with row and column numbers, cell locations and a position indicator for scans. |
| 8 | Package exact selected values and their locations as portable evidence. Previously imported digital tables still support row and column references. |
| 9 | Verify a cell package using the common evidence entry point, reject tampering and reject revoked table records. |
| 10 | Preserve unchanged scan records and protect their table parts from accidental retirement when processing options change. Validate the parser, catalog, API and browser together. |

## Research and design choices

- PaddleOCR's wired and wireless pipelines and Docling's TableFormer model couple table structure with word or cell geometry. NewEra separates grid detection from local transcription and preserves the resulting cell coordinates beside the text. [PaddleOCR table pipeline](https://www.paddleocr.ai/v3.5.0/en/version3.x/pipeline_usage/table_recognition_v2.html), [Docling model catalog](https://docling-project.github.io/docling/usage/model_catalog/)
- OpenCV demonstrates directional line isolation with morphology. The bounded NewEra adapter uses directional pixel runs and accepts connected grids with complete row and column intersections. It runs with Pillow and shares Poppler and Tesseract with the PDF OCR path. There are no table-model weights to download. [OpenCV morphology tutorial](https://docs.opencv.org/3.4.3/dd/dd7/tutorial_morph_lines_detection.html), [Tesseract TSV](https://tesseract-ocr.github.io/tessdoc/Command-Line-Usage.html#tsv-output)
- Microsoft's Table Transformer, PubTables and GriTS distinguish structure, cell content and position. Regression fixtures check these axes separately using known raster grids, cell values, page bounds and an incomplete-grid case. The tests measure the exercised fixtures. They do not claim accuracy on PubTables or across arbitrary scans. [Microsoft Table Transformer and GriTS](https://github.com/microsoft/table-transformer)

## API

- `GET /v1/local-upload/capabilities` adds the boolean `scan_tables`. Review and apply accept `pdf_options: {"scan_tables": true, "ocr_languages": ["eng"]}`. Add `"tables": true` for native PDF tables. Use the same settings for review and apply.
- `POST /v1/query/preview` accepts `document_kind: "table"` for both table sources, or `"scan_grid"` and `"pdfplumber"` separately. `POST /v1/query/table` returns the authorized grid with optional `cell_locations`.
- `POST /v1/query/table/evidence` takes `dataset_id`, the stable `record_id` and one-based coordinates under `cells`, for example `[[1, 2], [2, 2]]`. The response is a `newera-table-cell-evidence-v1` pack.
- Verify with `POST /v1/query/verify-evidence-pack` using `{"dataset_id": "...", "record_ids": ["..."], "pack": ...}`. The existing excerpt bundle schemas also use this endpoint.

## Supported input

Standard scan mode handles complete, axis-aligned ruled grids. [Complex scan mode](complex-table-evidence.md) adds bounded deskew, rectangular merges, aligned borderless candidates and evidence across proposed continuation pages. Page OCR remains available for those cases. Numeric or high-stakes values should be checked against the original scan. Verification confirms the current authorization and consistency of the stored extraction and reference. It does not independently judge OCR accuracy.

Coordinates are relative to the rendered page for scans and measured in top-left PDF points for native tables. The PDF stays in local request memory. The catalog stores extracted text, structure and provenance. Existing upload and time bounds apply. A scanned grid is capped at 320 cells, and a PDF at 32 extracted tables.
