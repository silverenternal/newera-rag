# Local document ingestion

NewEra's local upload workflow covers collection registration, review, commit, and immediate CPU evidence search. It uses the same authorization checks, immutable source records, native chunk hashes, and revocation events as the other governance workflows.

## Research and design choices

| Project | Practice evaluated | NewEra implementation |
| --- | --- | --- |
| [LlamaIndex ingestion and document management](https://developers.llamaindex.ai/python/examples/ingestion/document_management_pipeline/) | Skip transformations for matching document hashes and refresh changed documents. | Compare the extracted text hash per text file or PDF page. Reuse unchanged record IDs. |
| [Haystack DocumentWriter](https://docs.haystack.deepset.ai/docs/documentwriter) | Make duplicate handling explicit with skip, overwrite, or failure policies. | Show the operation and affected source names in the review. Preserve individual evidence revisions and retire old references when the new revision commits. |
| [pypdf text extraction](https://github.com/py-pdf/pypdf/blob/main/docs/user/extract-text.md) | Extract text page by page with a lightweight, local parser. | Use pypdf as an optional, resource-bounded subprocess. NewEra chunks the returned text and owns citation generation. |
| [PyMuPDF text recipes](https://pymupdf.readthedocs.io/en/latest/recipes-text.html) and [Docling](https://docling.ai/) | Preserve layout, reading order, tables, or more detailed provenance when needed. | Start with digital text and page ordinals. Layout extraction and OCR would need separately evaluated provenance contracts. |

## Setup and use

Initialize a workspace, then explicitly register a review collection. Choose a different name for each collection. The collection expires after the specified number of days and grants local content review.

```sh
python -m pip install '.[governance-web,pdf]'
newera-governance --workspace "$PWD" init
newera-governance --workspace "$PWD" register-local --dataset lab-notes --review-days 30

newera-governance-http --workspace "$PWD" \
  --artifact-dir /absolute/private/artifacts \
  --token-file /absolute/private/token --port 8765
```

Open the loopback service in a browser and enter your access token. In **接入本地资料**, load authorized collections, choose one, select files, and click **预审变更**. Review the write, keep, and retire counts, then choose **确认写入**. Save the receipt if you need to keep the commit ID. Use **检索本批资料** to open **检索原文** with the current batch selected, or choose records manually in **检索范围**. See the [document evidence workflow](document-evidence.md) for optional OCR, table extraction, and portable verification.

Reupload a revised document under the same filename to review its changes. Enter filenames under **撤回现有资料** to remove their active references. A commit only considers the files or withdrawals listed in that batch. A conflicting catalog write requires a fresh review.

## Ten delivered improvements

| Round | Capability | Acceptance |
| --- | --- | --- |
| 1 | Expiring local-review collections | Register by CLI and discover through the authenticated API and browser. Ordinary dataset IDs are ineligible for upload. |
| 2 | Bounded multi-file input | Submit file bytes with relative labels. Reject traversal, empty files, oversized bodies, and unsupported extensions. |
| 3 | Native text and source-code chunks | Retrieve a UTF-8 excerpt with the NewEra source record and chunk identity. |
| 4 | Optional PDF parser | Extract digital PDF text per page and retain original page numbers across blank pages. |
| 5 | Read-only preflight | Report new, updated, unchanged, withdrawn and absent items. An empty catalog remains uncreated during review. |
| 6 | Incremental reuse | Preserve identical page or file records. An unchanged commit does not advance the catalog generation. |
| 7 | Atomic replacement | Apply all writes and revocations together. A mid-batch failure leaves the prior catalog intact. |
| 8 | Explicit withdrawal | Retire named active revisions and recheck them on later evidence requests. |
| 9 | Durable retry receipt | Bind approval to source bytes, extracted text, registry, and catalog generation. A retry of a successful commit returns the stored receipt. |
| 10 | Search after commit | Discover the current records, search via CPU, and reject reads against a retired record ID. |

## Local API and boundaries

All endpoints require the existing loopback bearer-token guard. Call `GET /v1/local-upload/collections` to discover eligible collections. Send `POST /v1/local-upload/review` with `dataset_id` and at least one file or withdrawal. Each file is an object containing `name` and standard `base64`-encoded bytes. `withdraw` is a list of matching relative names. Submit the same payload with the returned `approval` to `POST /v1/local-upload/apply`. On `409 local_upload_review_changed`, review again before submitting.

Limits are 12 changes, 512 KiB per file, and 1 MiB of combined file bytes or extracted text. PDF extraction permits up to 24 pages per file and uses per-process and combined batch time limits. PDF offsets refer to extracted page text. Encrypted PDFs are rejected. Scanned PDFs require a configured OCR language for text extraction. PDF pages without text are omitted and the plan reports both extracted and original page counts.

The CPU path uses current catalog authorization. Publishing a hybrid GPU snapshot remains its own controlled operation. A withdrawal retires active evidence in NewEra. Previously exported files are separate copies, and physical removal of retired content uses the catalog purge workflow.
