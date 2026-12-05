"""Review and atomically apply local, audit-only document revisions."""

from __future__ import annotations

import base64
import binascii
from contextlib import nullcontext
import csv
from io import StringIO
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import fcntl
import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path, PurePosixPath
import re
from shutil import which
import signal
import subprocess
import sys
from time import monotonic
from tempfile import NamedTemporaryFile
from urllib.parse import quote

from ...policy.contract import Purpose, decide_access, local_reviewer_id
from ...provenance.identity import canonical_json
from ...provenance.records import chunk_record
from ...runtime.context import current_runtime_context
from ...runtime.store import GovernanceStore
from .scoped_snapshot import scoped_catalog
from .table_layout import adjacent_sections

_TEXT = {".md": "document", ".txt": "document", ".rst": "document",
         ".py": "python", ".rs": "code", ".cpp": "code", ".js": "code", ".ts": "code"}
_LANGUAGES = {".py": "python", ".rs": "rust", ".cpp": "cpp", ".js": "javascript", ".ts": "typescript"}
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
_SHA = re.compile(r"[a-f0-9]{64}\Z")
_LIMIT = 512 * 1024
_TOTAL = 1024 * 1024
_KIND = "local_upload_v1"
_LANGUAGE = re.compile(r"(?:script/)?[A-Za-z][A-Za-z0-9_]{0,39}\Z")


@dataclass(frozen=True)
class DocumentPart:
    text: str
    source: dict
    locations: list | None = None

    def text_sha256(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()


class StaleUpload(RuntimeError):
    """The proposed change requires a new review."""


def _digest(value: object) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _load_registry(path: Path) -> tuple[bytes, dict]:
    limit = 8 * 1024 * 1024
    with path.open("rb") as handle:
        raw = handle.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("registry exceeds the 8 MiB limit")
    value = json.loads(raw)
    if not isinstance(value, dict) or not isinstance(value.get("datasets"), list):
        raise ValueError("registry has no datasets")
    return raw, value


def register(dataset: str, review_days: int) -> dict:
    """Provision a dedicated private local-audit collection in the configured registry."""
    if not isinstance(dataset, str) or not _ID.fullmatch(dataset) or type(review_days) is not int or not 1 <= review_days <= 365:
        raise ValueError("invalid local collection name or review period")
    path = current_runtime_context().registry_path
    lock_path = path.with_name(path.name + ".local-upload.lock")
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        raw, registry = _load_registry(path)
        if any(item.get("id") == dataset for item in registry["datasets"] if isinstance(item, dict)):
            raise ValueError("dataset ID already exists")
        expiry = (datetime.now(UTC) + timedelta(days=review_days)).isoformat(timespec="seconds")
        entry = {"id": dataset, "layer": "local_audit", "content_access": "local_review_only",
                 "access_valid_until": expiry, "routes": {}, "local_upload": _KIND}
        registry["datasets"].append(entry)
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                temporary = Path(handle.name)
                handle.write((json.dumps(registry, ensure_ascii=False, indent=2) + "\n").encode())
                handle.flush()
                os.fsync(handle.fileno())
            if path.read_bytes() != raw:
                raise PermissionError("registry changed during collection registration")
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return {"dataset_id": dataset, "access": "local_review_only", "review_until": expiry}


def _dataset(root: Path, dataset: str) -> tuple[str, str]:
    if not isinstance(dataset, str) or not _ID.fullmatch(dataset):
        raise ValueError("invalid local upload collection ID")
    registry = current_runtime_context().registry_path
    raw, value = _load_registry(registry)
    rows = [item for item in value["datasets"] if isinstance(item, dict) and item.get("id") == dataset]
    if (len(rows) != 1 or rows[0].get("local_upload") != _KIND
            or rows[0].get("layer") != "local_audit"
            or rows[0].get("content_access") != "local_review_only" or rows[0].get("routes")):
        raise PermissionError("dataset is not a dedicated local-audit upload collection")
    inventory, _ = scoped_catalog(root, [dataset])
    revision = hashlib.sha256(raw).hexdigest()
    expiry = inventory["datasets"][0]["access_valid_until"]
    expires_at = datetime.fromisoformat(expiry) if isinstance(expiry, str) else None
    if (inventory["registry_sha256"] != revision or expires_at is None
            or expires_at.tzinfo is None or expires_at <= datetime.now(UTC)):
        raise PermissionError("local collection review is expired or changed")
    return revision, expiry


def collections(root: Path) -> dict:
    """List registered, currently authorized upload collections."""
    _, registry = _load_registry(current_runtime_context().registry_path)
    available = []
    for row in registry["datasets"]:
        if not isinstance(row, dict) or row.get("local_upload") != _KIND:
            continue
        dataset = row.get("id")
        try:
            _, expiry = _dataset(root, dataset)
        except (PermissionError, ValueError):
            continue
        available.append({"dataset_id": dataset, "review_until": expiry})
    return {"collections": sorted(available, key=lambda item: item["dataset_id"])}


def _name(value: object) -> str:
    if (not isinstance(value, str) or not 1 <= len(value) <= 180 or "\\" in value
            or any(ord(char) < 32 for char in value) or "#" in value
            or any(part in {"", ".", ".."} or part.startswith(".") for part in value.split("/"))):
        raise ValueError("invalid relative upload name")
    if PurePosixPath(value).suffix.casefold() not in {*_TEXT, ".pdf"}:
        raise ValueError("unsupported local document type")
    return value


def _decode(value: object) -> bytes:
    if not isinstance(value, str) or len(value) > ((_LIMIT + 2) // 3) * 4:
        raise ValueError("file exceeds upload limit")
    try:
        raw = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error) as error:
        raise ValueError("invalid base64") from error
    if not raw or len(raw) > _LIMIT:
        raise ValueError("file is empty or exceeds upload limit")
    return raw


def capabilities() -> dict:
    """Report optional extractors available on this machine."""
    pdf = find_spec("pypdf") is not None
    languages = []
    if pdf and which("pdftoppm") and which("tesseract"):
        try:
            result = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True,
                                    timeout=2, check=True)
            languages = sorted({line for line in result.stdout.splitlines()
                                if _LANGUAGE.fullmatch(line) and line not in {"osd", "equ"}})
        except (OSError, subprocess.SubprocessError):
            pass
    return {"pdf_text": pdf, "pdf_tables": pdf and all(find_spec(module) is not None
                                                        for module in ("pdfplumber", "pdfminer", "pypdfium2", "PIL")),
            "ocr_languages": languages, "scan_tables": bool(languages) and find_spec("PIL") is not None}


def _pdf_options(value: object) -> dict:
    if not isinstance(value, dict) or set(value) - {"tables", "ocr_languages", "scan_tables", "advanced_tables"}:
        raise ValueError("invalid PDF extraction options")
    tables, languages = value.get("tables", False), value.get("ocr_languages", [])
    scan_tables = value.get("scan_tables", False)
    advanced_tables = value.get("advanced_tables", False)
    if type(advanced_tables) is not bool or (advanced_tables and scan_tables is not True):
        raise ValueError("advanced layouts require scanned table extraction")
    if type(scan_tables) is not bool or (scan_tables and not languages):
        raise ValueError("scanned table extraction requires at least one OCR language")
    if (type(tables) is not bool or not isinstance(languages, list) or len(languages) > 3
            or any(not isinstance(lang, str) or not _LANGUAGE.fullmatch(lang) for lang in languages)
            or len(set(languages)) != len(languages)):
        raise ValueError("choose up to three distinct installed OCR languages")
    options = {"tables": tables, "ocr_languages": languages}
    if scan_tables:
        options["scan_tables"] = True
    if advanced_tables:
        options["advanced_tables"] = True
    return options


def _extract_pdf(raw: bytes, deadline: float, options: dict) -> dict:
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise ValueError("PDF batch exceeded its extraction time limit")
    try:
        with subprocess.Popen([sys.executable, "-P", str(Path(__file__).with_name("local_upload_pdf.py")),
                               json.dumps(options)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, start_new_session=True) as process:
            try:
                result, _ = process.communicate(raw, timeout=min(30, remaining))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.communicate()
                raise
            if process.returncode:
                raise ValueError("PDF extraction failed or exceeded resource limits")
    except (subprocess.SubprocessError, OSError) as error:
        raise ValueError("PDF extraction timed out or could not run") from error
    parsed = json.loads(result)
    if "error" in parsed:
        raise ValueError(parsed["error"])
    if not parsed["parts"]:
        raise ValueError("PDF has no extractable text; select an installed OCR language for scans")
    return parsed


def _extract(name: str, raw: bytes, deadline: float, options: dict) -> tuple[dict[str, DocumentPart], dict]:
    suffix = PurePosixPath(name).suffix.casefold()
    if suffix != ".pdf":
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError("document must be valid UTF-8") from error
        if not text.strip() or "\x00" in text:
            raise ValueError("text file is empty or contains NUL")
        return {name: DocumentPart(text, {})}, {"pages": 1, "kind": _TEXT[suffix]}
    extracted = _extract_pdf(raw, deadline, options)
    parts = {}
    previews = []
    for item in extracted["parts"]:
        source = item["source"]
        ref = f"{name}#page={source['page']}"
        if "table" in source:
            ref += f"&table={source['table']}"
        locations = item.get("locations")
        if locations is not None:
            source["cell_layout_sha256"] = _digest(locations)
        parts[ref] = DocumentPart(item["text"], source, locations)
        preview = {"ref": ref, "source": source, "sample": item["text"][:240]}
        if "preview_rows" in item:
            preview["preview_rows"] = [[cell[:96] for cell in row] for row in item["preview_rows"]]
            if source.get("layout") == "merged" and locations:
                preview["preview_spans"] = [
                    [{key: cell[key] for key in ("covered_by", "row_span", "column_span") if key in cell}
                     for cell in row[:8]] for row in locations[:4]
                ]
        previews.append(preview)
    meta = {"pages": extracted["page_count"], "kind": "document", "pdf_options": options,
            "page_report": extracted["report"], "extractions": previews}
    if options.get("advanced_tables"):
        scans = {ref: part for ref, part in parts.items() if part.source.get("method") == "scan_grid"}
        by_page = {}
        for ref, part in scans.items():
            header = next(csv.reader(StringIO(part.text, newline="")))
            by_page.setdefault(part.source["page"], []).append((ref, part, header))
        links = []
        for page, candidates in sorted(by_page.items()):
            following = by_page.get(page + 1, [])
            matches = [(left, right) for left, part, header in candidates for right, neighbor, next_header in following
                       if adjacent_sections(part.source, header, part.locations,
                                            neighbor.source, next_header, neighbor.locations)]
            links.extend({"previous": left, "following": right} for left, right in matches
                         if sum(old == left for old, _ in matches) == 1 and sum(new == right for _, new in matches) == 1)
        if links:
            meta["continuation_candidates"] = links
    return parts, meta


def _prepare(request: dict) -> tuple[str, dict[str, tuple[dict, dict[str, DocumentPart]]], str]:
    if set(request) - {"dataset_id", "files", "withdraw", "approval", "pdf_options"}:
        raise ValueError("unknown local import field")
    dataset = request.get("dataset_id")
    files, withdraw = request.get("files", []), request.get("withdraw", [])
    if (not isinstance(dataset, str) or not _ID.fullmatch(dataset)
            or not isinstance(files, list) or not isinstance(withdraw, list)
            or not 1 <= len(files) + len(withdraw) <= 12):
        raise ValueError("specify an upload collection and 1–12 changes")
    options = _pdf_options(request.get("pdf_options", {}))
    prepared = {}
    total = 0
    extracted_total = 0
    deadline = monotonic() + 40
    available = None
    for item in files:
        if not isinstance(item, dict) or set(item) != {"name", "base64"}:
            raise ValueError("invalid upload file")
        name, raw = _name(item["name"]), _decode(item["base64"])
        total += len(raw)
        if total > _TOTAL or name in prepared:
            raise ValueError("upload batch is too large or contains duplicate names")
        if PurePosixPath(name).suffix.casefold() == ".pdf":
            if available is None:
                available = capabilities()
            if not available["pdf_text"]:
                raise ValueError("PDF upload requires newera-rag[pdf]")
            if options["tables"] and not available["pdf_tables"]:
                raise ValueError("table extraction requires newera-rag[pdf-layout]")
            if options.get("scan_tables") and not available["scan_tables"]:
                raise ValueError("scanned tables require Pillow, Poppler, Tesseract and language data")
            if set(options["ocr_languages"]) - set(available["ocr_languages"]):
                raise ValueError("OCR requires Poppler, Tesseract and the selected language data")
        parts, metadata = _extract(name, raw, deadline, options)
        extracted_total += sum(len(part.text.encode()) for part in parts.values())
        if extracted_total > _TOTAL:
            raise ValueError("extracted text batch exceeds the total limit")
        parts_sha = _digest({ref: [part.text_sha256(), part.source] for ref, part in parts.items()})
        prepared[name] = ({"sha256": hashlib.sha256(raw).hexdigest(), "parts_sha256": parts_sha, **metadata}, parts)
    for value in withdraw:
        name = _name(value)
        if name in prepared:
            raise ValueError("duplicate upload or withdrawal")
        prepared[name] = ({"withdraw": True}, {})
    return dataset, prepared, _digest({name: data for name, (data, _) in prepared.items()})


def _legacy_payload(prepared: dict) -> str | None:
    """Recognize the original payload identity when replaying a pre-layout receipt."""
    previous = {}
    for name, (metadata, parts) in prepared.items():
        options = metadata.get("pdf_options", {})
        if options.get("tables") or options.get("ocr_languages"):
            return None
        if metadata.get("withdraw"):
            previous[name] = {"withdraw": True}
        else:
            previous[name] = {key: metadata[key] for key in ("sha256", "pages", "kind")}
            previous[name]["parts_sha256"] = _digest({ref: part.text_sha256() for ref, part in parts.items()})
    return _digest(previous)


def _previous_layout_payload(prepared: dict) -> str | None:
    """Preserve existing receipts created before cell geometry was recorded."""
    previous = {}
    for name, (metadata, parts) in prepared.items():
        if metadata.get("pdf_options", {}).get("scan_tables"):
            return None
        if not any(part.locations is not None for part in parts.values()):
            previous[name] = metadata
            continue
        sources = {ref: {key: value for key, value in part.source.items() if key != "cell_layout_sha256"}
                   for ref, part in parts.items()}
        previous[name] = {**metadata,
                          "parts_sha256": _digest({ref: [part.text_sha256(), sources[ref]] for ref, part in parts.items()}),
                          "extractions": [{"ref": item["ref"], "source": sources[item["ref"]], "sample": item["sample"]}
                                          for item in metadata["extractions"]]}
    return _digest(previous)


def _plan(store, dataset, prepared, registry_revision, payload):
    generation = store.generation() if store else 0
    changes = []
    for name, (metadata, parts) in sorted(prepared.items()):
        rows = (store.connection.execute(
            "SELECT id,record_id,content_sha256,json_extract(metadata_json,'$.document_source') AS document_source "
            "FROM records WHERE dataset_id=? AND split='train' AND revoked=0 "
            "AND json_extract(metadata_json,'$.local_upload_name')=? ORDER BY record_id LIMIT 57",
            (dataset, name),
        ).fetchall() if store else [])
        active = {row["record_id"]: row for row in rows}
        if len(rows) > 56 or len(active) != len(rows):
            raise PermissionError("local upload has conflicting active revisions")
        sources = {ref: json.loads(row["document_source"] or "{}") for ref, row in active.items()}
        options = metadata.get("pdf_options")
        if options is not None:
            if not options["tables"] and any(source.get("method") == "pdfplumber" for source in sources.values()):
                raise ValueError("enable table extraction when replacing a PDF with existing tables")
            if not options.get("scan_tables") and any(source.get("method") == "scan_grid" for source in sources.values()):
                raise ValueError("enable scanned table extraction when replacing a PDF with existing scanned tables")
            if not options.get("advanced_tables") and any(
                    source.get("layout") or source.get("deskew_degrees")
                    for source in sources.values() if source.get("method") == "scan_grid"):
                raise ValueError("enable advanced layouts when replacing a PDF with advanced scanned tables")
            if not options["ocr_languages"] and any(source.get("method") == "tesseract" and ref not in parts
                                                     for ref, source in sources.items()):
                raise ValueError("select an OCR language when replacing a PDF with existing scanned pages")
        updates, retained = [], []
        for ref, part in parts.items():
            if ref in active and active[ref]["content_sha256"] == part.text_sha256() and sources[ref] == part.source:
                retained.append(ref)
            else:
                updates.append(ref)
        retired_refs = [ref for ref in active if ref not in retained]
        removed = [active[ref]["id"] for ref in retired_refs]
        kind = ("withdraw" if removed else "absent") if metadata.get("withdraw") else (
            "unchanged" if not updates and not removed else "update" if rows else "add")
        changes.append({"name": name, "operation": kind, **metadata, "parts": len(parts),
                        "write": updates, "keep": retained, "retire": removed, "retire_sources": retired_refs,
                        "kept_records": [{"record_id": active[ref]["id"], "source": ref} for ref in retained]})
    plan = {"schema": "newera-local-upload-plan-v1", "dataset_id": dataset, "registry_sha256": registry_revision,
            "catalog_generation": generation, "payload_sha256": payload, "changes": changes}
    return {**plan, "approval": _digest(plan)}


def review(root: Path, database: Path, request: dict) -> dict:
    if "approval" in request:
        raise ValueError("review does not accept an approval token")
    revision, _ = _dataset(root, request.get("dataset_id"))
    dataset, prepared, payload = _prepare(request)
    with (GovernanceStore(database, read_only=True) if database.exists() else nullcontext()) as store:
        if store is not None:
            store.connection.execute("BEGIN")
        return _plan(store, dataset, prepared, revision, payload)


def apply(root: Path, database: Path, request: dict) -> dict:
    from ..search.service import _ensure_private_import_database

    approval = request.get("approval")
    if not isinstance(approval, str) or not _SHA.fullmatch(approval):
        raise ValueError("confirm the current upload review token")
    revision, expiry = _dataset(root, request.get("dataset_id"))
    dataset, prepared, payload = _prepare(request)
    _ensure_private_import_database(database)
    with GovernanceStore(database) as store:
        conn = store.connection
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute("CREATE TABLE IF NOT EXISTS local_upload_receipts "
                         "(id TEXT PRIMARY KEY,dataset TEXT NOT NULL,payload TEXT NOT NULL,result TEXT NOT NULL)")
            prior = conn.execute("SELECT * FROM local_upload_receipts WHERE id=?", (approval,)).fetchone()
            if prior is not None:
                if (prior["dataset"] != dataset or (prior["payload"] != payload
                        and prior["payload"] not in (_legacy_payload(prepared), _previous_layout_payload(prepared)))):
                    raise PermissionError("approval is bound to another upload")
                conn.commit()
                return {**json.loads(prior["result"]), "replayed": True}
            plan = _plan(store, dataset, prepared, revision, payload)
            if plan["approval"] != approval:
                raise StaleUpload("local import changed after review")
            ingested, kept = [], []
            for change in plan["changes"]:
                name = change["name"]
                _, parts = prepared[name]
                kept.extend(change["kept_records"])
                for ref in change["write"]:
                    part = parts[ref]
                    text = part.text
                    record = {"dataset_id": dataset, "record_id": ref, "local_upload_name": name,
                              "source_url": f"urn:newera:local-upload:{dataset}:{quote(ref, safe='')}",
                              "upstream_revision": f"local-{plan['catalog_generation']}-{hashlib.sha256(text.encode()).hexdigest()}",
                              "license": "local-audit-only", "license_url": f"urn:newera:local-audit:{dataset}",
                              "split": "train", "domain": "local_documents", "task": "evidence_review",
                              "allowed_uses": [Purpose.AUDIT_CONTENT_REVIEW.value], "access_valid_until": expiry,
                              "source_grant_evidence": f"urn:newera:local-review:{dataset}",
                              "source_grant_sha256": _digest({"dataset": dataset, "expiry": expiry}), "content": text}
                    if part.source:
                        record["document_source"] = part.source
                    if part.locations is not None:
                        record["table_cells"] = part.locations
                    language = _LANGUAGES.get(PurePosixPath(name).suffix.casefold())
                    if language:
                        record["language"] = language
                    chunks = chunk_record(record, kind=change["kind"])
                    decision = decide_access({**record, "content_access": "local_review_only",
                                              "dataset_access_valid_until": expiry}, {}, Purpose.AUDIT_CONTENT_REVIEW,
                                             split="train", reviewer_id=local_reviewer_id())
                    store.ingest_record(record, decision, chunks, _in_transaction=True)
                    ingested.append({"record_id": record["id"], "source": ref})
                for key in change["retire"]:
                    store.revoke(key, "local document revision retired", approval, datetime.now(UTC).isoformat(),
                                 _in_transaction=True)
            if _dataset(root, dataset) != (revision, expiry):
                raise PermissionError("dataset authorization changed during upload")
            result = {"schema": "newera-local-upload-receipt-v1", "approval": approval,
                      "dataset_id": dataset, "catalog_generation": store.generation(), "records": ingested, "kept_records": kept,
                      "retired": sum(len(row["retire"]) for row in plan["changes"]),
                      "unchanged_parts": sum(len(row["keep"]) for row in plan["changes"]), "replayed": False}
            conn.execute("INSERT INTO local_upload_receipts VALUES (?,?,?,?)",
                         (approval, dataset, payload, json.dumps(result, ensure_ascii=False)))
            conn.commit()
            return result
        except BaseException:
            conn.rollback()
            raise
