"""Isolated local PDF extraction worker. Coordinates use a top-left origin."""
import csv
from io import BytesIO, StringIO
import json
import os
import resource
import subprocess
import sys

from newera.nlp_flow.components.research.training.data.governance.product.catalog import complex_scan, scan_grid


def _render(raw: bytes, page: int) -> bytes:
    return subprocess.run(
        ["pdftoppm", "-f", str(page), "-l", str(page), "-singlefile", "-scale-to", "2200",
         "-gray", "-png", "-"],
        input=raw, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=4,
    ).stdout


def _words(image: bytes, languages: list[str], *, sparse: bool = False) -> tuple[list[scan_grid.Word], tuple[int, int]]:
    environment = {**os.environ, "OMP_THREAD_LIMIT": "1"}
    command = ["tesseract", "stdin", "stdout", "-l", "+".join(languages)]
    if sparse:
        command.extend(("--psm", "11"))
    tsv = subprocess.run(
        [*command, "tsv"],
        input=image, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=6, env=environment,
    ).stdout.decode()
    words = []
    width = height = 0
    for row in csv.DictReader(StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row["level"] == "1":
            width, height = int(row["width"]), int(row["height"])
        if row["level"] != "5" or not row["text"] or not row["text"].strip():
            continue
        key = tuple(int(row[field]) for field in ("block_num", "par_num", "line_num"))
        x, y, w, h = (int(row[field]) for field in ("left", "top", "width", "height"))
        confidence = float(row["conf"])
        if w > 0 and h > 0 and 0 <= confidence <= 100:
            words.append(scan_grid.Word(key, row["text"].strip(), (x, y, x + w, y + h), confidence))
    return words, (width, height)


def _serialize(rows):
    output = StringIO(newline="")
    csv.writer(output).writerows(rows)
    return output.getvalue()


def _scanned(raw: bytes, number: int, languages: list[str], detect_tables: bool, remaining: int, *,
             table_only: bool = False, advanced_tables: bool = False):
    raster = _render(raw, number)
    grids, warnings = [], []
    correction = 0.0
    if detect_tables:
        from PIL import Image

        with Image.open(BytesIO(raster)) as rendered:
            grayscale = rendered.convert("L")
        if advanced_tables:
            grayscale, correction = complex_scan.deskew(grayscale)
        grids, incomplete = scan_grid.detect(grayscale, recover=complex_scan.merged_grid if advanced_tables else None)
        if incomplete:
            warnings.append("incomplete_scan_grid")
        if len(grids) > min(remaining, 8):
            warnings.append("some_tables_omitted")
        grids = grids[:min(remaining, 8)]
        if grids or correction:
            cleaned = BytesIO()
            scan_grid.erase(grayscale, grids).save(cleaned, "PNG")
            raster = cleaned.getvalue()
        if not grids and not warnings and not advanced_tables:
            warnings.append("no_supported_scan_grid")

    source = {"method": "tesseract", "languages": languages, "page": number}
    if table_only and not grids and not advanced_tables:
        return "", source, [], warnings
    words, size = _words(raster, languages)
    if advanced_tables and not words:
        words, size = _words(raster, languages, sparse=True)
    if words and all(size):
        boxes = [item.box for item in words]
        box = (min(box[0] for box in boxes), min(box[1] for box in boxes),
               max(box[2] for box in boxes), max(box[3] for box in boxes))
        source.update(complex_scan.source_geometry(box, size, correction), bbox_units="page_fraction",
                      mean_word_confidence=round(sum(word.confidence for word in words) / len(words), 1))
        if correction:
            source["deskew_degrees"] = correction

    parts = []
    proposals = []
    for grid in grids if all(size) else []:
        if isinstance(grid, complex_scan.MergedGrid):
            rows, locations, ambiguous = complex_scan.merged_cells(grid, words, size, correction)
            box = (grid.columns[0], grid.rows[0], grid.columns[-1], grid.rows[-1])
            has_spans = any((bottom - top, right - left) != (1, 1) for top, left, bottom, right in grid.spans)
            layout = "merged" if has_spans else None
        else:
            rows, locations, ambiguous = scan_grid.cells(grid, words, size)
            horizontal, vertical = grid
            box = (vertical[0].at, horizontal[0].at, vertical[-1].at, horizontal[-1].at)
            layout = None
            if correction:
                for line in locations:
                    for location in line:
                        x0, y0, x1, y1 = location["bbox"]
                        geometry = complex_scan.source_geometry((x0 * size[0], y0 * size[1],
                                                                 x1 * size[0], y1 * size[1]), size, correction)
                        location.update(geometry)
        proposals.append((rows, locations, ambiguous, complex_scan.source_geometry(box, size, correction), layout))
    if advanced_tables and not grids and not incomplete and all(size):
        proposals = [(rows, locations, 0, geometry, "aligned")
                     for rows, locations, geometry in complex_scan.aligned_tables(words, size, correction)]
        if proposals:
            warnings.append("aligned_table_review")
        else:
            warnings.append("no_supported_scan_grid")

    for index, (rows, locations, ambiguous, geometry, layout) in enumerate(proposals, 1):
        text = _serialize(rows)
        if index > min(remaining, 8) or not any(cell for row in rows for cell in row) or len(text.encode()) > 16 * 1024:
            if "some_tables_omitted" not in warnings:
                warnings.append("some_tables_omitted")
            continue
        table = {"method": "scan_grid", "page": number, "table": index, **geometry,
                 "bbox_units": "page_fraction", "rows": len(rows), "columns": len(rows[0]),
                 "languages": languages, "ambiguous_words": ambiguous}
        if layout:
            table["layout"] = layout
        if correction:
            table["deskew_degrees"] = correction
        parts.append({"text": text, "source": table, "locations": locations, "preview_rows": [row[:8] for row in rows[:4]]})
        if ambiguous and "unassigned_scan_words" not in warnings:
            warnings.append("unassigned_scan_words")
        if any(location.get("mean_word_confidence", 100) is not None and location.get("mean_word_confidence", 100) < 70
               for row in locations for location in row) and "low_confidence_scan_cells" not in warnings:
            warnings.append("low_confidence_scan_cells")
    return scan_grid.reading(words), source, parts, warnings


def _tables(page, number: int, remaining: int):
    if len(page.edges) > 2500 or len(page.chars) > 30_000:
        return [], "table_layout_limit"
    found = sorted(page.find_tables(), key=lambda table: (table.bbox[1], table.bbox[0]))
    parts = []
    for index, table in enumerate(found[:min(8, remaining)], 1):
        rows = table.extract()
        if (not 2 <= len(rows) <= 200 or not 2 <= len(rows[0]) <= 30
                or len(rows) * len(rows[0]) > 1000 or not any(cell for row in rows for cell in row)):
            continue
        text = _serialize(rows)
        if len(text.encode()) > 16 * 1024:
            continue
        x0, top, x1, bottom = table.bbox
        source = {"method": "pdfplumber", "page": number, "table": index,
                  "bbox": [round(value, 2) for value in (x0, top, x1, bottom)], "bbox_units": "pdf_points",
                  "rows": len(rows), "columns": len(rows[0])}
        locations = [[{"bbox": [round(value, 2) for value in box] if box else None} for box in row.cells]
                     for row in table.rows]
        parts.append({"text": text, "source": source, "locations": locations,
                      "preview_rows": [[cell or "" for cell in row[:8]] for row in rows[:4]]})
    return parts, "some_tables_omitted" if len(parts) < len(found) else None


def _has_raster(page) -> bool:
    resources = page.get("/Resources")
    if not resources:
        return False
    xobjects = resources.get_object().get("/XObject")
    if not xobjects:
        return False
    return any(item.get_object().get("/Subtype") == "/Image" for item in xobjects.get_object().values())


def extract(raw: bytes, languages: list[str], tables: bool, scan_tables: bool = False,
            advanced_tables: bool = False) -> dict:
    from pypdf import PdfReader

    reader = PdfReader(BytesIO(raw))
    if reader.is_encrypted:
        raise ValueError("encrypted_pdf")
    if not 1 <= len(reader.pages) <= 24:
        raise ValueError("page_limit")
    parts, report = [], []
    total_tables = 0
    size = 0
    layout = None
    try:
        if tables:
            import pdfplumber

            layout = pdfplumber.open(BytesIO(raw))
        for number, page in enumerate(reader.pages, 1):
            content = page.extract_text() or ""
            source = {"method": "pdf_text", "page": number}
            status = {"page": number, "warnings": []}
            found = []
            if not content.strip() and languages:
                content, source, found, warnings = _scanned(
                    raw, number, languages, scan_tables, 32 - total_tables, advanced_tables=advanced_tables)
                status["warnings"].extend(warnings)
            else:
                if layout is not None:
                    found, warning = _tables(layout.pages[number - 1], number, 32 - total_tables)
                    if warning:
                        status["warnings"].append(warning)
                if not found and scan_tables and _has_raster(page):
                    _, _, found, warnings = _scanned(
                        raw, number, languages, True, 32 - total_tables, table_only=True, advanced_tables=advanced_tables)
                    status["warnings"].extend(warnings)
            if content.strip():
                parts.append({"text": content, "source": source})
            else:
                status["warnings"].append("no_text_after_ocr" if languages else "no_text_layer")
            status["method"] = source["method"] if content.strip() else "omitted"
            parts.extend(found)
            total_tables += len(found)
            status["tables"] = len(found)
            report.append(status)
            size += (len(content.encode()) if content.strip() else 0) + sum(len(part["text"].encode()) for part in found)
            if size > 512 * 1024:
                raise ValueError("text_limit")
    finally:
        if layout is not None:
            layout.close()
    return {"parts": parts, "page_count": len(reader.pages), "report": report}


def main() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (768 * 1024 * 1024, 768 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_CPU, (10, 11))
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    options = json.loads(sys.argv[1])
    raw = sys.stdin.buffer.read(524289)
    try:
        payload = extract(raw, options["ocr_languages"], options["tables"], options.get("scan_tables", False),
                          options.get("advanced_tables", False))
    except (OSError, subprocess.SubprocessError):
        payload = {"error": "OCR renderer or recognizer failed; check installed languages or use a smaller batch"}
    except ValueError as error:
        messages = {"encrypted_pdf": "encrypted PDF is not supported", "page_limit": "PDF exceeds the 24-page limit",
                    "text_limit": "PDF exceeds the 512 KiB extracted text limit"}
        payload = {"error": messages.get(str(error), "invalid PDF or unsupported document layout")}
    sys.stdout.write(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
