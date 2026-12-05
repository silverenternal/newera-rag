"""Isolated local PDF extraction worker. Coordinates use a top-left origin."""
from collections import defaultdict
import csv
from io import BytesIO, StringIO
import json
import os
import resource
import subprocess
import sys


def _ocr(raw: bytes, page: int, languages: list[str]) -> tuple[str, dict]:
    image = subprocess.run(
        ["pdftoppm", "-f", str(page), "-l", str(page), "-singlefile", "-scale-to", "2200",
         "-gray", "-png", "-"],
        input=raw, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=4,
    ).stdout
    environment = {**os.environ, "OMP_THREAD_LIMIT": "1"}
    tsv = subprocess.run(
        ["tesseract", "stdin", "stdout", "-l", "+".join(languages), "tsv"],
        input=image, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=6, env=environment,
    ).stdout.decode()
    tokens = defaultdict(list)
    confidence = []
    boxes = []
    width = height = 0
    for row in csv.DictReader(StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row["level"] == "1":
            width, height = int(row["width"]), int(row["height"])
        if row["level"] != "5" or not row["text"] or not row["text"].strip():
            continue
        key = tuple(int(row[field]) for field in ("block_num", "par_num", "line_num"))
        tokens[key].append(row["text"].strip())
        confidence.append(float(row["conf"]))
        x, y, w, h = (int(row[field]) for field in ("left", "top", "width", "height"))
        boxes.append((x, y, x + w, y + h))
    source = {"method": "tesseract", "languages": languages}
    if boxes and width > 0 and height > 0:
        box = [min(box[0] for box in boxes) / width, min(box[1] for box in boxes) / height,
               max(box[2] for box in boxes) / width, max(box[3] for box in boxes) / height]
        source.update(bbox=[round(value, 5) for value in box], bbox_units="page_fraction",
                      mean_word_confidence=round(sum(confidence) / len(confidence), 1))
    return "\n".join(" ".join(line) for line in tokens.values()), source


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
        output = StringIO(newline="")
        writer = csv.writer(output)
        writer.writerows(rows)
        text = output.getvalue()
        if len(text.encode()) > 16 * 1024:
            continue
        x0, top, x1, bottom = table.bbox
        source = {"method": "pdfplumber", "page": number, "table": index,
                  "bbox": [round(value, 2) for value in (x0, top, x1, bottom)], "bbox_units": "pdf_points",
                  "rows": len(rows), "columns": len(rows[0])}
        parts.append({"text": text, "source": source})
    return parts, "some_tables_omitted" if len(parts) < len(found) else None


def extract(raw: bytes, languages: list[str], tables: bool) -> dict:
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
            if not content.strip() and languages:
                content, source = _ocr(raw, number, languages)
                source["page"] = number
            if content.strip():
                parts.append({"text": content, "source": source})
            else:
                status["warnings"].append("no_text_after_ocr" if languages else "no_text_layer")
            status["method"] = source["method"] if content.strip() else "omitted"
            found = []
            if layout is not None:
                found, warning = _tables(layout.pages[number - 1], number, 32 - total_tables)
                parts.extend(found)
                total_tables += len(found)
                if warning:
                    status["warnings"].append(warning)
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
        payload = extract(raw, options["ocr_languages"], options["tables"])
    except (OSError, subprocess.SubprocessError):
        payload = {"error": "OCR renderer or recognizer failed; check installed languages or use a smaller batch"}
    except ValueError as error:
        messages = {"encrypted_pdf": "encrypted PDF is not supported", "page_limit": "PDF exceeds the 24-page limit",
                    "text_limit": "PDF exceeds the 512 KiB extracted text limit"}
        payload = {"error": messages.get(str(error), "invalid PDF or unsupported document layout")}
    sys.stdout.write(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
