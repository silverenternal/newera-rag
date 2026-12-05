"""Isolated PDF text extraction. Page positions always refer to extracted text."""
from io import BytesIO
import json
import resource
import sys


def main() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_CPU, (6, 7))
    from pypdf import PdfReader

    reader = PdfReader(BytesIO(sys.stdin.buffer.read(524289)))
    if reader.is_encrypted or not 1 <= len(reader.pages) <= 24:
        raise ValueError("encrypted PDF or page count exceeds bounds")
    pages = []
    extracted = 0
    for index, page in enumerate(reader.pages, 1):
        content = page.extract_text() or ""
        extracted += len(content.encode())
        if extracted > 512 * 1024:
            raise ValueError("extracted PDF text exceeds limit")
        if content.strip():
            pages.append([index, content])
    if not pages:
        raise ValueError("PDF has no extractable text")
    sys.stdout.write(json.dumps({"pages": pages, "page_count": len(reader.pages)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
