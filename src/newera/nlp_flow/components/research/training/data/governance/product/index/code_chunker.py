"""Versioned, offset-preserving code chunk construction; does not publish an index."""

from __future__ import annotations

import heapq
import json
import subprocess
import sys
from collections.abc import Callable
from importlib.metadata import version
from typing import Any

from ...policy.contract import AccessDecision, Purpose
from ...provenance.identity import stable_id
from ...provenance.records import REQUIRED, chunk_record, content_hash, validate_record
from ...runtime.store import GovernanceStore
from ..graph.evidence import verify_record_digests

VERSION = "tree-sitter-symbol-v3"
_TYPES = {
    "python": {"function_definition", "class_definition"},
    "rust": {"function_item", "struct_item", "enum_item", "trait_item", "impl_item"},
    "cpp": {"function_definition", "class_specifier", "struct_specifier", "enum_specifier"},
}
_TEXT_LANGUAGE = "text"
_TEXT_CHUNKER_VERSION = "plain-text-token-window-v1"


def chunker_identity(language: str) -> tuple[str, str]:
    if language == _TEXT_LANGUAGE:
        return _TEXT_CHUNKER_VERSION, _TEXT_CHUNKER_VERSION
    if language not in _TYPES:
        raise ValueError("unsupported chunker language")
    grammar = f"tree-sitter={version('tree-sitter')};tree-sitter-{language}={version('tree-sitter-' + language)}"
    return VERSION, grammar


def _parser(language: str) -> Any:
    from tree_sitter import Language, Parser
    import tree_sitter_cpp
    import tree_sitter_python
    import tree_sitter_rust

    modules = {"python": tree_sitter_python, "rust": tree_sitter_rust, "cpp": tree_sitter_cpp}
    return Parser(Language(modules[language].language()))


def _name_node(node: Any) -> Any:
    name = node.child_by_field_name("name")
    if name is None and node.type == "impl_item":
        name = node.child_by_field_name("type")
    if name is None and node.type == "function_definition":
        name = node.child_by_field_name("declarator")
        while name is not None and name.type in {"function_declarator", "pointer_declarator", "reference_declarator"}:
            name = name.child_by_field_name("declarator")
    return name


def _parse_worker(language: str) -> None:
    """Parse in a disposable process: native parser failure cannot kill the caller."""
    data = sys.stdin.buffer.read(8 * 1024 * 1024 + 1)
    if len(data) > 8 * 1024 * 1024 or language not in _TYPES:
        raise ValueError("invalid parser input")
    root = _parser(language).parse(data).root_node
    has_error = root.has_error
    symbols: list[dict[str, Any]] = []
    stack = [(root, None)]
    while stack:
        node, parent_index = stack.pop()
        next_parent = parent_index
        if node.type in _TYPES[language]:
            name = _name_node(node)
            if name is not None and node.child_by_field_name("body") is not None and not node.has_error:
                # Tree-sitter can report a clean Python subtree that the
                # standard language parser rejects, even in a clean root.
                if language == "python":
                    import ast
                    import warnings

                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", SyntaxWarning)
                            parsed = ast.parse(data[node.start_byte:node.end_byte].decode("utf-8"))
                        definition = parsed.body[0] if len(parsed.body) == 1 else None
                        expected_name = data[name.start_byte:name.end_byte].decode("utf-8")
                        if (not isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                                or definition.name != expected_name):
                            has_error = True
                            stack.extend((child, parent_index) for child in reversed(node.named_children))
                            continue
                    except (SyntaxError, ValueError, RecursionError, UnicodeError):
                        has_error = True
                        stack.extend((child, parent_index) for child in reversed(node.named_children))
                        continue
                if name.end_byte - name.start_byte > 512 or len(symbols) >= 100_000:
                    raise ValueError("symbol inventory exceeds parser limits")
                next_parent = len(symbols)
                symbols.append({"parent_index": parent_index, "node_type": node.type,
                                "start_byte": node.start_byte, "end_byte": node.end_byte,
                                "name_start": name.start_byte, "name_end": name.end_byte})
        stack.extend((child, next_parent) for child in reversed(node.named_children))
    encoded = json.dumps({"status": "syntax_error" if has_error else "parsed", "symbols": symbols},
                         separators=(",", ":"))
    if len(encoded) > 16 * 1024 * 1024:
        raise ValueError("parser output exceeds limit")
    print(encoded)


def _parse_isolated(data: bytes, language: str, *, timeout: float = 15) -> tuple[str, list[dict[str, Any]]]:
    try:
        worker = subprocess.run(
            [sys.executable, "-m", __name__, "--parser-worker", language], input=data,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout, check=False,
        )
    except subprocess.TimeoutExpired:
        return "parser-timeout", []
    if worker.returncode != 0:
        return "parser-failed", []
    try:
        payload = json.loads(worker.stdout)
        if (not isinstance(payload, dict) or payload.get("status") not in {"parsed", "syntax_error"}
                or not isinstance(payload.get("symbols"), list) or len(payload["symbols"]) > 100_000):
            raise ValueError("invalid parser response")
        return payload["status"], payload["symbols"]
    except (ValueError, TypeError, UnicodeError):
        return "parser-failed", []


def chunk_symbols(
    record: dict[str, Any], *, language: str, count_tokens: Callable[[str], int],
    tokenizer_fingerprint: str, max_tokens: int = 512, overlap_chars: int = 120,
) -> dict[str, Any]:
    """Build a preview with full coverage and per-piece token budget validation.

    ``count_tokens`` must count exactly what the target encoder receives, including
    its prefix and special tokens. Its immutable fingerprint is part of the IDs.
    A partially parsed record retains only error-free symbol subtrees and marks
    the whole result partial; absent such symbols it uses line boundaries.
    Output is not a published generation and must not be mixed into an existing record.
    """
    if language not in {*_TYPES, _TEXT_LANGUAGE} or not callable(count_tokens):
        raise ValueError("a supported code or text language and token counter are required")
    if (not isinstance(tokenizer_fingerprint, str) or not tokenizer_fingerprint.strip()
            or isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1
            or isinstance(overlap_chars, bool) or not isinstance(overlap_chars, int)
            or not 0 <= overlap_chars <= 4096):
        raise ValueError("invalid tokenizer fingerprint, token budget or overlap")
    validate_record(record)
    text = record["content"]
    data = text.encode("utf-8")
    if len(data) > 8 * 1024 * 1024:
        raise ValueError("source exceeds the 8 MiB chunk construction limit")
    chunker_version, parser_fingerprint = chunker_identity(language)
    if language == _TEXT_LANGUAGE:
        parse_status, parsed_symbols = "not_applicable", []
    else:
        parse_status, parsed_symbols = _parse_isolated(data, language)
    symbols: list[dict[str, Any]] = []
    for item in parsed_symbols:
        parent_index = item.get("parent_index")
        start, end = item.get("start_byte"), item.get("end_byte")
        name_start, name_end = item.get("name_start"), item.get("name_end")
        if (item.get("node_type") not in _TYPES[language]
                or any(type(value) is not int for value in (start, end, name_start, name_end))
                or not 0 <= start <= name_start < name_end <= end <= len(data)
                or (parent_index is not None and (type(parent_index) is not int
                                                  or not 0 <= parent_index < len(symbols)))):
            raise ValueError("isolated parser returned invalid symbol offsets")
        name = data[name_start:name_end].decode("utf-8")
        parent_id = symbols[parent_index]["id"] if parent_index is not None else None
        symbol_id = stable_id("code-symbol", {
            "record": record["id"], "revision": record["upstream_revision"],
            "language": language, "type": item["node_type"], "name": name,
            "start_byte": start, "end_byte": end, "version": chunker_version,
            "source_sha256": record["content_sha256"], "parser": parser_fingerprint,
        })
        symbols.append({"id": symbol_id, "parent_symbol_id": parent_id, "name": name,
                        "node_type": item["node_type"], "start_byte": start, "end_byte": end,
                        "language": language, "source_revision": record["upstream_revision"]})

    offsets = sorted({0, len(data)} | {s[k] for s in symbols for k in ("start_byte", "end_byte")})
    byte_to_char, previous_byte, previous_char = {}, 0, 0
    for offset in offsets:
        previous_char += len(data[previous_byte:offset].decode("utf-8"))
        byte_to_char[offset] = previous_char
        previous_byte = offset
    for symbol in symbols:
        symbol["start_char"] = byte_to_char[symbol["start_byte"]]
        symbol["end_char"] = byte_to_char[symbol["end_byte"]]

    if language == _TEXT_LANGUAGE:
        points = [0, len(text)] if text else [0]
        sections = list(zip(points, points[1:]))
        method = "token-window-text-v1"
    elif parse_status != "parsed" and not (parse_status == "syntax_error" and symbols):
        fallback = chunk_record(record, kind="python" if language == "python" else "code")
        points = sorted({0} | {item["end_char"] for item in fallback})
        sections = list(zip(points, points[1:]))
        method = "line-boundary-parse-error" if parse_status == "syntax_error" else "line-boundary-" + parse_status
    else:
        points = sorted({0, len(text)} | {s[k] for s in symbols for k in ("start_char", "end_char")})
        sections = list(zip(points, points[1:]))
        method = "tree-sitter" if parse_status == "parsed" else "tree-sitter-partial"

    def tokens(value: str) -> int:
        result = count_tokens(value)
        if isinstance(result, bool) or not isinstance(result, int) or result < 0:
            raise ValueError("token counter must return a nonnegative integer")
        return result

    chunks = []
    symbol_queue = sorted(symbols, key=lambda s: (s["start_char"], -s["end_char"], s["id"]))
    active: list[tuple[int, str, dict[str, Any]]] = []
    symbol_cursor = 0
    for section_start, section_end in sections:
        while symbol_cursor < len(symbol_queue) and symbol_queue[symbol_cursor]["start_char"] <= section_start:
            symbol = symbol_queue[symbol_cursor]
            heapq.heappush(active, (symbol["end_char"] - symbol["start_char"], symbol["id"], symbol))
            symbol_cursor += 1
        while active and active[0][2]["end_char"] < section_end:
            heapq.heappop(active)
        innermost = active[0][2] if active else None
        cursor = section_start
        while cursor < section_end:
            if tokens(text[cursor:cursor + 1]) > max_tokens:
                raise ValueError("a single character exceeds the token budget")
            low, high, best = cursor + 2, section_end, cursor + 1
            while low <= high:
                mid = (low + high) // 2
                if tokens(text[cursor:mid]) <= max_tokens:
                    best, low = mid, mid + 1
                else:
                    high = mid - 1
            content = text[cursor:best]
            token_count = tokens(content)
            if token_count > max_tokens:
                raise ValueError("token counter is inconsistent")
            chunk = {key: record[key] for key in REQUIRED if key != "content"}
            chunk.update({"record_stable_id": record["id"], "content": content,
                          "content_sha256": content_hash(content), "start_char": cursor, "end_char": best,
                          "language": language,
                          "symbol_id": innermost["id"] if innermost else None,
                          "parent_symbol_id": innermost["parent_symbol_id"] if innermost else None,
                          "kind": "document" if language == _TEXT_LANGUAGE else "code",
                          "chunker_version": chunker_version, "chunk_method": method,
                          "parse_status": parse_status,
                          "parser_fingerprint": parser_fingerprint,
                          "tokenizer_fingerprint": tokenizer_fingerprint, "token_count": token_count,
                          "max_tokens": max_tokens, "embedding_eligible": bool(content.strip())})
            chunks.append(chunk)
            if len(chunks) > 100_000:
                raise ValueError("source exceeds the 100000 chunk construction limit")
            if best == section_end:
                break
            cursor = max(cursor + max(1, (best - cursor) // 2), best - overlap_chars)
    # Boundary-only whitespace is useful for exact source coverage but cannot
    # be encoded by E5. Merge it with adjacent text whenever the budget permits.
    def merge(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any] | None:
        if first["end_char"] < second["start_char"] or second["end_char"] < first["end_char"]:
            return None
        content = text[first["start_char"]:second["end_char"]]
        count = tokens(content)
        if count > max_tokens:
            return None
        same_symbol = first["symbol_id"] == second["symbol_id"]
        return {**first, "end_char": second["end_char"], "content": content,
                "content_sha256": content_hash(content), "token_count": count,
                "embedding_eligible": bool(content.strip()),
                "symbol_id": first["symbol_id"] if same_symbol else None,
                "parent_symbol_id": first["parent_symbol_id"] if same_symbol else None}

    compacted: list[dict[str, Any]] = []
    index = 0
    while index < len(chunks):
        item = chunks[index]
        if not item["embedding_eligible"]:
            combined = merge(compacted[-1], item) if compacted else None
            if combined is not None:
                compacted[-1] = combined
                index += 1
                continue
            combined = merge(item, chunks[index + 1]) if index + 1 < len(chunks) else None
            if combined is not None:
                compacted.append(combined)
                index += 2
                continue
        compacted.append(item)
        index += 1
    chunks = compacted
    for chunk in chunks:
        chunk["id"] = stable_id("chunk", {"record": record["id"], "start": chunk["start_char"],
            "end": chunk["end_char"], "sha256": chunk["content_sha256"], "chunker": chunker_version,
            "language": language, "parser": parser_fingerprint, "tokenizer": tokenizer_fingerprint,
            "max_tokens": max_tokens, "overlap_chars": overlap_chars})
    positions = sorted({chunk[key] for chunk in chunks for key in ("start_char", "end_char")})
    char_to_byte, previous_char, previous_byte = {}, 0, 0
    for position in positions:
        previous_byte += len(text[previous_char:position].encode("utf-8"))
        char_to_byte[position] = previous_byte
        previous_char = position
    for chunk in chunks:
        chunk["start_byte"] = char_to_byte[chunk["start_char"]]
        chunk["end_byte"] = char_to_byte[chunk["end_char"]]
    return {"chunker_version": chunker_version, "language": language, "method": method, "parse_status": parse_status,
            "parser_fingerprint": parser_fingerprint, "tokenizer_fingerprint": tokenizer_fingerprint,
            "source_revision": record["upstream_revision"], "source_sha256": record["content_sha256"],
            "symbols": symbols, "chunks": chunks}


def preview_authorized_record(
    store: GovernanceStore, *, record_id: str, dataset_id: str, decisions: list[AccessDecision],
    language: str, count_tokens: Callable[[str], int], tokenizer_fingerprint: str,
    max_tokens: int = 512, overlap_chars: int = 120,
) -> dict[str, Any]:
    """Rechunk one currently authorized train record in memory; never publish it.

    The caller exclusively owns the store connection throughout this operation
    and must revalidate before any later publication or external disclosure.
    """
    if not all(isinstance(value, str) and value for value in (record_id, dataset_id)):
        raise ValueError("record and dataset identifiers are required")
    purpose = Purpose.AUDIT_CONTENT_REVIEW.value
    generation = store.generation()
    data_version = int(store.connection.execute("PRAGMA data_version").fetchone()[0])
    allowed = store._authorized_record_ids(decisions, purpose)
    if allowed.get(record_id) != (dataset_id, "train"):
        raise PermissionError("rechunking requires an authorized audit/train record")
    evidence = verify_record_digests(store, [{"record_stable_id": record_id, "dataset_id": dataset_id,
                                               "split": "train"}], decisions=decisions,
                                     purpose=purpose, generation=generation)[0]
    row = store.connection.execute(
        "SELECT r.metadata_json FROM records r JOIN governance_authorized_scope s "
        "ON s.record_id=r.id AND s.dataset_id=r.dataset_id AND s.split=r.split "
        "WHERE r.id=? AND r.dataset_id=? AND r.split='train' AND r.revoked=0", (record_id, dataset_id),
    ).fetchone()
    if row is None:
        raise PermissionError("authorized record disappeared during rechunking")
    metadata = json.loads(row["metadata_json"])
    declared_language = metadata.get("language")
    if isinstance(declared_language, str):
        normalized = {"c++": "cpp", "cxx": "cpp", "py": "python", "rs": "rust"}.get(
            declared_language.casefold(), declared_language.casefold())
        if normalized != language:
            raise ValueError("requested language does not match record metadata")
    parts = store.connection.execute(
        "SELECT c.start_char,c.end_char,c.content FROM chunks c "
        "JOIN governance_authorized_scope s ON s.record_id=c.record_stable_id "
        "AND s.dataset_id=c.dataset_id AND s.split=c.split "
        "WHERE c.record_stable_id=? AND c.revoked=0 ORDER BY c.start_char,c.id", (record_id,),
    ).fetchall()
    fragments = []
    covered = 0
    for part in parts:
        if part["end_char"] > covered:
            fragments.append(part["content"][max(0, covered - part["start_char"]):])
            covered = part["end_char"]
    text = "".join(fragments)
    if len(text) != evidence["character_count"] or content_hash(text) != evidence["record_sha256"]:
        raise PermissionError("record changed between integrity verification and rechunking")
    record = {**metadata, "content": text, "content_sha256": evidence["record_sha256"]}
    result = chunk_symbols(record, language=language, count_tokens=count_tokens,
                           tokenizer_fingerprint=tokenizer_fingerprint,
                           max_tokens=max_tokens, overlap_chars=overlap_chars)
    latest = store._authorized_record_ids(decisions, purpose)
    if (record["id"] != record_id or latest.get(record_id) != (dataset_id, "train")
            or store.generation() != generation
            or int(store.connection.execute("PRAGMA data_version").fetchone()[0]) != data_version):
        raise PermissionError("record authorization or source changed while rechunking")
    return {**result, "record_stable_id": record_id, "dataset_id": dataset_id, "split": "train",
            "purpose": purpose, "store_generation": generation, "published": False}


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--parser-worker":
        raise SystemExit("this module only supports internal parser workers")
    _parse_worker(sys.argv[2])
