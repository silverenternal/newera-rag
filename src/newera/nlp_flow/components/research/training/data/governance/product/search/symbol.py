"""Authorization-scoped exact code-symbol retrieval over the existing FTS index."""

from __future__ import annotations

import hashlib
import re
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path
from typing import Any

from ...policy.contract import AccessDecision, Purpose
from ...runtime.store import GovernanceStore
from ..index.code_chunker import _parse_isolated

_SYMBOL = re.compile(r"(?<![\w])(?:[A-Za-z][\w]*\+\+|[A-Za-z_]\w*(?:(?:::|[./])[A-Za-z_]\w*)+|[A-Za-z]\w*_\w+)(?![\w])")
_PASCAL_SYMBOL = re.compile(r"(?=[A-Za-z0-9]*[a-z])(?=[A-Za-z0-9]*[A-Z][A-Za-z0-9]*[A-Z])[A-Z][A-Za-z0-9]{1,127}", re.ASCII)
_PASCAL_AT = re.compile(_PASCAL_SYMBOL.pattern + r"(?![\w./:+-])", re.ASCII)
_TARGET_INTENT = re.compile(r"\b(?:definition|implementation)\s+of\s+(?:the\s+)?(?:class\s+|struct\s+|trait\s+|enum\s+)?[`'\"]?", re.IGNORECASE)
_EXPLICIT_BARE_TARGET = re.compile(
    r"\b(?:definition|implementation)\s+of\s+(?:the\s+)?"
    r"(?:(?:function|method|class|struct|trait|enum)\s+(?P<typed>[A-Za-z_][A-Za-z0-9_]{0,127})(?![\w./:+-])"
    r"|(?P<quote>[`'\"])(?P<quoted>[A-Za-z_][A-Za-z0-9_]{0,127})(?P=quote))",
    re.IGNORECASE,
)
_QUOTED_CHINESE_TARGET = re.compile(
    r"(?:查找|定位|寻找|查看)\s*(?P<quote>[`'\"])(?P<target>[A-Za-z_][A-Za-z0-9_]{0,127})"
    r"(?P=quote)\s*的\s*(?:定义|实现)"
)
_BARE_SYMBOL = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}", re.ASCII)
_SOURCE_FAMILY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,127}", re.ASCII)
_DECLARATION = re.compile(r"\b(?:class|struct|trait|enum)\s+[`'\"]?(?P<target>[A-Za-z_][A-Za-z0-9_]{0,127})(?![\w./:+-])", re.IGNORECASE)
_CHINESE_TARGET = re.compile(
    r"(?:查找|定位|寻找|查看)\s*[`'\"]?(?P<target>[A-Za-z_][A-Za-z0-9_./:+-]{0,127})[`'\"]?\s*的\s*(?:定义|实现)"
)
_GENERIC_ACRONYMS = frozenset({"API", "CPU", "GPU", "HTTP", "HTTPS", "JSON", "SQL", "URL", "XML"})
_ACRONYM = re.compile(r"(?<![A-Za-z0-9_])[A-Z][A-Z0-9]{2,9}(?![A-Za-z0-9_])")
_NEGATED_ACRONYM_PREFIX = re.compile(
    r"(?:\b(?:exclude|excluding|except|without|avoid|not|no)\s+(?!(?:only|just)\b)"
    r"|(?:排除|不包括|不包含|不含|不要|避免)\s*)$", re.IGNORECASE
)
_NEGATED_ACRONYM_SUFFIX = re.compile(r"^\s+(?:is\s+)?(?:excluded|omitted)\b", re.IGNORECASE)
_NEGATED_HAN_PREFIX = re.compile(
    r"(?:\b(?:exclude|excluding|except|without|avoid|not|no)\s+(?!(?:only|just)\b)"
    r"|(?:排除|不包括|不包含|不含|不要|避免|除去)\s*)[`'\"“‘]*$", re.IGNORECASE
)
_NEGATED_HAN_SUFFIX = re.compile(r"^[`'\"”’\s]*(?:除外|不包括|排除在外)")


def unique_han_path_hint(query: str, paths: dict[str, str | None]) -> tuple[str, str, str] | None:
    """Return a uniquely corroborated (record, term, tool hash), or abstain.

    This is a spelling heuristic, not a translation or a semantic judgment.
    A hint must occur in both a filename and one of its two parent directories;
    distinct matching records make the result ambiguous. The caller must supply
    only paths within its already authorized, filtered search scope.
    """
    if not isinstance(query, str) or len(query) > 512 or not isinstance(paths, dict) or len(paths) > 512:
        raise ValueError("Han path hints require a bounded query and authorized paths")
    group_matches = list(re.finditer(r"[\u3400-\u9fff]{2,}", query))
    groups = [match.group() for match in group_matches]
    if not groups:
        return None
    if sum(map(len, groups)) > 128:
        raise ValueError("Han path hint exceeds its character budget")
    executable = shutil.which("uconv")
    if executable is None:
        raise RuntimeError("Han path hint requires the ICU uconv executable")
    binary = Path(executable).resolve(strict=True)
    if not binary.is_file() or binary.stat().st_size > 64 * 1024 * 1024:
        raise RuntimeError("invalid ICU uconv executable")
    fingerprint = hashlib.sha256(binary.read_bytes()).hexdigest()
    # Separators retain character boundaries even when ICU would join syllables.
    text = "\n".join("|".join(group) for group in groups)
    try:
        result = subprocess.run([str(binary), "-x", "Han-Latin; Latin-ASCII; Lower"],
                                input=text, text=True, capture_output=True, timeout=2, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("ICU transliteration failed") from exc
    if hashlib.sha256(binary.read_bytes()).hexdigest() != fingerprint:
        raise RuntimeError("ICU executable changed during transliteration")
    lines = result.stdout.splitlines()
    if len(lines) != len(groups) or len(result.stdout) > 8192:
        raise ValueError("unexpected ICU transliteration output")
    terms: set[str] = set()
    negated_terms: set[str] = set()
    for match, group, line in zip(group_matches, groups, lines, strict=True):
        syllables = line.split("|")
        if len(syllables) != len(group):
            raise ValueError("ICU transliteration lost character boundaries")
        for start in range(len(syllables)):
            for length in (2, 3, 4):
                if start + length <= len(syllables):
                    term = "".join(syllables[start:start + length])
                    if 5 <= len(term) <= 32 and re.fullmatch(r"[a-z]+", term):
                        terms.add(term)
                        begin, end = match.start() + start, match.start() + start + length
                        if (_NEGATED_HAN_PREFIX.search(query[max(0, begin - 64):begin])
                                or _NEGATED_HAN_SUFFIX.match(query[end:end + 64])):
                            negated_terms.add(term)
    terms.difference_update(negated_terms)
    owners: dict[str, set[str]] = {}
    for record, path in paths.items():
        if not isinstance(record, str) or not isinstance(path, str) or len(path) > 4096:
            continue
        parts = path.split("#", 1)[0].split("/")
        filename = set(re.findall(r"[a-z]+", parts[-1].lower()))
        parents = set(re.findall(r"[a-z]+", "/".join(parts[-3:-1]).lower()))
        for term in terms & filename & parents:
            owners.setdefault(term, set()).add(record)
    all_owners = set().union(*owners.values()) if owners else set()
    if len(all_owners) != 1:
        return None
    unique = [(term, next(iter(records))) for term, records in owners.items()]
    term, record = sorted(unique, key=lambda item: (-len(item[0]), item[0]))[0]
    return record, term, fingerprint


def validate_excluded_record_ids(value: object) -> list[str]:
    """Validate explicit record exclusions without looking up or granting access to records."""
    if (not isinstance(value, list) or len(value) > 100
            or any(not isinstance(item, str) or not item or len(item) > 512 for item in value)
            or len(set(value)) != len(value)):
        raise ValueError("exclude_record_ids must contain at most 100 unique bounded record IDs")
    return value


def validate_included_record_ids(value: object) -> list[str]:
    """Validate an explicit nonempty narrowing of a snapshot's record IDs."""
    if (not isinstance(value, list) or not 1 <= len(value) <= 100
            or any(not isinstance(item, str) or not item or len(item) > 512 for item in value)
            or len(set(value)) != len(value)):
        raise ValueError("include_record_ids must contain 1-100 unique bounded record IDs")
    return value


def validate_excluded_source_ids(value: object) -> list[str]:
    """Validate exact source IDs; resolution happens only inside the authorized snapshot."""
    if (not isinstance(value, list) or len(value) > 100
            or any(not isinstance(item, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", item) for item in value)
            or len(set(value)) != len(value)):
        raise ValueError("exclude_source_ids must contain at most 100 unique source IDs")
    return value


def source_exclusion_applies(metadata: dict[str, Any], source_ids: set[str]) -> bool:
    if not source_ids:
        return False
    source_id = metadata.get("source_id")
    if not isinstance(source_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", source_id):
        raise PermissionError("source exclusion requires valid source_id for every scoped record")
    return source_id in source_ids


def unique_acronym_path_records(query: str, record_paths: dict[str, str]) -> set[str]:
    """Match unique authorized paths; recognize only immediately local negation, not full exclusion."""
    mentions = list(_ACRONYM.finditer(query))
    negated = {match.group().lower() for match in mentions
               if _NEGATED_ACRONYM_PREFIX.search(query[max(0, match.start() - 64):match.start()])
               or _NEGATED_ACRONYM_SUFFIX.match(query[match.end():match.end() + 64])}
    acronyms = {match.group().lower() for match in mentions
                if match.group() not in _GENERIC_ACRONYMS and match.group().lower() not in negated}
    matches: dict[str, set[str]] = {word: set() for word in acronyms}
    for record_id, path in record_paths.items():
        if not isinstance(path, str):
            continue
        segments = set(re.split(r"[^a-z0-9]+", path.split(":", 1)[-1].casefold()))
        for word in acronyms.intersection(segments):
            matches[word].add(record_id)
    return {next(iter(records)) for records in matches.values() if len(records) == 1}


def extract_symbol(query: str) -> str | None:
    """Prefer an explicit definition target; otherwise use the first code-like literal."""
    intent = _TARGET_INTENT.search(query)
    chinese = _CHINESE_TARGET.search(query)
    declaration = next((m for m in _DECLARATION.finditer(query) if _PASCAL_SYMBOL.fullmatch(m.group("target"))), None)
    bare_english = _EXPLICIT_BARE_TARGET.search(query)
    bare_chinese = _QUOTED_CHINESE_TARGET.search(query)
    first_bare = min((item for item in (bare_english, bare_chinese) if item),
                     key=lambda item: item.start(), default=None)
    if first_bare and (not intent or first_bare.start() <= intent.start()) and (
            not chinese or first_bare.start() <= chinese.start()) and (
            not declaration or first_bare.start() <= declaration.start()):
        return (first_bare.group('typed') or first_bare.group('quoted')
                if first_bare.re is _EXPLICIT_BARE_TARGET else first_bare.group('target'))
    if declaration and (not intent or declaration.start() < intent.start()) and (not chinese or declaration.start() < chinese.start()):
        return declaration.group("target")
    if chinese and (not intent or chinese.start() < intent.start()):
        value = chinese.group("target")
        return value if _SYMBOL.fullmatch(value) or _PASCAL_SYMBOL.fullmatch(value) else None
    match = (_SYMBOL.match(query, intent.end()) or _PASCAL_AT.match(query, intent.end())) if intent else _SYMBOL.search(query)
    value = match.group(0) if match else None
    return value if value is not None and len(value) <= 128 else None


def is_symbol_literal(value: object) -> bool:
    """Validate a standalone code literal without interpreting it as a user query."""
    return (isinstance(value, str) and len(value) <= 128
            and bool(_SYMBOL.fullmatch(value) or _PASCAL_SYMBOL.fullmatch(value) or _BARE_SYMBOL.fullmatch(value)))


def inspect_definition_excerpt(literal: str, hit: dict[str, Any], *, deadline: float, max_bytes: int = 65536,
                               anchor_range: tuple[int, int] | None = None) -> str:
    """Probe one authorized excerpt, separating parser limitations from a negative match."""
    if type(max_bytes) is not int or max_bytes not in {65536, 131072}:
        raise ValueError("unsupported definition parser byte budget")
    if not re.fullmatch(r"[A-Za-z_]\w*(?:(?:\.|::)[A-Za-z_]\w*)*", literal, flags=re.ASCII):
        return "unsupported_symbol_syntax"
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return "parser_budget_exhausted"
    citation = hit.get("citation", {})
    source = str(citation.get("record_id") or "").lower().split("#", 1)[0].split("?", 1)[0]
    url = str(citation.get("source_url") or "").lower().split("#", 1)[0].split("?", 1)[0]
    declared = str(citation.get("language") or "").casefold()
    language = {"py": "python", "c++": "cpp", "cxx": "cpp", "rs": "rust"}.get(declared, declared)
    if not language:
        language = next((kind for kind, suffixes in (("python", (".py",)), ("rust", (".rs",)),
                                                      ("cpp", (".cpp", ".cc", ".cxx", ".h", ".hpp")))
                         if source.endswith(suffixes) or url.endswith(suffixes)), "")
    target = literal.rsplit(".", 1)[-1].rsplit("::", 1)[-1]
    patterns = {
        "python": re.compile(r"(?m)^[ \t\f]*(?:(?:async[ \t]+)?def|class)[ \t]+" + re.escape(target) + r"\b"),
        "rust": re.compile(r"\b(?:fn|struct|enum|trait)\s+" + re.escape(target) + r"\b"),
        "cpp": re.compile(r"\b" + re.escape(target) + r"\s*(?:\(|:|\{)"),
    }
    if language not in patterns:
        return "unsupported_language"
    content = hit["content"]
    if anchor_range is not None and (not isinstance(anchor_range, tuple) or len(anchor_range) != 2
            or any(type(offset) is not int for offset in anchor_range)
            or not 0 <= anchor_range[0] < anchor_range[1] <= len(content)):
        raise ValueError("invalid definition anchor range")
    if len(content) > max_bytes or len(content.encode("utf-8")) > max_bytes:
        return "excerpt_exceeds_parser_budget"
    if not patterns[language].search(content):
        return "declaration_pattern_absent"
    data = content.encode("utf-8")
    anchor_bytes = (len(content[:anchor_range[0]].encode("utf-8")), len(content[:anchor_range[1]].encode("utf-8"))) if anchor_range else None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return "parser_budget_exhausted"
    status, symbols = _parse_isolated(data, language, timeout=min(remaining, 1.0))
    if time.monotonic() >= deadline:
        return "parser_budget_exhausted"
    if status == "parser-timeout":
        return "parser_timeout"
    if status not in {"parsed", "syntax_error"}:
        return "parser_failed"
    if status == "syntax_error" and language != "python":
        return "incomplete_or_invalid_excerpt"
    paths: list[tuple[str, ...]] = []
    outside_anchor = False
    for symbol in symbols:
        if not isinstance(symbol, dict):
            return "parser_failed"
        start, end, parent = symbol.get("name_start"), symbol.get("name_end"), symbol.get("parent_index")
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(data)
                or (parent is not None and (type(parent) is not int or not 0 <= parent < len(paths)))):
            return "parser_failed"
        try:
            name = data[start:end].decode("utf-8")
        except UnicodeError:
            return "parser_failed"
        path = (*(paths[parent] if parent is not None else ()), name)
        paths.append(path)
        qualified = ".".join(path) if language == "python" else "::".join(path)
        plain = name.rsplit("::", 1)[-1] if "::" not in literal and "." not in literal else name
        if literal == plain or literal == qualified:
            if anchor_bytes is None or (start < anchor_bytes[1] and end > anchor_bytes[0]):
                return "parser_confirmed_in_excerpt"
            outside_anchor = True
    if outside_anchor:
        return "definition_outside_anchor"
    return "incomplete_or_invalid_excerpt" if status == "syntax_error" else "not_confirmed_in_excerpt"


def _has_definition_intent(query: str, literal: str) -> bool:
    declaration = _DECLARATION.search(query)
    return bool(_TARGET_INTENT.search(query) or _CHINESE_TARGET.search(query)
                or (declaration and declaration.group("target") == literal and _PASCAL_SYMBOL.fullmatch(literal)))


def definition_candidates(query: str, literal: str, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Identify parseable Python, Rust and C++ definition subtrees in authorized chunks.

    This bounded reranker does not resolve imports or prove that all definitions
    were retrieved. In incomplete files, only symbols independently accepted
    by the Python parser contribute definition evidence; partial Rust/C++ trees
    are not used as definition evidence. A parseable subtree does not establish
    that the original definition is complete in the excerpt.
    """
    if not _has_definition_intent(query, literal):
        return []
    if not re.fullmatch(r"[A-Za-z_]\w*(?:(?:\.|::)[A-Za-z_]\w*)*", literal, flags=re.ASCII):
        return []
    selected = []
    deadline = time.monotonic() + 2.0
    for hit in hits:
        if time.monotonic() >= deadline:
            break
        if inspect_definition_excerpt(literal, hit, deadline=deadline) == "parser_confirmed_in_excerpt":
            selected.append(hit)
    return selected


def search_symbol(
    store: GovernanceStore, literal: str, *, decisions: list[AccessDecision], purpose: Purpose | str,
    limit: int = 50, budget_seconds: float = 2,
) -> list[dict[str, Any]]:
    """Find exact literal matches only after materializing authorized chunk IDs.

    The store connection must be exclusively owned for the request. A deadline
    aborts the branch rather than silently returning an incomplete ranking.
    This is a case-sensitive exact substring, not a parser or symbol resolver.
    """
    if not is_symbol_literal(literal):
        raise ValueError("literal must be one bounded code symbol")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError("symbol limit must be in [1,100]")
    if isinstance(budget_seconds, bool) or not isinstance(budget_seconds, (int, float)) or not 0 < budget_seconds <= 10:
        raise ValueError("symbol budget must be in (0,10]")
    purpose_value = purpose.value if isinstance(purpose, Purpose) else str(purpose)
    if purpose_value == Purpose.METADATA_DISCOVERY.value:
        raise PermissionError("metadata discovery cannot return corpus text")
    generation = store.generation()
    allowed = store._authorized_record_ids(decisions, purpose_value)
    if not allowed:
        return []
    store._set_authorized_scope(allowed)
    # The alphanumeric seed is a prefilter; instr supplies exact punctuation/case matching.
    seed = max(re.findall(r"[A-Za-z0-9]+", literal), key=len)
    deadline = time.monotonic() + budget_seconds
    sql = """WITH scoped AS MATERIALIZED (
        SELECT c.rowid AS chunk_rowid, bm25(chunk_fts) AS score
        FROM chunk_fts JOIN chunks c ON c.rowid=chunk_fts.rowid
        JOIN records r ON r.id=c.record_stable_id
        JOIN governance_authorized_scope s ON s.record_id=c.record_stable_id
          AND s.dataset_id=c.dataset_id AND s.split=c.split
        WHERE chunk_fts MATCH ? AND c.revoked=0 AND r.revoked=0
    )
    SELECT c.id,c.record_stable_id,c.dataset_id,c.split,c.start_char,c.end_char,
           c.content_sha256,c.chunker_version,c.content,r.metadata_json,scoped.score
    FROM scoped JOIN chunks c ON c.rowid=scoped.chunk_rowid
    JOIN records r ON r.id=c.record_stable_id
    WHERE instr(c.content, ?) > 0 ORDER BY scoped.score,c.id LIMIT ?"""
    connection = store.connection
    connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
    try:
        rows = connection.execute(sql, (f'"{seed}"', literal, limit)).fetchall()
        if time.monotonic() >= deadline:
            raise TimeoutError("exact symbol retrieval exceeded its budget")
    except sqlite3.OperationalError as exc:
        if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
            raise TimeoutError("exact symbol retrieval exceeded its budget") from exc
        raise
    finally:
        connection.set_progress_handler(None, 0)
    hits = [store._search_hit(row) for row in rows]
    if (store.generation() != generation or store._authorized_record_ids(decisions, purpose_value) != allowed
            or store.generation() != generation):
        raise PermissionError("governance access changed during exact symbol retrieval")
    return hits


def validate_source_path(value: str) -> str:
    """Accept a bounded relative repository path, never a filesystem path to open."""
    if (not isinstance(value, str) or not value or len(value) > 512 or value.startswith("/")
            or "\\" in value or "?" in value or "#" in value or ":" in value
            or any(part in {"", ".", ".."} for part in value.split("/"))
            or any(ord(char) < 32 for char in value)):
        raise ValueError("source_path must be a bounded relative repository path")
    return value


def source_path_matches(value: str, record_id: object, source_url: object) -> bool:
    """Match whole path components in authorized metadata, preserving case."""
    from urllib.parse import unquote, urlsplit

    value = validate_source_path(value)
    paths = []
    if isinstance(record_id, str):
        paths.append(record_id.split("#", 1)[0])
    if isinstance(source_url, str):
        paths.append(unquote(urlsplit(source_url).path))
    return any(path == value or path.endswith("/" + value) for path in paths)


def validate_source_family(value: str) -> str:
    """Validate an exact source-family selector used only to narrow authorized scope."""
    if (not isinstance(value, str) or not value or len(value) > 128 or value != value.strip()
            or not _SOURCE_FAMILY.fullmatch(value) or ".." in value.split("/")):
        raise ValueError("source_family must be a bounded repository-family identifier")
    return value
