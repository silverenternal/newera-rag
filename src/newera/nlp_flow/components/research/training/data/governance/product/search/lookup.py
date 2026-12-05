"""Resolve file and symbol hints to already authorized source excerpts."""

from __future__ import annotations

import re
from time import monotonic
import unicodedata

from .symbol import inspect_definition_excerpt, is_symbol_literal

_SYMBOLS = re.compile(r"[A-Za-z_]\w*(?:(?:\.|::)[A-Za-z_]\w*)*", flags=re.ASCII)
_TOKEN_LIMIT = 65536


def _path(value: str) -> str:
    return unicodedata.normalize("NFKC", value.replace("\\", "/")).strip().strip("/")


def _fuzzy(query: str, choices: list[str], limit: int) -> dict[str, float]:
    try:
        from rapidfuzz import fuzz, process
    except ImportError as error:
        raise RuntimeError("approximate name lookup requires newera-rag[fuzzy]") from error
    return {name: round(score, 2) for name, score, _ in process.extract(
        query, sorted(set(choices)), scorer=fuzz.ratio, score_cutoff=75, limit=limit,
    )}


def files(query: str, chunks: list[dict], *, fuzzy: bool, limit: int) -> list[dict]:
    query = _path(query).casefold()
    if not query:
        raise ValueError("enter a file name or path")
    entries: dict[str, tuple[str, dict]] = {}
    for chunk in chunks:
        source = chunk["citation"].get("record_id")
        if not isinstance(source, str) or not source:
            continue
        key = chunk["record_stable_id"]
        current = entries.get(key)
        if current is None or (chunk["start_char"], chunk["id"]) < (current[1]["start_char"], current[1]["id"]):
            entries[key] = (_path(source), chunk)
    choices = [path.casefold() if "/" in query else path.rsplit("/", 1)[-1].casefold()
               for path, _ in entries.values()]
    approximate = _fuzzy(query, choices, limit) if fuzzy else {}
    ranked = []
    for (path, chunk), choice in zip(entries.values(), choices, strict=True):
        basename = choice.rsplit("/", 1)[-1]
        exact = (choice == query or choice.endswith("/" + query)
                 or ("/" not in query and basename.rpartition(".")[0] == query))
        score = 100 if exact else approximate.get(choice)
        if score is not None:
            ranked.append((not exact, -score, path, chunk["id"],
                           {"chunk_id": chunk["id"], "name": path, "kind": "path_exact" if exact else "path_similar",
                            "similarity": score}))
    return [item[-1] for item in sorted(ranked)[:limit]]


def symbols(query: str, chunks: list[dict], *, fuzzy: bool, limit: int) -> list[dict]:
    if not is_symbol_literal(query):
        raise ValueError("enter a symbol such as normalize_batch, Layer.forward or module::function")
    qualified = "." in query or "::" in query
    leaf = re.split(r"\.|::", query)[-1]
    qualified_token = re.compile(r"(?<![\w.:])" + re.escape(query) + r"(?![\w.:])")
    occurrences: dict[str, dict[str, dict]] = {}
    for chunk in chunks:
        # Only symbols anchored in the authorized text can become candidates.
        for match in _SYMBOLS.finditer(chunk["content"]):
            parts = re.split(r"\.|::", match.group())
            literal = match.group()
            name = query if qualified and literal == leaf else literal if qualified else parts[-1]
            if len(name) > 128 or (not fuzzy and name != query):
                continue
            if name not in occurrences and len(occurrences) >= _TOKEN_LIMIT and name != query:
                continue
            occurrences.setdefault(name, {})[chunk["id"]] = chunk

    candidates = _fuzzy(query, list(occurrences), limit) if fuzzy else {}
    if query in occurrences:
        candidates[query] = 100
    ordered = sorted(candidates.items(), key=lambda item: (item[0] != query, -item[1], item[0]))
    matches = []
    deadline = monotonic() + 2.0
    for name, score in ordered:
        # Cap parser work separately from the requested result count.
        for chunk in list(occurrences[name].values())[:max(limit, 16)]:
            status = inspect_definition_excerpt(name, chunk, deadline=deadline)
            if (qualified and name == query and status != "parser_confirmed_in_excerpt"
                    and not qualified_token.search(chunk["content"])):
                continue
            matches.append({"chunk_id": chunk["id"], "name": name, "similarity": score,
                            "kind": "definition" if status == "parser_confirmed_in_excerpt" else "mention"})
    matches.sort(key=lambda item: (item["kind"] != "definition", item["name"] != query,
                                   -item["similarity"], item["chunk_id"]))
    distinct = {}
    for item in matches:
        distinct.setdefault(item["chunk_id"], item)
    return list(distinct.values())[:limit]
