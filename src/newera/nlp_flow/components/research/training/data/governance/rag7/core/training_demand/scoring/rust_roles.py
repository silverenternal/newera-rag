"""Locate Rust error-handling operations in exact supervised token windows."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from itertools import accumulate
from typing import Any

from .....runtime.training_windows.compiler import TrainingWindow, _normalize_source, _tokenize_with_offsets


RUST_ERROR_ROLES = frozenset({
    "question_mark_propagation", "typed_from_implementation", "error_branch_value",
    "map_err_conversion", "explicit_from_conversion",
})


@dataclass(frozen=True)
class RustRoleSpan:
    """A syntactic teaching role with absolute character offsets in the supplied source."""

    role: str
    start: int
    end: int
    text_sha256: str


@dataclass(frozen=True)
class RustWindowEvidence:
    """Source-parse evidence for a single native target interval."""

    roles: tuple[RustRoleSpan, ...]
    syntax_error_free: bool
    role_target_counts: tuple[tuple[str, int], ...] = ()


def _is_from_trait(node: Any) -> bool:
    if node is None:
        return False
    if node.type == "generic_type":
        node = node.child_by_field_name("type")
    return node is not None and node.text in {b"From", b"core::convert::From", b"std::convert::From"}


def _syntax_role(node: Any) -> str | None:
    if node.type == "try_expression":
        return "question_mark_propagation"
    if node.type == "impl_item" and _is_from_trait(node.child_by_field_name("trait")):
        return "typed_from_implementation"
    if node.type != "call_expression":
        return None
    function = node.child_by_field_name("function")
    if function is None:
        return None
    if function.text in {b"Err", b"Result::Err", b"core::result::Result::Err", b"std::result::Result::Err"}:
        return "error_branch_value"
    if function.type == "field_expression":
        field = function.child_by_field_name("field")
        if field is not None and field.text == b"map_err":
            return "map_err_conversion"
    if function.type == "scoped_identifier":
        name = function.child_by_field_name("name")
        owner = function.child_by_field_name("path")
        if name is not None and name.text == b"from" and owner is not None:
            if owner.type == "bracketed_type" and len(owner.named_children) == 1:
                qualified = owner.named_children[0]
                owner = qualified.child_by_field_name("alias") if qualified.type == "qualified_type" else None
            if _is_from_trait(owner):
                return "explicit_from_conversion"
    return None


def _inspect_rust_syntax(source: str) -> tuple[tuple[RustRoleSpan, ...], list[tuple[int, int]]]:
    from tree_sitter import Language, Parser
    import tree_sitter_rust

    body = source.encode("utf-8")
    if len(body) > 256 * 1024:
        raise ValueError("Rust teaching-role inspection is limited to 256 KiB per record")
    if not body:
        return (), []
    parser = Parser(Language(tree_sitter_rust.language()))
    byte_boundaries = (0, *accumulate(len(char.encode("utf-8")) for char in source))
    pending = [parser.parse(body).root_node]
    result = []
    errors = []
    while pending:
        node = pending.pop()
        role = _syntax_role(node)
        if node.is_error or node.is_missing:
            errors.append((bisect_left(byte_boundaries, node.start_byte),
                           bisect_left(byte_boundaries, node.end_byte)))
        if role is not None and not node.has_error:
            start = bisect_left(byte_boundaries, node.start_byte)
            end = bisect_left(byte_boundaries, node.end_byte)
            result.append(RustRoleSpan(role, start, end, sha256(body[node.start_byte:node.end_byte]).hexdigest()))
        # Unnamed missing tokens, such as a semicolon, are syntax evidence.
        pending.extend(reversed(node.children))
    return tuple(result), errors


def find_rust_error_roles(source: str) -> tuple[RustRoleSpan, ...]:
    """Identify full AST nodes, excluding comments, strings, and malformed operations."""
    return _inspect_rust_syntax(source)[0]


def inspect_supervised_rust_windows(
    source: str, windows: Sequence[TrainingWindow], *, tokenizer: Any,
) -> dict[str, RustWindowEvidence]:
    """Check complete roles and syntax errors against exact supervised token offsets.

    Returned character offsets address the normalized source. Confirmation
    requires every token touching the complete AST node to be supervised.
    Syntax quality is measured within the original parse so cutting a valid
    statement at a window boundary does not fabricate a syntax failure.
    """
    if not windows:
        return {}
    first = windows[0]
    identity = (first.record_id, first.revision, first.tokenizer_sha256, first.normalization)
    source_hash = sha256(source.encode("utf-8")).hexdigest()
    if any(row.content_sha256 != source_hash
           or (row.record_id, row.revision, row.tokenizer_sha256, row.normalization) != identity for row in windows):
        raise PermissionError("Rust role verification requires windows for the same bound source and tokenizer")
    if len({row.window_id for row in windows}) != len(windows):
        raise ValueError("Rust role verification requires unique window identities")
    normalized = _normalize_source(source, first.normalization)
    role_spans, syntax_errors = _inspect_rust_syntax(normalized)
    ids, offsets = _tokenize_with_offsets(tokenizer, normalized)
    sorted_offsets = sorted((start, end, index) for index, (start, end) in enumerate(offsets) if start < end)
    starts = [start for start, _, _ in sorted_offsets]
    maximum_ends = list(accumulate((end for _, end, _ in sorted_offsets), max))
    targets_by_role = []
    for span in role_spans:
        lo = bisect_right(maximum_ends, span.start)
        hi = bisect_left(starts, span.end)
        indices = [index for _, end, index in sorted_offsets[lo:hi] if end > span.start]
        if indices:
            targets_by_role.append((span, min(indices), max(indices) + 1, indices))

    result = {}
    for window in windows:
        start, target, end = window.context_token_start, window.target_token_start, window.token_end
        if not 0 <= start <= target < end <= len(ids):
            raise ValueError("Rust role window token offsets are invalid")
        if window.token_start != target or window.target_count != end - target:
            raise ValueError("Rust role window does not bind its complete supervised interval")
        prefix = ()
        bos_id = getattr(tokenizer, "bos_token_id", None)
        if start == target == 0 and window.context_length == 1 and bos_id is not None:
            prefix = (int(bos_id),)
        if (window.context_length != len(prefix) + target - start
                or window.input_ids != prefix + tuple(ids[start:end])
                or window.target_mask != (False,) * window.context_length + (True,) * window.target_count):
            raise PermissionError("Rust role window differs from the native input IDs or target mask")
        target_offsets = [(lo, hi) for lo, hi in offsets[target:end] if lo < hi]
        if not target_offsets:
            raise ValueError("Rust role window has no target character offsets")
        char_start = min(lo for lo, _ in target_offsets)
        char_end = max(hi for _, hi in target_offsets)
        overlaps_error = any(lo < char_end and (char_start < hi or lo == hi == char_start)
                             for lo, hi in syntax_errors)
        complete_roles = []
        role_tokens: dict[str, set[int]] = {}
        for span, lo, hi, indices in targets_by_role:
            if target <= lo < hi <= end:
                complete_roles.append(span)
                role_tokens.setdefault(span.role, set()).update(indices)
        result[window.window_id] = RustWindowEvidence(
            roles=tuple(complete_roles), syntax_error_free=not overlaps_error,
            role_target_counts=tuple(sorted((role, len(tokens)) for role, tokens in role_tokens.items())),
        )
    return result


def verify_supervised_rust_roles(
    source: str, windows: Sequence[TrainingWindow], *, tokenizer: Any,
) -> dict[str, tuple[RustRoleSpan, ...]]:
    """Return the complete supervised role nodes of each window."""
    return {window_id: evidence.roles for window_id, evidence in
            inspect_supervised_rust_windows(source, windows, tokenizer=tokenizer).items()}
