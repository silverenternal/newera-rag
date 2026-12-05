"""Recover exact source witnesses beneath supported Rust dialect extensions."""
from __future__ import annotations

import re

from .rust_roles import RustRoleSpan, find_rust_error_roles


_CONST_IMPL = re.compile(rb"(?m)^[ \t]*(?P<const>const)[ \t]+impl\b(?P<header>[^{}\r\n]{0,512})\{")
_CONST_BOUND = re.compile(rb"\[const\]")
_OPAQUE = {
    "line_comment", "block_comment", "string_literal", "raw_string_literal",
    "char_literal", "byte_literal", "token_tree", "token_tree_pattern",
}


def find_rust_training_witnesses(source: str) -> tuple[RustRoleSpan, ...]:
    """Find exact operation spans when const-impl syntax exceeds the pinned grammar."""
    original = find_rust_error_roles(source)
    data = source.encode("utf-8")
    headers = list(_CONST_IMPL.finditer(data))
    if not headers:
        return original

    from tree_sitter import Language, Parser
    import tree_sitter_rust

    parser = Parser(Language(tree_sitter_rust.language()))
    root = parser.parse(data).root_node
    if not root.has_error:
        return original
    opaque = []
    nodes = [root]
    while nodes:
        node = nodes.pop()
        if node.type in _OPAQUE:
            opaque.append((node.start_byte, node.end_byte))
        else:
            nodes.extend(node.named_children)

    changed = bytearray(data)
    for match in headers:
        lo, hi = match.span("const")
        if any(start < match.end() and match.start() < end for start, end in opaque):
            continue
        ancestor = root.descendant_for_byte_range(lo, hi)
        while ancestor is not None and not ancestor.is_error:
            ancestor = ancestor.parent
        if ancestor is None:
            continue
        changed[lo:hi] = b" " * (hi - lo)
        for bound in _CONST_BOUND.finditer(data, *match.span("header")):
            start, end = bound.span()
            changed[start:end] = b" " * (end - start)
    if changed == data:
        return original

    # ASCII whitespace replaces only ASCII syntax markers. Source character
    # offsets remain identical, and the reported span must be untouched.
    adapted = changed.decode("utf-8")
    exact = (span for span in find_rust_error_roles(adapted)
             if adapted[span.start:span.end] == source[span.start:span.end])
    return tuple(sorted({*original, *exact}, key=lambda span: (span.start, span.end, span.role)))
