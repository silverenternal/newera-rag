"""Independent, non-executing task-support checks for a small Python API family."""
from __future__ import annotations

import ast
import hashlib
import json
import re
from typing import Any


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_ORACLE_ID = "newera-python-ast-contract-v1"
_FUNCTION_CONTRACTS = {
    "add": "def add(a, b):\n    return a + b\n",
    "subtract": "def subtract(a, b):\n    return a - b\n",
    "multiply": "def multiply(a, b):\n    return a * b\n",
    "maximum": "def maximum(a, b):\n    return max(a, b)\n",
    "reverse_text": "def reverse_text(text):\n    return text[::-1]\n",
}
_TEST_VECTORS: dict[str, list[dict[str, Any]]] = {
    "add": [
        {"input": [-7, 4], "expected": -3},
        {"input": [0, 0], "expected": 0},
        {"input": [19, -12], "expected": 7},
    ],
    "subtract": [
        {"input": [7, 4], "expected": 3},
        {"input": [0, 0], "expected": 0},
        {"input": [-5, 8], "expected": -13},
    ],
    "multiply": [
        {"input": [-7, 4], "expected": -28},
        {"input": [0, 9], "expected": 0},
        {"input": [-3, -5], "expected": 15},
    ],
    "maximum": [
        {"input": [-7, 4], "expected": 4},
        {"input": [0, 0], "expected": 0},
        {"input": [19, -12], "expected": 19},
    ],
    "reverse_text": [
        {"input": ["abc"], "expected": "cba"},
        {"input": [""], "expected": ""},
        {"input": ["a b"], "expected": "b a"},
    ],
}
_REFERENCE_FUNCTIONS = {
    "add": lambda a, b: a + b,
    "subtract": lambda a, b: a - b,
    "multiply": lambda a, b: a * b,
    "maximum": lambda a, b: max(a, b),
    "reverse_text": lambda text: text[::-1],
}


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _sha(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _suite_sha256() -> str:
    return hashlib.sha256(_canonical({
        "oracle_id": _ORACLE_ID,
        "contracts": _FUNCTION_CONTRACTS,
        "test_vectors": _TEST_VECTORS,
        "method": "exact_ast_expression_equivalence_without_candidate_execution",
    })).hexdigest()


def _matches_registered_contract(source: str, function_name: str) -> bool:
    try:
        module = ast.parse(source)
        expected_module = ast.parse(_FUNCTION_CONTRACTS[function_name])
    except (SyntaxError, ValueError):
        return False
    matches = [
        node for node in module.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function_name
    ]
    if len(matches) != 1 or len(module.body) != 1 or module.body[0] is not matches[0]:
        return False
    candidate = matches[0]
    expected = expected_module.body[0]
    if (not isinstance(candidate, ast.FunctionDef) or candidate.decorator_list
            or candidate.args.vararg is not None or candidate.args.kwarg is not None
            or candidate.args.kwonlyargs or candidate.args.posonlyargs
            or [arg.arg for arg in candidate.args.args] != [arg.arg for arg in expected.args.args]
            or len(candidate.body) != 1 or not isinstance(candidate.body[0], ast.Return)
            or not isinstance(expected.body[0], ast.Return)):
        return False
    return ast.dump(candidate.body[0].value, include_attributes=False) == ast.dump(
        expected.body[0].value, include_attributes=False,
    )


def evaluate_python_window_task_support(
    source_text: str,
    *,
    source_char_start: int,
    source_char_end: int,
    function_name: str,
    demand_key: str,
    record_id: str,
    upstream_revision: str,
    content_sha256: str,
    tokenizer_sha256: str,
    preprocessing_sha256: str,
    window_id: str,
    target_signature_sha256: str,
) -> dict[str, Any]:
    """Check a code window against an explicit registered API contract without running it."""
    if not isinstance(source_text, str) or not source_text or len(source_text.encode("utf-8")) > 8 * 1024 * 1024:
        raise ValueError("oracle source record must contain 1..8 MiB of UTF-8 text")
    if (isinstance(source_char_start, bool) or not isinstance(source_char_start, int) or source_char_start < 0
            or isinstance(source_char_end, bool) or not isinstance(source_char_end, int)
            or source_char_end <= source_char_start or source_char_end > len(source_text)):
        raise ValueError("oracle requires valid absolute source character offsets")
    if function_name not in _FUNCTION_CONTRACTS:
        raise ValueError("function_name is outside the registered independent oracle suite")
    if any(not isinstance(value, str) or not value for value in (demand_key, record_id, upstream_revision, window_id)):
        raise ValueError("oracle receipt requires demand, record, revision, and window identity")
    if any(not _sha(value) for value in (
        content_sha256, tokenizer_sha256, preprocessing_sha256, target_signature_sha256,
    )):
        raise ValueError("oracle receipt requires content, tokenizer, preprocessing, and target hashes")
    if hashlib.sha256(source_text.encode("utf-8")).hexdigest() != content_sha256:
        raise PermissionError("oracle source record does not match its content hash")
    source_window = source_text[source_char_start:source_char_end]
    candidate_sha256 = hashlib.sha256(source_window.encode("utf-8")).hexdigest()
    test_vectors = _TEST_VECTORS[function_name]
    oracle_self_check_passed = sum(
        _REFERENCE_FUNCTIONS[function_name](*vector["input"]) == vector["expected"]
        for vector in test_vectors
    )
    contract_matched = _matches_registered_contract(source_window, function_name)
    verified = contract_matched and oracle_self_check_passed == len(test_vectors)
    body = {
        "schema_version": "newera-program-task-support-receipt-v1",
        "oracle_id": _ORACLE_ID,
        "oracle_suite_sha256": _suite_sha256(),
        "oracle_method": "exact_ast_expression_equivalence_without_candidate_execution",
        "demand_key": demand_key,
        "function_name": function_name,
        "record_id": record_id,
        "upstream_revision": upstream_revision,
        "content_sha256": content_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "preprocessing_sha256": preprocessing_sha256,
        "window_id": window_id,
        "source_char_start": source_char_start,
        "source_char_end": source_char_end,
        "target_signature_sha256": target_signature_sha256,
        "candidate_code_sha256": candidate_sha256,
        "oracle_self_check_case_count": len(test_vectors),
        "oracle_self_check_passed_count": oracle_self_check_passed,
        "ast_contract_matched": contract_matched,
        "status": "verified" if verified else "not_verified",
        "candidate_code_executed": False,
        "source_payload_exported": False,
    }
    return {**body, "receipt_sha256": hashlib.sha256(_canonical(body)).hexdigest()}


def registered_python_task_functions() -> tuple[str, ...]:
    """Return the stable function names accepted by this exact-contract oracle."""
    return tuple(sorted(_FUNCTION_CONTRACTS))


def verify_python_window_task_support_receipt(
    receipt: dict[str, Any],
    *,
    demand_key: str | None = None,
    record_id: str | None = None,
    window_id: str | None = None,
    source_char_start: int | None = None,
    source_char_end: int | None = None,
    target_signature_sha256: str | None = None,
) -> bool:
    """Verify the receipt and, when supplied, its exact demand/window binding."""
    if not isinstance(receipt, dict):
        return False
    body = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    digest = receipt.get("receipt_sha256")
    required_fields = {
        "schema_version", "oracle_id", "oracle_suite_sha256", "oracle_method", "demand_key",
        "function_name", "record_id", "upstream_revision", "content_sha256", "tokenizer_sha256",
        "preprocessing_sha256", "window_id", "target_signature_sha256", "candidate_code_sha256",
        "source_char_start", "source_char_end",
        "oracle_self_check_case_count", "oracle_self_check_passed_count", "ast_contract_matched",
        "status", "candidate_code_executed", "source_payload_exported",
    }
    if (set(body) != required_fields
            or not _sha(digest) or hashlib.sha256(_canonical(body)).hexdigest() != digest
            or body.get("schema_version") != "newera-program-task-support-receipt-v1"
            or body.get("oracle_id") != _ORACLE_ID
            or body.get("oracle_suite_sha256") != _suite_sha256()
            or body.get("oracle_method") != "exact_ast_expression_equivalence_without_candidate_execution"
            or body.get("status") != "verified"
            or body.get("candidate_code_executed") is not False
            or body.get("source_payload_exported") is not False
            or body.get("function_name") not in _FUNCTION_CONTRACTS
            or body.get("oracle_self_check_case_count") != len(_TEST_VECTORS.get(body.get("function_name"), []))
            or body.get("oracle_self_check_passed_count") != body.get("oracle_self_check_case_count")
            or body.get("ast_contract_matched") is not True
            or not _sha(body.get("candidate_code_sha256"))):
        return False
    if (isinstance(body["source_char_start"], bool) or not isinstance(body["source_char_start"], int)
            or body["source_char_start"] < 0
            or isinstance(body["source_char_end"], bool) or not isinstance(body["source_char_end"], int)
            or body["source_char_end"] <= body["source_char_start"]):
        return False
    for field, expected in (
        ("demand_key", demand_key), ("record_id", record_id), ("window_id", window_id),
        ("source_char_start", source_char_start), ("source_char_end", source_char_end),
        ("target_signature_sha256", target_signature_sha256),
    ):
        if expected is not None and body.get(field) != expected:
            return False
    return all(isinstance(body.get(key), str) and body[key] for key in (
        "demand_key", "record_id", "upstream_revision", "window_id",
    )) and all(_sha(body.get(key)) for key in (
        "content_sha256", "tokenizer_sha256", "preprocessing_sha256", "target_signature_sha256",
    ))


__all__ = [
    "evaluate_python_window_task_support", "verify_python_window_task_support_receipt",
    "registered_python_task_functions",
]
