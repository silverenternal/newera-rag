"""Resolve explicit capability phrases into non-authorizing change requests.

This linker performs exact, versioned alias matching against capabilities in a
verified training-need plan. It does not embed text, infer missing ontology
edges, grant authority, retrieve data, or mutate a model. Ambiguity abstains.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

from .capability_request import compile_capability_request
from .compiler import verify_training_need_plan


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_MODES = {"strengthen", "preserve", "reduce", "repair"}
_REDUCE_THRESHOLD = re.compile(
    r"(?:to|at most|no more than|below|<=|降至|降到|降低至|降低到|不超过|低于|不高于)\s*"
    r"(-?(?:\d+(?:\.\d*)?|\.\d+))",
    re.IGNORECASE,
)
_NEGATION = re.compile(r"\b(?:not|don t|do not|never)\b|不要|不想|不需要|无需|别", re.IGNORECASE)


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _normalize(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold()
    normalized = "".join(character if character.isalnum() else " " for character in folded)
    return " ".join(normalized.split())


def _valid_identifier(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}", value) is not None


def verify_concept_ontology(ontology: Mapping[str, Any]) -> bool:
    """Verify the content identity and constrained schema of an alias ontology."""
    if not isinstance(ontology, Mapping):
        return False
    if ontology.get("schema_version") != "newera-rag7-capability-alias-ontology-v1":
        return False
    claimed = ontology.get("ontology_sha256")
    if not isinstance(claimed, str) or _SHA256.fullmatch(claimed) is None:
        return False
    body = {key: value for key, value in ontology.items() if key != "ontology_sha256"}
    try:
        if _digest(body) != claimed:
            return False
    except (TypeError, ValueError):
        return False
    entries = ontology.get("entries")
    mode_aliases = ontology.get("mode_aliases")
    if not isinstance(entries, list) or not entries or len(entries) > 512:
        return False
    if not isinstance(mode_aliases, Mapping) or set(mode_aliases) != _MODES:
        return False
    keys: set[tuple[str, str]] = set()
    for entry in entries:
        if (not isinstance(entry, Mapping) or set(entry) != {
            "capability_id", "metric_id", "aliases",
        }):
            return False
        key = (entry.get("capability_id"), entry.get("metric_id"))
        aliases = entry.get("aliases")
        if (not all(_valid_identifier(item) for item in key) or key in keys
                or not isinstance(aliases, list) or not aliases or len(aliases) > 64):
            return False
        keys.add(key)
        normalized = [_normalize(alias) for alias in aliases if isinstance(alias, str)]
        if (len(normalized) != len(aliases) or any(not alias for alias in normalized)
                or len(normalized) != len(set(normalized))):
            return False
    for mode, aliases in mode_aliases.items():
        if not isinstance(aliases, list) or not aliases or len(aliases) > 32:
            return False
        normalized = [_normalize(alias) for alias in aliases if isinstance(alias, str)]
        if (len(normalized) != len(aliases) or any(not alias for alias in normalized)
                or len(normalized) != len(set(normalized))):
            return False
    return True


def _ascii_word_boundary(text: str, start: int, end: int, alias: str) -> bool:
    if alias and alias[0].isascii() and alias[0].isalnum() and start > 0:
        if text[start - 1].isascii() and text[start - 1].isalnum():
            return False
    if alias and alias[-1].isascii() and alias[-1].isalnum() and end < len(text):
        if text[end].isascii() and text[end].isalnum():
            return False
    return True


def _find_aliases(text: str, aliases: Sequence[str]) -> list[tuple[int, int, str]]:
    normalized_text = _normalize(text)
    matches = []
    for raw_alias in aliases:
        alias = _normalize(raw_alias)
        offset = 0
        while True:
            start = normalized_text.find(alias, offset)
            if start < 0:
                break
            end = start + len(alias)
            if _ascii_word_boundary(normalized_text, start, end, alias):
                matches.append((start, end, raw_alias))
            offset = start + 1
    return sorted(matches)


def _mode_matches(text: str, ontology: Mapping[str, Any]) -> dict[str, list[tuple[int, int, str]]]:
    mode_aliases = ontology["mode_aliases"]
    return {
        mode: _find_aliases(text, aliases)
        for mode, aliases in mode_aliases.items()
        if _find_aliases(text, aliases)
    }


def _abstain(input_sha256: str, ontology_sha256: str, plan_sha256: str,
             reason: str, matches: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "schema_version": "newera-rag7-capability-concept-link-v1",
        "status": "abstain",
        "reason": reason,
        "input_sha256": input_sha256,
        "ontology_sha256": ontology_sha256,
        "training_need_plan_sha256": plan_sha256,
        "matches": matches or [],
        "authorization_state": "not_verified",
        "training_candidate_retrieval_allowed": False,
        "compiled_request_candidate_retrieval_recommended": False,
        "model_mutation_allowed": False,
    }


def compile_natural_language_capability_request(
    text: str,
    *,
    training_need_plan: Mapping[str, Any],
    ontology: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve exact aliases and compile only an unambiguous request.

    Raw request text is never returned. The deterministic request remains
    recommendation-only; the upstream capability-request contract is retained.
    """
    if not isinstance(text, str) or not 1 <= len(text) <= 4096:
        raise ValueError("request text must contain 1..4096 characters")
    if any(ord(character) < 32 and character not in "\t\n\r" for character in text):
        raise ValueError("request text contains unsupported control characters")
    input_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if not verify_training_need_plan(dict(training_need_plan)):
        raise PermissionError("natural-language linking requires a hash-valid training-need plan")
    if not verify_concept_ontology(ontology):
        raise PermissionError("capability alias ontology failed integrity or schema validation")
    plan_sha256 = str(training_need_plan["plan_sha256"])
    ontology_sha256 = str(ontology["ontology_sha256"])

    state_keys = {
        (row.get("capability_id"), row.get("metric_id"))
        for row in training_need_plan.get("capability_state", [])
        if isinstance(row, Mapping)
    }
    alias_candidates: list[tuple[int, int, tuple[str, str], str]] = []
    for entry in ontology["entries"]:
        key = (entry["capability_id"], entry["metric_id"])
        if key not in state_keys:
            continue
        for start, end, alias in _find_aliases(text, entry["aliases"]):
            alias_candidates.append((start, end, key, alias))
    alias_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    alias_candidates = [
        candidate for candidate in alias_candidates
        if not any(
            other[0] <= candidate[0] and candidate[1] <= other[1]
            and (other[1] - other[0]) > (candidate[1] - candidate[0])
            for other in alias_candidates
        )
    ]
    if not alias_candidates:
        return _abstain(input_sha256, ontology_sha256, plan_sha256, "no_registered_capability_alias_match")

    conflict_pairs = set()
    for index, left in enumerate(alias_candidates):
        for right in alias_candidates[index + 1:]:
            if right[0] >= left[1]:
                break
            if left[2] != right[2]:
                conflict_pairs.update((left[2], right[2]))
    if conflict_pairs:
        return _abstain(
            input_sha256, ontology_sha256, plan_sha256,
            "overlapping_aliases_resolve_to_multiple_registered_capabilities",
        )

    modes = _mode_matches(text, ontology)
    if len(modes) != 1:
        reason = "no_explicit_request_mode" if not modes else "conflicting_request_modes"
        return _abstain(input_sha256, ontology_sha256, plan_sha256, reason)
    mode, mode_occurrences = next(iter(modes.items()))
    normalized_text = _normalize(text)
    normalized_mode_starts = [start for start, _end, _alias in mode_occurrences]
    negation_hits = [match.start() for match in _NEGATION.finditer(normalized_text)]
    if any(any(0 <= mode_start - negation_start <= 20 for negation_start in negation_hits)
           for mode_start in normalized_mode_starts):
        return _abstain(input_sha256, ontology_sha256, plan_sha256, "negated_intent_abstains")

    unique_keys = sorted({item[2] for item in alias_candidates})
    matches = []
    for capability_id, metric_id in unique_keys:
        matched_aliases = sorted({
            alias for start, end, key, alias in alias_candidates
            if key == (capability_id, metric_id)
        })
        matches.append({
            "capability_id": capability_id,
            "metric_id": metric_id,
            "matched_alias_sha256": sorted(hashlib.sha256(alias.encode("utf-8")).hexdigest()
                                            for alias in matched_aliases),
            "mention_count": sum(1 for item in alias_candidates if item[2] == (capability_id, metric_id)),
        })

    threshold: float | None = None
    if mode == "reduce":
        threshold_matches = list(_REDUCE_THRESHOLD.finditer(unicodedata.normalize("NFKC", text).casefold()))
        if not threshold_matches:
            return _abstain(input_sha256, ontology_sha256, plan_sha256,
                            "reduce_request_requires_explicit_score_threshold", matches)
        if len(threshold_matches) != 1:
            return _abstain(input_sha256, ontology_sha256, plan_sha256,
                            "multiple_reduce_thresholds_unsupported", matches)
        threshold_match = threshold_matches[0]
        threshold = float(threshold_match.group(1))
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            return _abstain(input_sha256, ontology_sha256, plan_sha256,
                            "reduce_threshold_out_of_range", matches)

    targets = [
        ({"capability_id": capability_id, "metric_id": metric_id, "maximum_score": threshold}
         if mode == "reduce" else {"capability_id": capability_id, "metric_id": metric_id})
        for capability_id, metric_id in unique_keys
    ]
    request_id = "nlp_" + _digest({
        "input_sha256": input_sha256,
        "plan_sha256": plan_sha256,
        "ontology_sha256": ontology_sha256,
    })[:32]
    request = compile_capability_request(
        dict(training_need_plan),
        request_id=request_id,
        request_mode=mode,
        targets=targets,
        protected_capabilities=None,
        requester_id="auto_concept_linker_v1",
        request_evidence_ref="urn:newera:rag7:request_text_sha256:" + input_sha256,
    )
    return {
        "schema_version": "newera-rag7-capability-concept-link-v1",
        "status": "resolved",
        "reason": "exact_registered_alias_and_explicit_mode",
        "input_sha256": input_sha256,
        "ontology_sha256": ontology_sha256,
        "training_need_plan_sha256": plan_sha256,
        "request_mode": mode,
        "matches": matches,
        "request": request,
        "authorization_state": "not_verified",
        "training_candidate_retrieval_allowed": False,
        "compiled_request_candidate_retrieval_recommended": request["training_candidate_retrieval_allowed"],
        "model_mutation_allowed": False,
    }


__all__ = ["compile_natural_language_capability_request", "verify_concept_ontology"]
