"""Render grounded claim objects without introducing unsupported propositions."""
from __future__ import annotations

import hashlib
import json
from typing import Any

from ..conversation import verify_grounded_answer


_FIELD_LABELS = {
    "zh": {
        "event_id": "事件标识",
        "event_type": "事件类型",
        "subject_id": "事件主体标识",
        "trace_id": "追踪标识",
        "recorded_at_utc": "记录时间（UTC）",
        "valid_from_utc": "有效期起点（UTC）",
        "valid_until_utc": "有效期终点（UTC）",
        "temporal_status": "双时间状态",
        "payload_sha256": "载荷摘要",
        "source_revision_binding": "来源修订绑定",
        "requested_purpose_currently_allowed": "当前用途授权结论",
        "authorization_basis": "授权依据",
        "authorization_binding_id": "授权绑定标识",
        "active_route_grant_ids": "当前路由授权标识",
        "authorization_store_generation": "授权存储代次",
        "authorization_valid_until": "授权有效期终点",
        "boundary": "反事实恢复边界",
        "changed_ids": "变更对象标识",
        "affected_ids": "影响对象闭包",
        "minimum_recovery": "最小恢复方案",
        "evidence_contract": "血缘证据支持边界",
    },
    "en": {
        "event_id": "event identifier",
        "event_type": "event type",
        "subject_id": "event subject identifier",
        "trace_id": "trace identifier",
        "recorded_at_utc": "recorded time (UTC)",
        "valid_from_utc": "validity start (UTC)",
        "valid_until_utc": "validity end (UTC)",
        "temporal_status": "bitemporal status",
        "payload_sha256": "payload digest",
        "source_revision_binding": "source revision binding",
        "requested_purpose_currently_allowed": "current authorization decision for this purpose",
        "authorization_basis": "authorization basis",
        "authorization_binding_id": "authorization binding identifier",
        "active_route_grant_ids": "active route grant identifiers",
        "authorization_store_generation": "authorization store generation",
        "authorization_valid_until": "authorization validity end",
        "boundary": "counterfactual recovery boundary",
        "changed_ids": "changed object identifiers",
        "affected_ids": "affected object closure",
        "minimum_recovery": "minimum recovery plan",
        "evidence_contract": "lineage evidence boundary",
    },
}


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _claim_sentence(claim: dict[str, Any], *, language: str, citation_ref: str) -> str:
    field = claim.get("field")
    label = _FIELD_LABELS[language].get(field)
    if label is None:
        raise ValueError(f"no allowlisted answer label exists for claim field {field!r}")
    value = json.dumps(claim.get("value"), ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"), allow_nan=False)
    if language == "zh":
        return f"已核验的结构化结果中，{label}为 {value}。{citation_ref}"
    return f"The verified structured result reports {label} as {value}. {citation_ref}"


def render_grounded_answer(answer: dict[str, Any], *, language: str = "zh") -> dict[str, Any]:
    """Render one closed-world sentence per checked claim and preserve citation links.

    This is a deterministic verbalizer, not an LLM and not a semantic entailment
    model. It serializes only verified claim values through fixed field labels.
    """
    if not isinstance(language, str) or language not in _FIELD_LABELS:
        raise ValueError("answer language must be 'zh' or 'en'")
    if not verify_grounded_answer(answer):
        raise ValueError("structured answer failed claim/citation verification")
    citations = {item["citation_id"]: item for item in answer["citations"]}
    if len(citations) != len(answer["citations"]):
        raise ValueError("structured answer has duplicate citation identities")

    sentences = []
    citation_index = []
    for position, claim in enumerate(answer["claims"], start=1):
        citation = citations.get(claim["citation_id"])
        if citation is None:
            raise ValueError("claim has no matching evidence citation")
        citation_ref = f"[E{position}]"
        sentence = _claim_sentence(claim, language=language, citation_ref=citation_ref)
        sentences.append({
            "position": position,
            "text": sentence,
            "claim_id": claim["claim_id"],
            "citation_ref": citation_ref,
            "citation_id": claim["citation_id"],
        })
        citation_index.append({
            "citation_ref": citation_ref,
            "citation_id": citation["citation_id"],
            "json_pointer": citation["evidence_span"]["json_pointer"],
            "pointer_kind": citation["evidence_span"]["pointer_kind"],
            "value_sha256": citation["evidence_span"]["value_sha256"],
        })

    if sentences:
        text = "\n".join(sentence["text"] for sentence in sentences)
        abstained = False
    elif language == "zh":
        text = "当前视图没有可引用的事实，因此不提供事实性结论。"
        abstained = True
    else:
        text = "This view has no citable facts, so no factual conclusion is provided."
        abstained = True

    return {
        "schema_version": "newera-rag7-rendered-answer-v1",
        "turn_id": answer["turn_id"],
        "language": language,
        "structured_answer_sha256": _sha256(answer),
        "text": text,
        "sentences": sentences,
        "citation_index": citation_index,
        "abstained": abstained,
        "renderer": "closed_world_claim_verbalizer_v1",
    }


def verify_rendered_answer(answer: dict[str, Any], rendered: dict[str, Any]) -> bool:
    """Recheck the rendering's exact claim coverage, citation map, and answer binding."""
    if not isinstance(rendered, dict) or not verify_grounded_answer(answer):
        return False
    language = rendered.get("language")
    if not isinstance(language, str) or language not in _FIELD_LABELS:
        return False
    try:
        expected_sentences = []
        expected_citations = []
        citations = {item["citation_id"]: item for item in answer["citations"]}
        if len(citations) != len(answer["citations"]):
            return False
        for position, claim in enumerate(answer["claims"], start=1):
            citation = citations.get(claim["citation_id"])
            if citation is None:
                return False
            citation_ref = f"[E{position}]"
            expected_sentences.append({
                "position": position,
                "text": _claim_sentence(claim, language=language, citation_ref=citation_ref),
                "claim_id": claim["claim_id"],
                "citation_ref": citation_ref,
                "citation_id": claim["citation_id"],
            })
            expected_citations.append({
                "citation_ref": citation_ref,
                "citation_id": citation["citation_id"],
                "json_pointer": citation["evidence_span"]["json_pointer"],
                "pointer_kind": citation["evidence_span"]["pointer_kind"],
                "value_sha256": citation["evidence_span"]["value_sha256"],
            })
        expected_text = (
            "\n".join(item["text"] for item in expected_sentences)
            if expected_sentences else
            "当前视图没有可引用的事实，因此不提供事实性结论。"
            if language == "zh" else
            "This view has no citable facts, so no factual conclusion is provided."
        )
        expected = {
            "schema_version": "newera-rag7-rendered-answer-v1",
            "turn_id": answer["turn_id"],
            "language": language,
            "structured_answer_sha256": _sha256(answer),
            "text": expected_text,
            "sentences": expected_sentences,
            "citation_index": expected_citations,
            "abstained": not bool(expected_sentences),
            "renderer": "closed_world_claim_verbalizer_v1",
        }
    except (KeyError, TypeError, ValueError):
        return False
    return rendered == expected
