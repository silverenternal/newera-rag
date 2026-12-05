"""High-precision routing for bounded natural-language governance questions."""
from __future__ import annotations

import re
from typing import Any


_INTENT_PATTERNS = {
    "counterfactual": (
        r"\bwhat if\b", r"\bcounterfactual\b", r"\bif\b.*\b(revok\w*|withdraw\w*|chang\w*)\b",
        r"\bimpact closure\b", r"\bdownstream (?:object|artifact|dependency)",
        r"\bdownstream\b.*\b(?:affected|depend\w*)\b",
        r"\bdependency closure\b", r"\btransitive(?:ly)? affected\b",
        r"\b(?:recovery plan|recovery actions?)\b", r"\bquarantin\w* or restor\w*\b",
        r"如果", r"假设", r"撤销后", r"撤回后", r"变更后", r"影响闭包", r"下游对象",
        r"传递影响", r"传递依赖对象", r"安全恢复方案", r"恢复动作", r"隔离或恢复", r"受影响",
    ),
    "current": (
        r"\bcurrent(?:ly)?\b", r"\bnow\b", r"\ballowed now\b", r"\bcan .* use\b",
        r"\bmay enter\b", r"\ballowed to enter\b", r"\beligib\w*\b",
        r"\btraining eligibility\b", r"\blive grant and quality state\b",
        r"当前", r"现在", r"目前", r"还能不能", r"是否允许", r"资格", r"能否.*进入",
        r"是否满足.*训练", r"授权和质量状态是否允许",
    ),
    "historical": (
        r"\bhistory\b", r"\bhistorical\b", r"\bas of\b", r"\bat that time\b",
        r"\btemporal status\b", r"\bknowledge time\b", r"\bvalid time\b",
        r"\bknown and effective\b", r"\bhistorical view\b",
        r"历史", r"当时", r"此前", r"某时点", r"时间状态", r"知识时点", r"有效时点",
        r"是否已知", r"是否.*生效",
    ),
    "training_lineage": (
        r"\btraining lineage\b", r"\btraining impact\b", r"\bused for training\b",
        r"\bwhich batches\b", r"\bwhich checkpoints\b", r"训练链路", r"训练影响",
        r"训练用过", r"哪些批次", r"哪些检查点",
    ),
}


def route_governance_question(
    question: str,
    *,
    changed_ids: Any = None,
    boundary: Any = None,
) -> str:
    """Map an explicit question to one typed view; ambiguous or unsupported text abstains.

    This parser only routes a bounded intent. It does not infer purpose, identifiers,
    authorization, dates, or facts from the question and does not generate an answer.
    Counterfactuals must provide changed record IDs and a typed recovery boundary
    separately in the request.
    """
    if not isinstance(question, str) or not question.strip() or len(question) > 4_000:
        raise ValueError("question must contain 1..4000 non-whitespace characters")
    folded = question.casefold()
    matches = {
        intent for intent, patterns in _INTENT_PATTERNS.items()
        if any(re.search(pattern, folded) for pattern in patterns)
    }
    if "counterfactual" in matches:
        if len(matches - {"counterfactual", "training_lineage"}) > 0:
            raise ValueError("question mixes counterfactual and unrelated governance intents")
        if (not isinstance(changed_ids, list) or not changed_ids
                or not all(isinstance(item, str) and item for item in changed_ids)
                or not isinstance(boundary, str) or not boundary):
            raise ValueError("counterfactual questions require typed changed_ids and boundary fields")
        return "counterfactual"
    if len(matches) != 1:
        raise ValueError("question intent is unsupported or ambiguous; use one explicit governance view")
    return next(iter(matches))
