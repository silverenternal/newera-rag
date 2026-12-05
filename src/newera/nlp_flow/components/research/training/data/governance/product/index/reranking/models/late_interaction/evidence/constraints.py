"""Explicit finance constraints and conservative evidence ranking on ROCm."""

from __future__ import annotations

from dataclasses import dataclass
import re

from .......runtime.gpu import require_rocm_cuda0

_COUNTRY = re.compile(
    r"(?P<ca>\b(?:canada|canadian|cra|rrsp|rrif|tfsa|resp)\b)"
    r"|(?P<us>\b(?:united states|(?-i:US|USA)|u\.s|irs|401\s*\(?k|403\s*\(?b)\b)"
    r"|(?P<gb>\b(?:united kingdom|(?-i:UK)|britain|british|hmrc|stocks and shares isa)\b)"
    r"|(?P<au>\b(?:australia|australian|superannuation)\b)",
    re.IGNORECASE,
)
_PRODUCT = re.compile(
    r"(?P<rrsp>\b(?:rrsps?|registered retirement savings plans?)\b)"
    r"|(?P<tfsa>\b(?:tfsas?|tax.free savings accounts?)\b)"
    r"|(?P<retirement_plan>\b401\s*\(?k\)?\b)"
    r"|(?P<ira>\b(?:iras?|individual retirement accounts?)\b)"
    r"|(?P<hsa>\b(?:hsas?|health savings accounts?)\b)"
    r"|(?P<isa>\b(?:isas|(?-i:ISA)|individual savings accounts?)\b)"
    r"|(?P<etf>\b(?:etfs?|exchange.traded funds?)\b)"
    r"|(?P<mortgage>\bmortgages?\b)",
    re.IGNORECASE,
)
_YEAR = re.compile(r"\b(?:19|20)[0-9]{2}\b")
_PRODUCT_COUNTRY = {"rrsp": "ca", "tfsa": "ca", "retirement_plan": "us", "ira": "us", "isa": "gb"}
_ACTION = re.compile(
    r"(?P<withdraw>\b(?:withdraw\w*|cash(?:ing)? out|take money out|early distributions?)\b)"
    r"|(?P<contribute>\b(?:contribut\w*|deposit\w*|pay(?:ing)? into)\b)"
    r"|(?P<tax>\b(?:tax(?:es|ed|ing|ation|able)?|withhold\w*|deduct\w*)\b)"
    r"|(?P<transfer>\b(?:transfer\w*|roll[- ]?over\w*)\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class FinanceFields:
    countries: frozenset[str]
    products: frozenset[str]
    years: frozenset[str]
    actions: frozenset[str]


def finance_fields(text: str) -> FinanceFields:
    """Extract only stated fields and unambiguous account aliases."""
    countries = {match.lastgroup for match in _COUNTRY.finditer(text)}
    products = frozenset(match.lastgroup for match in _PRODUCT.finditer(text))
    if not countries:
        countries = {_PRODUCT_COUNTRY[product] for product in products if product in _PRODUCT_COUNTRY}
    return FinanceFields(
        frozenset(countries), products,
        frozenset(_YEAR.findall(text)),
        frozenset(match.lastgroup for match in _ACTION.finditer(text)),
    )


def constraint_features(query: FinanceFields, passage: FinanceFields) -> tuple[float, float, float, float]:
    """Describe jurisdiction, account, time and action support in one evidence chunk."""
    match = query.countries & passage.countries
    contradiction = len(query.countries) == len(passage.countries) == 1 and not match
    jurisdiction = -1.0 if contradiction else len(match) / max(len(query.countries), 1)
    return (
        jurisdiction,
        len(query.products & passage.products) / max(len(query.products), 1),
        float(bool(query.years & passage.years)),
        len(query.actions & passage.actions) / max(len(query.actions), 1),
    )


def rank_evidence(
    features: list[tuple[float, float, float, float]], reader: dict[int, float] | None = None,
) -> tuple[dict[str, list[int]], float]:
    """Score the full LateOn order using bounded residuals and preserve unknown evidence."""
    import torch

    device = require_rocm_cuda0(torch, "cuda:0")
    if not features or len(features) > 1500:
        raise ValueError("evidence ranking requires one row per admitted LateOn record")
    if reader is not None and (not reader or min(reader) < 0 or max(reader) >= len(features)):
        raise ValueError("reader scores must bind admitted records")
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    fields = torch.tensor(features, device=device, dtype=torch.float32)
    original = -(torch.arange(1, len(features) + 1, device=device, dtype=torch.float32)).log()
    weights = torch.tensor([0.65, 0.40, 0.25, 0.20], device=device)
    field_score = fields @ weights
    scores = {"fields": original + field_score}
    if reader is not None:
        indices = torch.tensor(list(reader), device=device, dtype=torch.long)
        margins = torch.tensor(list(reader.values()), device=device, dtype=torch.float32)
        # Unscored candidates and abstentions keep their original eligibility.
        confidence = torch.zeros_like(original).index_copy_(0, indices, torch.tanh(margins / 6.0))
        scores["reader"] = 0.45 * original + 0.8 * confidence
        scores["combined"] = 0.45 * original + 0.65 * field_score + 0.8 * confidence
    matrix = torch.stack(list(scores.values()))
    order = torch.argsort(matrix, dim=1, descending=True, stable=True)
    end.record()
    end.synchronize()
    elapsed = start.elapsed_time(end)
    if elapsed <= 0 or not bool(torch.isfinite(matrix).all().item()):
        raise RuntimeError("evidence reranker requires measurable finite ROCm scores")
    return dict(zip(scores, order.tolist(), strict=True)), elapsed
