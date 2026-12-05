"""Versioned metric semantics for turning learner observations into data needs.

The v1 training-demand protocol treated every metric as a bounded score where
higher was better.  This module defines the v2 contract without rewriting old
ledger artifacts: callers can explicitly state units, direction, aggregation,
denominator, provenance, and the scale used to compare unlike metrics.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Literal


Direction = Literal["higher_is_better", "lower_is_better"]
Normalization = Literal["absolute", "relative_to_reference"]
IndependentUnit = Literal["record", "query", "source_family"]

_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/+-]{0,127}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _finite(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be a finite number")
    return result


def _identifier(value: Any, field: str) -> str:
    if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
        raise ValueError(f"{field} must be a stable identifier")
    return value


@dataclass(frozen=True)
class MetricSpec:
    """Interpretation and provenance contract for one registered metric."""

    metric_id: str
    unit: str
    direction: Direction
    target: float
    reference: float
    normalization: Normalization
    normalization_scale: float
    aggregation: str
    denominator: str
    independent_unit: IndependentUnit
    checkpoint_sha256: str
    suite_id: str

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "MetricSpec":
        fields = {
            "metric_id", "unit", "direction", "target", "reference",
            "normalization", "normalization_scale", "aggregation", "denominator", "independent_unit",
            "checkpoint_sha256", "suite_id",
        }
        if not isinstance(value, dict) or set(value) != fields:
            raise ValueError("metric_spec must use the complete v2 metric contract")
        direction = value["direction"]
        if direction not in {"higher_is_better", "lower_is_better"}:
            raise ValueError("metric direction must be higher_is_better or lower_is_better")
        normalization = value["normalization"]
        if normalization not in {"absolute", "relative_to_reference"}:
            raise ValueError("metric normalization must be absolute or relative_to_reference")
        unit = value["unit"]
        aggregation = value["aggregation"]
        denominator = value["denominator"]
        independent_unit = value["independent_unit"]
        for name, item in (("unit", unit), ("aggregation", aggregation), ("denominator", denominator)):
            if not isinstance(item, str) or not item.strip() or len(item) > 128:
                raise ValueError(f"metric {name} must be a bounded nonempty string")
        if independent_unit not in {"record", "query", "source_family"}:
            raise ValueError("metric independent_unit must be record, query or source_family")
        scale = _finite(value["normalization_scale"], "normalization_scale")
        if scale <= 0:
            raise ValueError("normalization_scale must be positive")
        digest = value["checkpoint_sha256"]
        if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
            raise ValueError("metric checkpoint_sha256 must be a lowercase SHA-256 digest")
        return cls(
            metric_id=_identifier(value["metric_id"], "metric_id"),
            unit=unit.strip(),
            direction=direction,
            target=_finite(value["target"], "metric target"),
            reference=_finite(value["reference"], "metric reference"),
            normalization=normalization,
            normalization_scale=scale,
            aggregation=aggregation.strip(),
            denominator=denominator.strip(),
            independent_unit=independent_unit,
            checkpoint_sha256=digest,
            suite_id=_identifier(value["suite_id"], "suite_id"),
        )

    def normalized_shortfall(self, observed: float) -> tuple[float, float]:
        """Return (raw nonnegative gap, normalized nonnegative gap)."""
        observed = _finite(observed, "observed metric")
        signed_gap = observed - self.target if self.direction == "lower_is_better" else self.target - observed
        raw_gap = max(signed_gap, 0.0)
        if self.normalization == "absolute":
            scale = self.normalization_scale
        else:
            scale = abs(self.reference)
            if scale == 0:
                scale = self.normalization_scale
        if scale <= 0:
            raise ValueError("normalization scale must be positive")
        # Saturate the normalized planning contribution, not the observed metric.
        # Candidate priorities are contractually bounded to [0, 1]; raw values
        # remain available in the compiled plan and keep their native units.
        return raw_gap, min(raw_gap / scale, 1.0)

    def adapt_observation(self, observation: "MetricObservation") -> "MetricObservation":
        """Convert a compatible observation into this metric's declared unit.

        Only the mathematically equivalent token cross-entropy units are
        convertible. Other unit mismatches remain an error; the compiler never
        guesses that two arbitrary score labels share a scale.
        """
        if observation.aggregation != self.aggregation:
            raise ValueError("observed metric aggregation does not match its registered spec")
        if observation.unit == self.unit:
            return observation
        nll_units = {"nats/token", "bits/token"}
        if observation.unit not in nll_units or self.unit not in nll_units:
            raise ValueError("observed metric unit does not match its registered spec")
        factor = math.log(2.0) if observation.unit == "bits/token" else 1.0 / math.log(2.0)
        return MetricObservation(
            value=observation.value * factor,
            denominator=observation.denominator,
            record_count=observation.record_count,
            query_count=observation.query_count,
            source_family_count=observation.source_family_count,
            unit=self.unit,
            aggregation=observation.aggregation,
        )

    def independent_count(self, observation: "MetricObservation") -> int:
        return {
            "record": observation.record_count,
            "query": observation.query_count,
            "source_family": observation.source_family_count,
        }[self.independent_unit]


@dataclass(frozen=True)
class MetricObservation:
    value: float
    denominator: int
    record_count: int
    query_count: int
    source_family_count: int
    unit: str
    aggregation: str

    def __post_init__(self) -> None:
        _finite(self.value, "observed metric")
        for name in ("denominator", "record_count", "query_count", "source_family_count"):
            item = getattr(self, name)
            if isinstance(item, bool) or not isinstance(item, int) or item < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.denominator < 1:
            raise ValueError("metric denominator must be positive")
        if not isinstance(self.unit, str) or not self.unit.strip():
            raise ValueError("metric unit must be a nonempty string")
        if not isinstance(self.aggregation, str) or not self.aggregation.strip():
            raise ValueError("metric aggregation must be a nonempty string")

    @classmethod
    def from_v2_row(cls, row: dict[str, Any]) -> "MetricObservation":
        fields = {
            "capability_id", "metric_id", "value", "unit", "aggregation",
            "denominator", "record_count", "query_count", "source_family_count",
        }
        if not isinstance(row, dict) or set(row) != fields:
            raise ValueError("v2 metric rows must include value, unit, denominator and independent sample counts")
        return cls(
            value=_finite(row["value"], "metric value"),
            denominator=row["denominator"],
            record_count=row["record_count"],
            query_count=row["query_count"],
            source_family_count=row["source_family_count"],
            unit=row["unit"],
            aggregation=row["aggregation"],
        )

    @classmethod
    def token_nll(
        cls,
        *,
        nll_sum_nats: float,
        target_tokens: int,
        record_count: int,
        source_family_count: int,
        unit: Literal["nats/token", "bits/token"] = "nats/token",
    ) -> "MetricObservation":
        """Adapt a token-loss aggregate while preserving its true independent counts."""
        total = _finite(nll_sum_nats, "nll_sum_nats")
        if total < 0 or isinstance(target_tokens, bool) or not isinstance(target_tokens, int) or target_tokens < 1:
            raise ValueError("NLL requires a nonnegative finite sum and positive integer target-token denominator")
        value = total / target_tokens
        if unit == "bits/token":
            value /= math.log(2.0)
        elif unit != "nats/token":
            raise ValueError("token NLL unit must be nats/token or bits/token")
        return cls(
            value=value,
            denominator=target_tokens,
            record_count=record_count,
            query_count=0,
            source_family_count=source_family_count,
            unit=unit,
            aggregation="token_weighted_mean",
        )


def legacy_score_spec(metric_id: str, target: float, checkpoint_sha256: str, suite_id: str) -> MetricSpec:
    """Translate a v1 bounded higher-is-better score into explicit v2 semantics."""
    return MetricSpec.from_dict({
        "metric_id": metric_id,
        "unit": "score",
        "direction": "higher_is_better",
        "target": target,
        "reference": 0.0,
        "normalization": "absolute",
        "normalization_scale": 1.0,
        "aggregation": "legacy_score",
        "denominator": "sample_count",
        "independent_unit": "record",
        "checkpoint_sha256": checkpoint_sha256,
        "suite_id": suite_id,
    })
