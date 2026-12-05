"""Map governed source evidence spans onto native-tokenizer training targets."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import hashlib
import json
import re
import unicodedata
from typing import Any, Iterable


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


@dataclass(frozen=True)
class TrainingWindow:
    """One content-bound model input and its exact supervised target mask."""

    window_id: str
    record_id: str
    revision: str
    content_sha256: str
    tokenizer_sha256: str
    normalization: str
    source_char_start: int
    source_char_end: int
    normalized_char_start: int
    normalized_char_end: int
    token_start: int
    token_end: int
    context_token_start: int
    target_token_start: int
    input_ids: tuple[int, ...]
    target_mask: tuple[bool, ...]
    evidence_span_ids: tuple[str, ...]
    evidence_spans: tuple[tuple[str, int, int], ...]
    target_count: int
    context_length: int
    sequence_length: int
    exposure_ordinal: int

    def __post_init__(self) -> None:
        for name, value in (("content_sha256", self.content_sha256),
                            ("tokenizer_sha256", self.tokenizer_sha256)):
            if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")
        if not self.record_id or not self.revision or not self.window_id:
            raise ValueError("window identity requires record, revision, and window IDs")
        if self.normalization not in {"identity", "NFC"}:
            raise ValueError("window normalization must be identity or NFC")
        if len(self.input_ids) != len(self.target_mask) or len(self.input_ids) > self.sequence_length:
            raise ValueError("window token IDs and target mask must align within sequence_length")
        if self.target_count != sum(self.target_mask) or self.target_count < 1:
            raise ValueError("window target_count must equal the nonempty supervised mask")
        if self.context_length + self.target_count != len(self.input_ids):
            raise ValueError("context and target lengths must account for the complete window")
        if not self.evidence_span_ids or not self.evidence_spans:
            raise ValueError("training window must bind at least one retrieval evidence span")

    def public_dict(self) -> dict[str, Any]:
        """Serialize the window contract without copying token IDs into a catalog."""
        value = asdict(self)
        value.pop("input_ids")
        value["target_mask_sha256"] = hashlib.sha256(
            bytes(1 if item else 0 for item in self.target_mask)
        ).hexdigest()
        value.pop("target_mask")
        value["evidence_span_ids"] = list(self.evidence_span_ids)
        value["evidence_spans"] = [
            {"span_id": span_id, "source_char_start": start, "source_char_end": end}
            for span_id, start, end in self.evidence_spans
        ]
        return value


def _normalize_source(text: str, normalization: str) -> str:
    """Normalize one complete source without quadratic per-prefix processing."""
    if normalization == "identity":
        return text
    if normalization != "NFC":
        raise ValueError("normalization must be identity or NFC")
    return unicodedata.normalize("NFC", text)


def _map_raw_span(
    start: int, end: int, *, text: str, normalization: str, normalized_length: int,
) -> tuple[int, int]:
    if isinstance(start, bool) or not isinstance(start, int) or isinstance(end, bool) or not isinstance(end, int):
        raise ValueError("evidence character offsets must be integers")
    if not 0 <= start < end <= len(text):
        raise ValueError("evidence character span must be a nonempty in-range half-open interval")
    if normalization == "identity":
        normalized_start, normalized_end = start, end
    else:
        # Expand boundaries inside combining sequences. Only the small local
        # cluster is walked; constructing a normalized prefix for every source
        # character would be quadratic on large repository files.
        while start > 0 and unicodedata.combining(text[start]) != 0:
            start -= 1
        while end < len(text) and unicodedata.combining(text[end]) != 0:
            end += 1
        normalized_start = len(unicodedata.normalize("NFC", text[:start]))
        normalized_end = len(unicodedata.normalize("NFC", text[:end]))
        # NFC also composes sequences whose characters have canonical combining
        # class zero, notably Hangul Jamo. In that case a source span beginning
        # inside the sequence can collapse to an empty normalized interval even
        # though neither boundary is marked as a combining character.
        while normalized_start >= normalized_end and start > 0:
            start -= 1
            normalized_start = len(unicodedata.normalize("NFC", text[:start]))
        while normalized_start >= normalized_end and end < len(text):
            end += 1
            normalized_end = len(unicodedata.normalize("NFC", text[:end]))
    if not 0 <= normalized_start < normalized_end <= normalized_length:
        raise ValueError("source evidence span cannot be represented after normalization")
    return normalized_start, normalized_end


def _tokenize_with_offsets(tokenizer: Any, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if not isinstance(encoded, Mapping) or "input_ids" not in encoded or "offset_mapping" not in encoded:
        raise TypeError("native tokenizer must return input_ids and offset_mapping")
    ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    if ids and isinstance(ids[0], list):
        if len(ids) != 1:
            raise ValueError("window tokenizer must encode exactly one source at a time")
        ids, offsets = ids[0], offsets[0]
    ids = [int(item) for item in ids]
    parsed_offsets: list[tuple[int, int]] = []
    if len(ids) != len(offsets):
        raise ValueError("token IDs and native offset mapping have different lengths")
    for pair in offsets:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("tokenizer offset mapping must contain start/end pairs")
        start, end = pair
        if (isinstance(start, bool) or not isinstance(start, int)
                or isinstance(end, bool) or not isinstance(end, int)
                or start < 0 or end < start or end > len(text)):
            raise ValueError("tokenizer returned an invalid character offset")
        parsed_offsets.append((start, end))
    return ids, parsed_offsets


def build_training_windows(
    text: str,
    evidence_spans: Iterable[dict[str, Any]],
    *,
    tokenizer: Any,
    record_id: str,
    revision: str,
    content_sha256: str,
    tokenizer_sha256: str,
    sequence_length: int,
    normalization: str = "NFC",
    exposure_ordinal: int = 0,
    minimum_context_tokens: int | None = None,
) -> list[TrainingWindow]:
    """Create deterministic windows whose target tokens overlap retrieval evidence.

    Evidence offsets address the original source text. Tokenization is performed
    on the declared normalized text with the actual model tokenizer. Input context
    before an evidence span is unsupervised; token positions selected as targets
    must overlap a normalized evidence span.
    """
    if not isinstance(text, str):
        raise TypeError("training-window source must be decoded text")
    for name, value in (("content_sha256", content_sha256), ("tokenizer_sha256", tokenizer_sha256)):
        if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
            raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    if isinstance(sequence_length, bool) or not isinstance(sequence_length, int) or sequence_length < 2:
        raise ValueError("sequence_length must be an integer of at least two")
    if isinstance(exposure_ordinal, bool) or not isinstance(exposure_ordinal, int) or exposure_ordinal < 0:
        raise ValueError("exposure_ordinal must be a nonnegative integer")
    if minimum_context_tokens is None:
        minimum_context_tokens = min(128, max(1, sequence_length // 4))
    if (isinstance(minimum_context_tokens, bool) or not isinstance(minimum_context_tokens, int)
            or not 1 <= minimum_context_tokens < sequence_length):
        raise ValueError("minimum_context_tokens must be in [1, sequence_length)")
    normalized = _normalize_source(text, normalization)
    ids, offsets = _tokenize_with_offsets(tokenizer, normalized)
    spans: list[tuple[int, int, str, int, int, int, int]] = []
    span_id_offsets: dict[str, tuple[int, int]] = {}
    for index, span in enumerate(evidence_spans):
        if not isinstance(span, dict):
            raise ValueError("each evidence span must be an object")
        start = span.get("source_char_start", span.get("start"))
        end = span.get("source_char_end", span.get("end"))
        span_id = span.get("span_id", f"span-{index:04d}")
        if not isinstance(span_id, str) or not span_id:
            raise ValueError("evidence span_id must be a nonempty string")
        norm_start, norm_end = _map_raw_span(
            start, end, text=text, normalization=normalization,
            normalized_length=len(normalized),
        )
        previous_offsets = span_id_offsets.get(span_id)
        raw_offsets = (start, end)
        if previous_offsets is not None:
            if previous_offsets != raw_offsets:
                raise ValueError(f"evidence span ID {span_id!r} is bound to conflicting source offsets")
            continue
        span_id_offsets[span_id] = raw_offsets
        token_indices = [
            token_index for token_index, (char_start, char_end) in enumerate(offsets)
            if char_end > char_start and char_start < norm_end and char_end > norm_start
        ]
        if not token_indices:
            raise ValueError(f"evidence span {span_id} maps to no native tokenizer tokens")
        spans.append((min(token_indices), max(token_indices) + 1, span_id,
                      norm_start, norm_end, start, end))
    if not spans:
        raise ValueError("at least one evidence span is required to build a training window")

    # Merge overlapping/token-adjacent spans while retaining each evidence ID.
    spans.sort(key=lambda item: (item[0], item[1], item[2]))
    merged: list[
        tuple[int, int, list[str], int, int, int, int, list[tuple[str, int, int, int, int, int, int]]]
    ] = []
    for token_start, token_end, span_id, char_start, char_end, raw_start, raw_end in spans:
        if merged and token_start <= merged[-1][1]:
            previous = merged[-1]
            merged[-1] = (previous[0], max(previous[1], token_end),
                          [*previous[2], span_id], min(previous[3], char_start),
                          max(previous[4], char_end), min(previous[5], raw_start),
                          max(previous[6], raw_end),
                          [*previous[7], (span_id, raw_start, raw_end, char_start, char_end,
                                          token_start, token_end)])
        else:
            merged.append((token_start, token_end, [span_id], char_start, char_end,
                           raw_start, raw_end, [(span_id, raw_start, raw_end, char_start, char_end,
                                                 token_start, token_end)]))

    bos_id = getattr(tokenizer, "bos_token_id", None)
    max_target = sequence_length - minimum_context_tokens
    windows: list[TrainingWindow] = []
    for target_start, target_end, _span_ids, _char_start, _char_end, _raw_start, _raw_end, evidence_rows in merged:
        cursor = target_start
        while cursor < target_end:
            target_stop = min(target_end, cursor + max_target)
            window_evidence = [row for row in evidence_rows if row[5] < target_stop and row[6] > cursor]
            if not window_evidence:
                raise RuntimeError("training window has no overlapping retrieval evidence span")
            window_span_ids = sorted({row[0] for row in window_evidence})
            window_raw_start = min(row[1] for row in window_evidence)
            window_raw_end = max(row[2] for row in window_evidence)
            window_norm_start = min(row[3] for row in window_evidence)
            window_norm_end = max(row[4] for row in window_evidence)
            window_evidence_rows = sorted({(row[0], row[1], row[2]) for row in window_evidence})
            target_size = target_stop - cursor
            left_context = min(cursor, sequence_length - target_size)
            context_start = cursor - left_context
            context_ids = ids[context_start:target_stop]
            local_target_start = cursor - context_start
            has_bos = context_start == 0 and local_target_start == 0 and bos_id is not None
            if has_bos:
                input_ids = [int(bos_id), *context_ids]
                local_target_start += 1
            else:
                input_ids = context_ids
            if local_target_start == 0:
                # Without BOS, the first input token has no causal predecessor and
                # cannot be a supervised next-token target. Do not silently drop it.
                raise ValueError("evidence token has no causal context or BOS token")
            target_mask = [False] * len(input_ids)
            actual_target_start = local_target_start
            actual_target_end = min(len(input_ids), local_target_start + target_size)
            for position in range(actual_target_start, actual_target_end):
                target_mask[position] = True
            if not any(target_mask):
                raise RuntimeError("window compiler produced no supervised evidence tokens")
            identity = {
                "record_id": record_id, "revision": revision,
                "content_sha256": content_sha256, "tokenizer_sha256": tokenizer_sha256,
                "normalization": normalization,
                "source_char_span": [window_raw_start, window_raw_end],
                "token_range": [cursor, target_stop], "context_start": context_start,
                "evidence_span_ids": window_span_ids,
                "evidence_spans": [list(item) for item in window_evidence_rows],
                "sequence_length": sequence_length,
                "minimum_context_tokens": minimum_context_tokens,
                "exposure_ordinal": exposure_ordinal,
            }
            window_id = hashlib.sha256(_canonical(identity)).hexdigest()
            windows.append(TrainingWindow(
                window_id=window_id,
                record_id=record_id,
                revision=revision,
                content_sha256=content_sha256,
                tokenizer_sha256=tokenizer_sha256,
                normalization=normalization,
                source_char_start=window_raw_start,
                source_char_end=window_raw_end,
                normalized_char_start=window_norm_start,
                normalized_char_end=window_norm_end,
                token_start=cursor,
                token_end=target_stop,
                context_token_start=context_start,
                target_token_start=cursor,
                input_ids=tuple(input_ids),
                target_mask=tuple(target_mask),
                evidence_span_ids=tuple(window_span_ids),
                evidence_spans=tuple(window_evidence_rows),
                target_count=sum(target_mask),
                context_length=len(input_ids) - sum(target_mask),
                sequence_length=sequence_length,
                exposure_ordinal=exposure_ordinal,
            ))
            cursor = target_stop
    return windows
