"""Rank original evidence by the best extractive span versus abstention on ROCm."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from .......runtime.gpu import require_model_on_rocm_cuda0, require_rocm_cuda0
from ...listwise.jina import select_window

MODEL_REVISION = "934656cdda79824eabf503ed56e15c01ddbdbe3f"
_FILES = {
    "config.json": "9be884b320235f5d251d7d75ff57462fb5844afb",
    "special_tokens_map.json": "e7b0375001f109a6b8873d756ad4f7bbb15fbaa5",
    "tokenizer_config.json": "773e3c672fcf3c2dd2f5801eb0f3410a36715ed3",
    "vocab.txt": "fb140275c155a9c7c5a3b3e0e77a9e839594a938",
}
_WEIGHTS_SHA256 = "240478c7251d5e55be35feb47177054b960259b9328af662ea3cee87ce9755a6"
_MAX_SEQUENCE = 320
_MAX_BATCH_TOKENS = 8192
_MAX_SPAN = 32


@dataclass(frozen=True)
class SpanEvidence:
    margin: float
    start: int
    end: int


def _verify_model(path: Path) -> None:
    from hashlib import sha1

    entries = {file.name for file in path.iterdir()}
    if (entries - {"README.md"}) != {*_FILES, "model.safetensors"}:
        raise PermissionError("extractive reader requires its pinned configuration, tokenizer and weights")
    for name, expected in _FILES.items():
        raw = (path / name).read_bytes()
        if sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != expected:
            raise PermissionError(f"extractive reader file differs from its published revision: {name}")
    with (path / "model.safetensors").open("rb") as weights:
        digest = sha256()
        for block in iter(lambda: weights.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != _WEIGHTS_SHA256:
        raise PermissionError("extractive reader requires the published safetensors weights")


def _best_spans(torch: Any, start: Any, end: Any, valid: Any) -> tuple[Any, Any, Any]:
    """Find the best legal span in a band from each beginning position."""
    positions = torch.arange(start.shape[1], device=start.device)
    span_ends = positions[:, None] + positions[:_MAX_SPAN]
    reachable = span_ends < len(positions)
    span_ends = span_ends.clamp_max(len(positions) - 1)
    legal = valid[:, :, None] & valid[:, span_ends] & reachable
    scores = (start[:, :, None] + end[:, span_ends]).masked_fill(~legal, -torch.inf)
    span_score, index = scores.flatten(1).max(dim=1)
    beginnings = index // span_ends.shape[1]
    endings = span_ends[beginnings, index % span_ends.shape[1]]
    return span_score - (start[:, 0] + end[:, 0]), beginnings, endings


class LocalAnswerSpanReader:
    """Use an immutable SQuAD2 MiniLM checkpoint to score source-backed spans."""

    def __init__(self, model_path: Path):
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        _verify_model(model_path)
        self._torch = torch
        self.device = require_rocm_cuda0(torch, "cuda:0")
        self._model = AutoModelForQuestionAnswering.from_pretrained(
            model_path, local_files_only=True, use_safetensors=True, trust_remote_code=False,
            dtype=torch.bfloat16, attn_implementation="sdpa",
        ).to(self.device).eval()
        require_model_on_rocm_cuda0(torch, self._model, name="extractive reader")
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False, use_fast=True,
        )
        if (self._model.config.model_type != "bert" or self._model.config.num_labels != 2
                or self._model.config.max_position_embeddings < _MAX_SEQUENCE
                or not self._tokenizer.is_fast or self._tokenizer.padding_side != "right"):
            raise ValueError("extractive reader does not match its BERT span contract")
        _verify_model(model_path)

    def score(self, query: str, documents: list[str]) -> tuple[list[SpanEvidence], float]:
        """Return one finite margin and one contiguous original span per admitted document."""
        torch = self._torch
        require_model_on_rocm_cuda0(torch, self._model, name="extractive reader")
        if not query.strip() or not 1 <= len(documents) <= 1500 or any(not text.strip() for text in documents):
            raise ValueError("extractive reading requires a query and nonempty admitted evidence")
        reserved = set(self._tokenizer.all_special_ids)
        unknown = self._tokenizer.unk_token_id
        query_ids = [unknown if token in reserved else token
                     for token in self._tokenizer(query, add_special_tokens=False)["input_ids"]]
        budget = _MAX_SEQUENCE - len(query_ids) - 3
        if budget < 64:
            raise ValueError("extractive query exceeds the supported sequence budget")
        query_tokens = frozenset(query_ids) - reserved
        encoded = self._tokenizer(documents, add_special_tokens=False, return_offsets_mapping=True,
                                  truncation=False, verbose=False)
        context_start = len(query_ids) + 2
        packed, offsets = [], []
        for text, ids, mapping in zip(documents, encoded["input_ids"], encoded["offset_mapping"], strict=True):
            window = select_window(text, mapping, ids, query_tokens, budget)
            retained = [(unknown if token in reserved else token, span) for token, span in zip(ids, mapping, strict=True)
                        if window.start <= span[0] < span[1] <= window.end]
            if not retained:
                raise ValueError("evidence has no extractable source span")
            context, original_positions = map(list, zip(*retained, strict=True))
            packed.append({
                "input_ids": self._tokenizer.build_inputs_with_special_tokens(query_ids, context),
                "token_type_ids": self._tokenizer.create_token_type_ids_from_sequences(query_ids, context),
            })
            offsets.append(original_positions)
        order = sorted(range(len(packed)), key=lambda index: len(packed[index]["input_ids"]))
        results: dict[int, SpanEvidence] = {}
        timings = []
        position = 0
        with torch.inference_mode():
            while position < len(order):
                stop = position
                while stop < min(position + 64, len(order)):
                    width = len(packed[order[stop]]["input_ids"])
                    if (stop - position + 1) * ((width + 7) // 8 * 8) > _MAX_BATCH_TOKENS:
                        break
                    stop += 1
                batch = order[position:stop]
                inputs = self._tokenizer.pad([packed[index] for index in batch], return_attention_mask=True,
                                             pad_to_multiple_of=8, return_tensors="pt").to(self.device)
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                logits = self._model(**inputs)
                tokens = torch.arange(inputs.input_ids.shape[1], device=self.device)[None, :]
                valid = (tokens >= context_start) & (tokens < inputs.attention_mask.sum(dim=1, keepdim=True) - 1)
                margins, beginnings, endings = _best_spans(torch, logits.start_logits.float(),
                                                           logits.end_logits.float(), valid)
                end.record()
                end.synchronize()
                timings.append(start.elapsed_time(end))
                if margins.device != self.device or not bool(torch.isfinite(margins).all()):
                    raise RuntimeError("extractive reader lost finite ROCm inference")
                for index, margin, lo, hi in zip(batch, margins.tolist(), beginnings.tolist(), endings.tolist(),
                                                 strict=True):
                    first, last = lo - context_start, hi - context_start
                    if not 0 <= first <= last < len(offsets[index]):
                        raise RuntimeError("extractive reader returned a span outside authorized evidence")
                    results[index] = SpanEvidence(margin, offsets[index][first][0], offsets[index][last][1])
                position = stop
        elapsed = sum(timings)
        if len(results) != len(documents) or elapsed <= 0:
            raise RuntimeError("extractive reader did not score every supplied record on ROCm")
        return [results[index] for index in range(len(documents))], elapsed
