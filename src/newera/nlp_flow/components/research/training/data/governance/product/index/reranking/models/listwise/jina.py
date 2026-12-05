"""Pinned noncommercial Jina v3.5 evaluation on mandatory ROCm."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

from ......runtime.gpu import require_model_on_rocm_cuda0, require_rocm_cuda0
from ......runtime.training_snapshot import artifact_sha256

MODEL_REVISION = "e8a93f33f0b22108f8c2364f8484ce3422552fbc"
MODEL_TREE_SHA256 = "6bc47799c268e9bfada16ef5e17a9d5940293c543ee48e0ba0454d592058ad21"
MAX_CONTEXT = 2048
MAX_DOCUMENT_TOKENS = 384
MAX_QUERY_TOKENS = 256


@dataclass(frozen=True)
class EvidenceWindow:
    text: str
    start: int
    end: int
    tokens: int
    windowed: bool


def select_window(text: str, offsets: list[tuple[int, int]], tokens: list[int],
                  query_tokens: frozenset[int], budget: int) -> EvidenceWindow:
    """Keep the bounded contiguous part with the highest query term coverage."""
    if not tokens or len(tokens) != len(offsets) or budget < 1:
        raise ValueError("listwise evidence requires nonempty text and aligned token offsets")
    if len(tokens) <= budget:
        return EvidenceWindow(text, 0, len(text), len(tokens), False)
    last = len(tokens) - budget
    starts = list(range(0, last, max(1, budget // 2))) + [last]
    start = max(starts, key=lambda index: len(query_tokens.intersection(tokens[index:index + budget])))
    lo, hi = offsets[start][0], offsets[start + budget - 1][1]
    if not 0 <= lo < hi <= len(text):
        raise ValueError("listwise evidence window escapes its source")
    return EvidenceWindow(text[lo:hi], lo, hi, budget, True)


class LocalListwiseJina:
    """Reuse official prompt and readout, with exact token bounds and GPU pooling."""

    def __init__(self, model_path: Path, *, device: str = "cuda:0"):
        import torch
        from transformers import AutoTokenizer

        self._torch = torch
        self.device = require_rocm_cuda0(torch, device)
        if artifact_sha256(model_path) != MODEL_TREE_SHA256:
            raise PermissionError("Jina requires the exact local model, tokenizer and implementation tree")
        name = f"_newera_jina35_{MODEL_REVISION}"
        module = sys.modules.get(name)
        if module is None:
            source = model_path / "modeling.py"
            module = ModuleType(name)
            module.__file__ = str(source)
            sys.modules[name] = module
            try:
                exec(compile(source.read_bytes(), str(source), "exec"), vars(module))
            except BaseException:
                del sys.modules[name]
                raise
        self._module = module
        self.model = module.JinaForRanking.from_pretrained(
            model_path, local_files_only=True, use_safetensors=True,
            dtype=torch.bfloat16, attn_implementation="sdpa",
        ).to(self.device).eval()
        require_model_on_rocm_cuda0(torch, self.model, name="Jina listwise")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False,
        )
        self._special = set(self.tokenizer.all_special_tokens) | set(self.model.special_tokens.values())
        if (self.model.config.layer_types[-1] != "full_attention"
                or self.model.config.sliding_window != 1024
                or self.tokenizer.convert_tokens_to_ids(self.model.special_tokens["doc_embed_token"])
                != self.model.doc_embed_token_id
                or self.tokenizer.convert_tokens_to_ids(self.model.special_tokens["query_embed_token"])
                != self.model.query_embed_token_id):
            raise ValueError("listwise checkpoint does not match its readout and attention contract")
        if artifact_sha256(model_path) != MODEL_TREE_SHA256:
            raise PermissionError("listwise model changed during initialization")

    def sanitize(self, text: str) -> str:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("listwise ranking requires nonempty text")
        for token in sorted(self._special, key=lambda value: (-len(value), value)):
            text = text.replace(token, "")
        if not text.strip():
            raise ValueError("ranking markers cannot be the entire query or evidence")
        return text

    def pack(self, query: str, documents: list[str]) -> tuple[list[list[int]], list[EvidenceWindow]]:
        if not 1 <= len(documents) <= 100:
            raise ValueError("listwise groups require between 1 and 100 admitted evidence records")
        query = self.sanitize(query)
        query_ids = self.tokenizer(query, add_special_tokens=False)["input_ids"]
        if len(query_ids) > MAX_QUERY_TOKENS:
            raise ValueError("listwise query exceeds its context allowance")
        sanitized = [self.sanitize(document) for document in documents]
        encoded = self.tokenizer(sanitized, return_offsets_mapping=True, add_special_tokens=False,
                                 truncation=False, verbose=False)
        query_token_set = frozenset(query_ids)
        windows = [
            select_window(text, offsets, tokens, query_token_set, MAX_DOCUMENT_TOKENS)
            for text, offsets, tokens in zip(sanitized, encoded["offset_mapping"], encoded["input_ids"], strict=True)
        ]
        batches = []
        offset = 0
        while offset < len(windows):
            estimated = 240 + 2 * len(query_ids)
            end = offset
            while end < len(windows) and estimated + windows[end].tokens + 26 <= MAX_CONTEXT:
                estimated += windows[end].tokens + 26
                end += 1
            if end == offset:
                raise ValueError("single listwise record exceeds the prompt budget")
            while end > offset:
                prompt = self._module.format_docs_prompts_func(
                    query, [window.text for window in windows[offset:end]],
                    special_tokens=self.model.special_tokens,
                )
                ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
                if len(ids) <= MAX_CONTEXT:
                    break
                end -= 1
            if end == offset:
                raise ValueError("no evidence fits the exact listwise prompt budget")
            if (ids.count(self.model.doc_embed_token_id) != end - offset
                    or ids.count(self.model.query_embed_token_id) != 1):
                raise PermissionError("listwise evidence attempted to alter a model readout marker")
            batches.append(ids)
            offset = end
        return batches, windows

    def rank(self, query: str, documents: list[str]) -> tuple[list[float], dict[str, Any]]:
        """Score all candidates with one weighted query representation across prompt blocks."""
        torch = self._torch
        require_model_on_rocm_cuda0(torch, self.model, name="Jina listwise")
        batches, windows = self.pack(query, documents)
        query_vectors, doc_vectors, weights = [], [], []
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        with torch.inference_mode():
            for batch in batches:
                ids = torch.tensor([batch], device=self.device)
                hidden = self.model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
                docs = self.model.projector(hidden[ids[0] == self.model.doc_embed_token_id]).float()
                query_vector = self.model.projector(hidden[ids[0] == self.model.query_embed_token_id]).float()[0]
                if docs.device != self.device or query_vector.device != self.device:
                    raise RuntimeError("listwise readout left mandatory ROCm")
                scores = torch.nn.functional.cosine_similarity(docs, query_vector, dim=-1)
                weights.append((1.0 + scores.max()).clamp_min(1e-6) / 2.0)
                query_vectors.append(query_vector)
                doc_vectors.append(docs)
            query_weights = torch.stack(weights)
            combined = (torch.stack(query_vectors) * query_weights[:, None]).sum(dim=0) / query_weights.sum()
            all_scores = torch.nn.functional.cosine_similarity(torch.cat(doc_vectors), combined, dim=-1)
        end.record()
        end.synchronize()
        gpu_ms = start.elapsed_time(end)
        if (len(all_scores) != len(documents) or not bool(torch.isfinite(all_scores).all().item())
                or all_scores.device != self.device or gpu_ms <= 0):
            raise RuntimeError("listwise ranking did not score all admitted records on ROCm")
        return all_scores.tolist(), {
            "gpu_ms": gpu_ms, "blocks": len(batches), "max_prompt_tokens": max(map(len, batches)),
            "total_prompt_tokens": sum(map(len, batches)), "windowed_evidence": sum(row.windowed for row in windows),
            "ordered_window_sha256": sha256(json.dumps(
                [[row.start, row.end, sha256(row.text.encode()).hexdigest()] for row in windows],
                separators=(",", ":"),
            ).encode()).hexdigest(),
        }
