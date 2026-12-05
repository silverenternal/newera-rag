"""Incremental, fail-closed stop detection for complete JSON answers/tool wrappers."""

from __future__ import annotations

import json
import re
from typing import Any


_TOOL_CALL = re.compile(r"^<tool_call>\s*(\{.*\})\s*</tool_call>$", re.DOTALL)
_JSON_FENCE = re.compile(r"^```json\s*(\{.*\})\s*```$", re.IGNORECASE | re.DOTALL)
_BOUNDARY_MARKERS = ("}", ">", "`")


def _is_complete_json_response(text: str) -> bool:
    candidate = text.strip()
    wrapped = _TOOL_CALL.fullmatch(candidate)
    if wrapped:
        candidate = wrapped.group(1).strip()
    else:
        fenced = _JSON_FENCE.fullmatch(candidate)
        if fenced:
            candidate = fenced.group(1).strip()
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError:
        return False
    return isinstance(value, dict)


class IncrementalCompleteJSONObjectStoppingCriteria:
    """Decode only newly generated tokens; parse the whole suffix at close markers."""

    def __init__(self, tokenizer: Any, prompt_token_count: int) -> None:
        if type(prompt_token_count) is not int or prompt_token_count < 0:
            raise ValueError("prompt_token_count must be a non-negative integer")
        self.tokenizer = tokenizer
        self.prompt_token_count = prompt_token_count
        self.decoded_token_count = 0
        self.generated_token_ids: list[int] = []
        self.generated_text = ""
        self.stopped = False

    def _to_cpu_ids(self, token_slice: Any) -> list[int]:
        if hasattr(token_slice, "detach"):
            token_slice = token_slice.detach().to("cpu")
        if hasattr(token_slice, "tolist"):
            token_slice = token_slice.tolist()
        return [int(token_id) for token_id in token_slice]

    def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
        del scores, kwargs
        if self.stopped:
            return True
        if len(input_ids) != 1:
            raise ValueError("incremental JSON stopping supports only the registered batch size of one")
        sequence = input_ids[0]
        sequence_length = len(sequence)
        generated_length = sequence_length - self.prompt_token_count
        if generated_length < 0:
            raise ValueError("input sequence is shorter than the registered prompt prefix")
        if generated_length <= self.decoded_token_count:
            return False

        start = self.prompt_token_count + self.decoded_token_count
        new_token_ids = self._to_cpu_ids(sequence[start:])
        if not new_token_ids:
            return False
        self.generated_token_ids.extend(new_token_ids)
        self.decoded_token_count += len(new_token_ids)
        fragment = self.tokenizer.decode(
            new_token_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        self.generated_text += fragment
        if not any(marker in fragment for marker in _BOUNDARY_MARKERS):
            return False

        complete_text = self.tokenizer.decode(
            self.generated_token_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        if _is_complete_json_response(complete_text):
            self.generated_text = complete_text
            self.stopped = True
            return True
        return False
