"""Usage totals on livekit-agents 2.0.

2.0 removed ``UsageCollector`` and ``UsageSummary``, and the session's ``metrics_collected``
event that fed them. The session keeps the totals itself, in ``session.usage``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class UsageSummary:
    """Same fields as in livekit-agents 1.x, so a ``cost_calculator`` works on both."""

    llm_prompt_tokens: int = 0
    llm_prompt_cached_tokens: int = 0
    llm_input_audio_tokens: int = 0
    llm_input_cached_audio_tokens: int = 0
    llm_input_text_tokens: int = 0
    llm_input_cached_text_tokens: int = 0
    llm_input_image_tokens: int = 0
    llm_input_cached_image_tokens: int = 0
    llm_completion_tokens: int = 0
    llm_output_audio_tokens: int = 0
    llm_output_image_tokens: int = 0
    llm_output_text_tokens: int = 0
    tts_characters_count: int = 0
    tts_audio_duration: float = 0.0
    stt_audio_duration: float = 0.0
    stt_input_tokens: int = 0
    stt_output_tokens: int = 0
    stt_input_audio_tokens: int = 0

    @property
    def llm_input_tokens(self) -> int:
        return self.llm_prompt_tokens

    @property
    def llm_output_tokens(self) -> int:
        return self.llm_completion_tokens


class UsageCollector:
    """Stands in for the 1.x class. ``collect`` takes ``session.usage``, not one event."""

    def __init__(self) -> None:
        self._summary = UsageSummary()

    def collect(self, usage: Any) -> None:
        """Replace the totals with those of ``usage``, a snapshot of the whole session.

        2.0 reports ``None`` for a number the provider did not give; that counts as 0 here.
        """
        total = UsageSummary()
        for model in usage.models:
            tokens = model.tokens
            if model.type == "llm":  # realtime models included
                total.llm_prompt_tokens += tokens.input_tokens
                total.llm_prompt_cached_tokens += tokens.cache_read_tokens or 0
                total.llm_input_audio_tokens += tokens.input_audio_tokens or 0
                total.llm_input_cached_audio_tokens += tokens.cache_read_audio_tokens or 0
                total.llm_input_text_tokens += tokens.input_text_tokens or 0
                total.llm_input_cached_text_tokens += tokens.cache_read_text_tokens or 0
                total.llm_input_image_tokens += tokens.input_image_tokens or 0
                total.llm_input_cached_image_tokens += tokens.cache_read_image_tokens or 0
                total.llm_completion_tokens += tokens.output_tokens
                total.llm_output_audio_tokens += tokens.output_audio_tokens or 0
                total.llm_output_image_tokens += tokens.output_image_tokens or 0
                total.llm_output_text_tokens += tokens.output_text_tokens or 0
            elif model.type == "tts":
                total.tts_characters_count += model.characters_count or 0
                total.tts_audio_duration += model.audio_duration or 0.0
            elif model.type == "stt":
                total.stt_audio_duration += model.audio_duration or 0.0
                total.stt_input_tokens += tokens.input_tokens
                total.stt_output_tokens += tokens.output_tokens
                total.stt_input_audio_tokens += tokens.input_audio_tokens or 0
        self._summary = total

    def get_summary(self) -> UsageSummary:
        return self._summary
