"""Usage totals on livekit-agents 2.0, read from ``session.usage``."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

from tuner._usage import UsageCollector, UsageSummary
from tuner.collector import HAS_METRICS_EVENT


class Tokens:
    """Like 2.0's TokenUsage: a number the provider did not report is None."""

    input_tokens = output_tokens = 0

    def __init__(self, **reported: int) -> None:
        self.__dict__.update(reported)

    def __getattr__(self, _name: str) -> None:
        return None


def model(kind: str, tokens: Tokens | None = None, **fields) -> SimpleNamespace:
    return SimpleNamespace(type=kind, tokens=tokens or Tokens(), **fields)


def summary(*models: SimpleNamespace) -> UsageSummary:
    collector = UsageCollector()
    collector.collect(SimpleNamespace(models=models))
    return collector.get_summary()


def test_adds_up_the_models_of_each_kind():
    total = summary(
        model("llm", Tokens(input_tokens=100, output_tokens=10, cache_read_tokens=40)),
        model("llm", Tokens(input_tokens=5, output_tokens=1, cache_read_tokens=2)),
        model("tts", characters_count=30, audio_duration=1.5),
        model("tts", characters_count=12, audio_duration=0.5),
        model("stt", Tokens(input_tokens=7, output_tokens=3), audio_duration=20.0),
        model("eot"),
        model("interruption"),
    )

    assert (total.llm_prompt_tokens, total.llm_input_tokens) == (105, 105)
    assert (total.llm_completion_tokens, total.llm_output_tokens) == (11, 11)
    assert total.llm_prompt_cached_tokens == 42
    assert total.tts_characters_count == 42
    assert total.tts_audio_duration == 2.0
    assert total.stt_audio_duration == 20.0
    assert (total.stt_input_tokens, total.stt_output_tokens) == (7, 3)


def test_keeps_the_token_breakdown_of_a_realtime_model():
    total = summary(
        model(
            "llm",
            Tokens(
                input_tokens=60,
                output_tokens=30,
                input_audio_tokens=50,
                input_text_tokens=9,
                input_image_tokens=1,
                output_audio_tokens=24,
                output_text_tokens=6,
                cache_read_tokens=20,
                cache_read_audio_tokens=18,
                cache_read_text_tokens=2,
            ),
        )
    )

    assert total.llm_input_audio_tokens == 50
    assert total.llm_input_text_tokens == 9
    assert total.llm_input_image_tokens == 1
    assert total.llm_output_audio_tokens == 24
    assert total.llm_output_text_tokens == 6
    assert total.llm_input_cached_audio_tokens == 18
    assert total.llm_input_cached_text_tokens == 2


def test_counts_a_number_that_was_not_reported_as_zero():
    total = summary(
        model("llm", Tokens(input_tokens=10, output_tokens=2)),
        model("tts", characters_count=None, audio_duration=None),
        model("stt", audio_duration=None),
    )

    assert total == UsageSummary(llm_prompt_tokens=10, llm_completion_tokens=2)


def test_a_later_snapshot_replaces_the_earlier_one():
    collector = UsageCollector()
    for n in (10, 25):
        usage = model("llm", Tokens(input_tokens=n, output_tokens=n))
        collector.collect(SimpleNamespace(models=(usage,)))

    assert collector.get_summary().llm_prompt_tokens == 25


@pytest.mark.skipif(not HAS_METRICS_EVENT, reason="livekit-agents 1.x only")
def test_a_cost_calculator_finds_every_field_it_had_on_livekit_1():
    from livekit.agents.metrics import UsageSummary as LiveKitUsageSummary

    ours = {f.name for f in dataclasses.fields(UsageSummary)}
    assert {f.name for f in dataclasses.fields(LiveKitUsageSummary)} <= ours
    assert {n for n in dir(LiveKitUsageSummary) if not n.startswith("_")} <= set(
        dir(UsageSummary)
    )
