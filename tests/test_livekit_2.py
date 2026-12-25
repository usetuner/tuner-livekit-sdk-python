"""TunerPlugin on a real livekit-agents 2.0 session (text only, fake LLM)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from livekit import agents

if not hasattr(agents, "VoiceSession"):
    pytest.skip("needs livekit-agents 2.0", allow_module_level=True)

from livekit.agents import Agent, RunContext, TokenUsage, VoiceSession, llm
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS

import tuner.plugin as plugin_module
from tuner.plugin import TunerPlugin


def text(content: str) -> llm.ChatChunk:
    return llm.ChatChunk(
        id="r", delta=llm.ChoiceDelta(role="assistant", content=content)
    )


def tool_call(name: str, arguments: str) -> llm.ChatChunk:
    call = llm.FunctionToolCall(name=name, arguments=arguments, call_id="call_1")
    return llm.ChatChunk(
        id="r", delta=llm.ChoiceDelta(role="assistant", tool_calls=[call])
    )


def used(**tokens: int) -> llm.ChatChunk:
    return llm.ChatChunk(id="r", usage=TokenUsage(**tokens))


class FakeStream(llm.LLMStream):
    async def _run(self) -> None:
        for chunk in self._llm.replies.pop(0):
            self.send(chunk)


class FakeLLM(llm.LLM):
    model = "fake-llm"

    def __init__(self, *replies: list[llm.ChatChunk]) -> None:
        super().__init__()
        self.replies = list(replies)

    def chat(
        self, *, chat_ctx, tools=None, conn_options=DEFAULT_API_CONNECT_OPTIONS, **_
    ):
        return FakeStream(
            self, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options
        )


class _Room:
    name = "room"
    remote_participants: dict = {}

    def on(self, _event):
        return lambda fn: fn


def make_plugin(session: VoiceSession, **kwargs) -> TunerPlugin:
    ctx = SimpleNamespace(
        room=_Room(),
        job=SimpleNamespace(id="AJ_2"),
        add_shutdown_callback=lambda _cb: None,
    )
    return TunerPlugin(
        session,
        ctx,
        api_key="k",
        workspace_id=1,
        agent_id="a",
        call_type="web_call",
        forward_traces=False,
        **kwargs,
    )


async def end_call(session: VoiceSession, plugin: TunerPlugin) -> None:
    """In the order a job ends: the session closes, then the shutdown callbacks run."""
    await session.aclose()
    await plugin._on_shutdown("test")


@pytest.fixture
def sent(monkeypatch) -> list[dict]:
    payloads: list[dict] = []

    async def fake_submit(payload, _config):
        payloads.append(payload)

    monkeypatch.setattr(plugin_module, "submit_call", fake_submit)
    return payloads


async def test_a_call_with_a_tool_reaches_tuner_with_its_usage(sent):
    session = VoiceSession(
        llm=FakeLLM(
            [
                tool_call("price", '{"treatment": "cleaning"}'),
                used(input_tokens=100, output_tokens=10),
            ],
            [
                text("A cleaning costs 800 rupees."),
                used(input_tokens=130, output_tokens=12),
            ],
        )
    )
    plugin = make_plugin(
        session, cost_calculator=lambda u: u.llm_prompt_tokens + u.llm_completion_tokens
    )
    agent = Agent(instructions="You answer the phone at a dental clinic.")

    @agent.tool
    async def price(ctx: RunContext, treatment: str) -> str:
        """Look up a price."""
        return "800"

    await session.start(agent)
    await session.generate_reply(user_input="What does a cleaning cost?")
    await end_call(session, plugin)

    [payload] = sent
    assert [
        (s["role"], s.get("text") or s["tool"]["name"])
        for s in payload["transcript_with_tool_calls"]
    ] == [
        ("user", "What does a cleaning cost?"),
        ("agent_function", "price"),
        ("agent_result", "price"),
        ("agent", "A cleaning costs 800 rupees."),
    ]
    assert payload["general_meta_data_raw"]["usage_token"]["llm_token"] == 252
    assert payload["general_meta_data_raw"]["ai_models"] == {"llm_model": "fake-llm"}
    assert payload["call_cost"] == 252


async def test_a_call_is_sent_even_if_its_usage_cannot_be_read(
    sent, monkeypatch, caplog
):
    def broken(_self):
        raise RuntimeError("no usage")

    session = VoiceSession(llm=FakeLLM([text("Hello.")]))
    plugin = make_plugin(session)
    await session.start(Agent(instructions="You say hello."))
    await session.generate_reply(user_input="Hi")
    monkeypatch.setattr(VoiceSession, "usage", property(broken))
    await end_call(session, plugin)

    [payload] = sent
    assert payload["transcript"] == "user: Hi\nagent: Hello."
    assert payload["general_meta_data_raw"]["usage_token"]["llm_token"] == 0
    assert "Could not read session.usage" in caplog.text


async def test_from_session_returns_the_plugin_for_its_session():
    session = VoiceSession()
    plugin = make_plugin(session)

    assert TunerPlugin.from_session(session) is plugin
    assert TunerPlugin.from_session(VoiceSession()) is None
