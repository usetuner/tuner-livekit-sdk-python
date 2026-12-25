from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
import weakref
from typing import TYPE_CHECKING, Any, Callable

from .client import submit_call
from .collector import HAS_METRICS_EVENT, DisconnectReason, SessionState
from .config import TunerConfig
from ._kb_retrieval import (
    MAX_RETRIEVALS_PER_SESSION,
    InvalidKbRetrievalError,
    KbChunk,
    KbRetrieval,
    build_kb_retrieval,
    warn_once,
)
from .tracing import setup_call_tracing
from .mapper import to_create_call_request

if TYPE_CHECKING:
    from livekit.agents import AgentSession, JobContext
    from collections.abc import Sequence

    from livekit.agents.llm import ChatMessage

    from .collector import UsageSummary
    from .telephony import SipInfo
    from tuner_langchain import CaptureConfig

logger = logging.getLogger("tuner")

try:
    from tuner_langchain import TunerAccumulator
    from tuner_langchain.graph_wrapper import wrap_chain as _lg_wrap_chain
    from tuner_langchain.graph_wrapper import wrap_graph as _lg_wrap_graph
    from ._langchain_stream_filter import _ToolMessageFilter
    _LANGCHAIN_AVAILABLE = True
except ImportError:
    logger.warning(
        "tuner_langchain not installed; LangGraph/LangChain support disabled"
    )
    _LANGCHAIN_AVAILABLE = False


_RECORDING_URL_PLACEHOLDER = "pending"

# Weak both ways: the plugin holds its session, so a strong value would keep the key alive.
_PLUGINS_BY_SESSION: weakref.WeakKeyDictionary[Any, weakref.ref[TunerPlugin]] = (
    weakref.WeakKeyDictionary()
)


async def _default_recording_url_resolver(room_name: str, job_id: str) -> str:
    """
    Default resolver used when no recording_url_resolver is provided.

    Returns a placeholder value so the Tuner API call succeeds.
    Replace this by passing recording_url_resolver= to TunerPlugin with logic
    that returns the real publicly accessible recording URL for your setup.

    Example (Egress → S3):
        async def my_resolver(room_name: str, job_id: str) -> str:
            return f"https://my-bucket.s3.amazonaws.com/recordings/{job_id}.ogg"

        TunerPlugin(session, ctx, recording_url_resolver=my_resolver)
    """
    logger.warning(
        "No recording_url_resolver provided; submitting recording_url='%s'. "
        "Pass recording_url_resolver= to TunerPlugin to supply the real URL.",
        _RECORDING_URL_PLACEHOLDER,
    )
    return _RECORDING_URL_PLACEHOLDER


def _message_id(message: Any) -> str | None:
    try:
        value = getattr(message, "id", None)
    except Exception:
        return None
    return value if isinstance(value, str) else None


class TunerPlugin:
    """
    Automatically ingests LiveKit agent session data into the Tuner observability API.

    Usage (2 lines):
        from livekit_agents_tuner import TunerPlugin

        # After creating AgentSession, before session.start():
        TunerPlugin(session, ctx)

    Configuration via env vars:
        TUNER_API_KEY        Bearer token (tr_api_ prefixed)
        TUNER_WORKSPACE_ID   Integer workspace ID
        TUNER_AGENT_ID       Agent remote identifier from Tuner Agent Settings

    Optional env vars:
        TUNER_BASE_URL       API base URL (default: https://api.usetuner.ai)
        AGENT_VERSION        Version identifier attached to every call

    Advanced usage:
        TunerPlugin(
            session, ctx,
            api_key="tr_api_...",
            workspace_id=123,
            agent_id="my-agent",
            call_type="phone_call",          # override auto-detection
            recording_url_resolver=my_fn,    # async (room, job_id) -> str | None
            cost_calculator=my_cost_fn,      # (UsageSummary) -> float (cost in cents)
            sip_call_id=sip_id,              # optional override; auto-captured from sip.callIDFull
            recipient="+15551234567",        # callee phone number or SIP URL (optional)
            extra_metadata={"env": "prod"},
            capture_kb_chunk_text=False,     # send KB retrievals without chunk text or query
            max_retries=3,
            timeout_seconds=30,
        )
    """

    def __init__(
        self,
        session: "AgentSession",
        ctx: "JobContext",
        *,
        api_key: str | None = None,
        workspace_id: int | None = None,
        agent_id: str | None = None,
        base_url: str | None = None,
        call_type: str | None = None,
        recording_url_resolver: Callable | None = None,
        cost_calculator: Callable[[UsageSummary], float] | None = None,
        sip_call_id: str | None = None,
        recipient: str | None = None,
        extra_metadata: dict | None = None,
        agent_version: str | int | None = None,
        enabled: bool = True,
        forward_traces: bool = True,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        capture_kb_chunk_text: bool | None = None,
    ) -> None:
        self._session = session
        self._ctx = ctx
        self._state = SessionState()
        self._config: TunerConfig | None = None
        self._lg_accumulator: TunerAccumulator | None = None
        self._kb_retrievals: list[KbRetrieval] = []
        self._kb_warned: set[str] = set()

        self._register_for_session(session)

        if not enabled:
            logger.debug("TunerPlugin is disabled; no data will be sent to Tuner")
            return

        try:
            self._config = TunerConfig.from_env(
                api_key=api_key,
                workspace_id=workspace_id,
                agent_id=agent_id,
                base_url=base_url,
                call_type=call_type,
                recording_url_resolver=recording_url_resolver,
                cost_calculator=cost_calculator,
                sip_call_id=sip_call_id,
                recipient=recipient,
                extra_metadata=extra_metadata,
                agent_version=agent_version,
                enabled=enabled,
                forward_traces=forward_traces,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
                capture_kb_chunk_text=capture_kb_chunk_text,
            )
        except ValueError as exc:
            logger.error("TunerPlugin is misconfigured and will not send data: %s", exc)
            return

        self._setup_event_listeners()
        self._register_shutdown_hook()
        self._setup_trace_forwarding()
        logger.debug(
            "TunerPlugin initialized for workspace=%d agent=%s",
            self._config.workspace_id,
            self._config.agent_id,
        )

    @classmethod
    def from_session(cls, session: "AgentSession") -> TunerPlugin | None:
        """Return the TunerPlugin created for ``session``, or None if there is none.

        Use it where the plugin is not in scope, e.g. ``TunerPlugin.from_session(self.session)``
        inside an ``Agent``. If several plugins were
        created for one session, the latest one wins (with a warning). A disabled or
        misconfigured plugin is returned while you hold a reference to it, and its
        ``record_kb_retrieval`` does nothing. After shutdown the plugin is still
        returned; late calls are not sent.
        """
        try:
            ref = _PLUGINS_BY_SESSION.get(session)
        except TypeError:  # not hashable or not weak-referenceable
            return None
        return ref() if ref is not None else None

    def _register_for_session(self, session: "AgentSession") -> None:
        try:
            previous = _PLUGINS_BY_SESSION.get(session)
            if previous is not None and previous() is not None:
                logger.warning(
                    "A TunerPlugin already exists for this session; "
                    "TunerPlugin.from_session will return the new one"
                )
            _PLUGINS_BY_SESSION[session] = weakref.ref(self)
        except TypeError:  # not hashable or not weak-referenceable
            logger.debug("TunerPlugin.from_session is unavailable for this session")

    def _setup_trace_forwarding(self) -> None:
        """Send this session's OTel spans to Tuner, tagged with the call id (ENG-1233).

        Done here in the constructor because it has to happen before any span is emitted,
        and `ctx.job.id` — the same value reported to Tuner as the call id — is already
        available. Doing it later would miss the spans from the start of the call.
        """
        if self._config is None or not self._config.forward_traces:
            return

        setup_call_tracing(config=self._config, call_id=str(self._ctx.job.id))

    def _setup_event_listeners(self) -> None:
        from livekit import rtc

        state = self._state

        if HAS_METRICS_EVENT:

            @self._session.on("metrics_collected")
            def _on_metrics(ev) -> None:
                state.record_metrics(ev.metrics)

        @self._session.on("close")
        def _on_close(ev) -> None:
            state.record_close(ev.error)
            if ev.error is not None:
                state.set_shutdown_reason(DisconnectReason.ERROR)

        @self._ctx.room.on("participant_disconnected")
        def _on_participant_disconnected(participant) -> None:
            if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD:
                if (
                    participant.disconnect_reason
                    == rtc.DisconnectReason.CLIENT_INITIATED
                ):
                    state.set_shutdown_reason(DisconnectReason.USER_HANGUP)

        @self._ctx.room.on("participant_connected")
        def _on_participant(participant) -> None:
            if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
                self._capture_sip_participant(participant)

        # LiveKit can set SIP attributes after the participant joins; capture them
        # then, since the caller may have left the room before the shutdown backfill.
        @self._ctx.room.on("participant_attributes_changed")
        def _on_attributes_changed(_changed, participant) -> None:
            if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
                self._capture_sip_participant(participant)

    def attach_sip(
        self,
        info: "SipInfo | None" = None,
        *,
        sip_call_id: str | None = None,
        sip_headers: dict[str, str] | None = None,
        recipient: str | None = None,
    ) -> None:
        """Override the SIP data the plugin captures from the SIP participant.

        Not needed for calls that reach LiveKit over SIP with ``X-Correlation-Id``:
        the plugin reads it. Use it when your agent knows better, e.g. an outbound
        call's dialed ``recipient``. Explicit arguments win over ``info``; a carrier
        call ID and headers other than ``X-Correlation-Id`` in ``info`` are ignored.
        A malformed ``X-Correlation-Id`` is dropped.
        """
        from .telephony.correlation import valid_correlation_id

        if self._config is None:
            return
        headers = dict(sip_headers or {})
        # Only the correlation header from ``info``; other carrier headers can hold caller PII.
        if info is not None and not any(k.lower() == "x-correlation-id" for k in headers):
            headers["X-Correlation-Id"] = info.raw_correlation_id or ""
        for name, value in list(headers.items()):
            if name.lower() == "x-correlation-id":
                value = valid_correlation_id(value)
            if value:
                self._state.sip_headers[name] = value
            else:
                headers.pop(name)
        updates: dict[str, Any] = {}
        call_id = sip_call_id or (
            info.sip_call_id if info is not None and not info.is_fallback else None
        )
        if call_id:
            updates["sip_call_id"] = call_id
        recipient = recipient or (info.recipient if info is not None else None)
        if recipient:
            updates["recipient"] = recipient
        if updates:
            self._config = dataclasses.replace(self._config, **updates)

    def record_kb_retrieval(
        self,
        new_message: "ChatMessage",
        chunks: "Sequence[str | KbChunk]",
        *,
        query: str | None = None,
    ) -> None:
        """Record the KB chunks retrieved for a user turn, so Tuner's evals can see them.

        Call it from ``Agent.on_user_turn_completed`` with the ``new_message`` you got.
        Not for RAG inside a function tool: its call and output are already sent.
        ``chunks`` is a list of strings or of ``KbChunk`` dicts (``text`` and optional
        ``source_id`` and ``score``); ``[]`` means the retrieval ran and found nothing.
        It only copies its inputs: it never changes ``new_message`` or ``turn_ctx``,
        so the LLM input is unchanged. It never raises; bad input is logged and dropped.
        """
        if self._config is None:
            return
        if len(self._kb_retrievals) >= MAX_RETRIEVALS_PER_SESSION:
            warn_once(
                self._kb_warned,
                "retrievals",
                "record_kb_retrieval: dropped retrieval for user turn %s: "
                "session already has %d retrievals",
                _message_id(new_message),
                MAX_RETRIEVALS_PER_SESSION,
            )
            return
        try:
            self._kb_retrievals.append(
                build_kb_retrieval(
                    new_message,
                    chunks,
                    query,
                    capture_text=self._config.capture_kb_chunk_text,
                    recorded_at=time.time(),
                    warned=self._kb_warned,
                )
            )
        except Exception as exc:
            reason = (
                str(exc)
                if isinstance(exc, InvalidKbRetrievalError)
                else type(exc).__name__
            )
            logger.warning(
                "record_kb_retrieval: dropped retrieval for user turn %s: %s",
                _message_id(new_message),
                reason,
            )

    def _capture_sip_participant(self, participant) -> None:
        attributes = dict(getattr(participant, "attributes", {}) or {})
        phone = (
            attributes.get("sip.phoneNumber")
            or attributes.get("phoneNumber")
            or attributes.get("phone_number")
        )
        sip_call_id = attributes.get("sip.callIDFull")
        correlation_id = attributes.get("sip.h.x-correlation-id")
        self._state.record_sip_participant(phone, sip_call_id, correlation_id)

    def _backfill_sip_state_from_room(self) -> None:
        from livekit import rtc

        if self._state.sip_call_id:
            return
        for participant in self._ctx.room.remote_participants.values():
            if (
                getattr(participant, "kind", None)
                == rtc.ParticipantKind.PARTICIPANT_KIND_SIP
            ):
                self._capture_sip_participant(participant)
                break

    def wrap_graph(
        self,
        graph: Any,
        capture: "CaptureConfig | None" = None,
    ) -> Any:
        """
        Wrap a LangGraph graph for Tuner observability.

        Returns a drop-in replacement for ``graph``. Pass it directly to
        LLMAdapter — no other wiring needed:

            plugin = TunerPlugin(session, ctx)
            llm = langchain.LLMAdapter(
                plugin.wrap_graph(graph),
                stream_mode="messages",
            )

        Captures tool calls, node transitions, timing, and token attribution.
        Also filters ToolMessage chunks to prevent tool results reaching TTS.

        Requires tuner-langchain: pip install tuner-langchain
        """
        if not _LANGCHAIN_AVAILABLE:
            raise ImportError(
                "tuner-langchain is required for LangGraph support. "
                "Install it with: pip install tuner-langchain"
            )
        if self._lg_accumulator is None:
            self._lg_accumulator = TunerAccumulator(capture=capture)
        wrapped = _lg_wrap_graph(graph, accumulator=self._lg_accumulator)
        return _ToolMessageFilter(wrapped)

    def wrap_chain(
        self,
        chain: Any,
        capture: "CaptureConfig | None" = None,
    ) -> Any:
        """
        Wrap a plain LangChain runnable for Tuner observability.

        Returns a drop-in replacement for ``chain`` that captures chain steps
        and tool calls. Use this for non-graph LangChain pipelines.

        Requires tuner-langchain: pip install tuner-langchain
        """
        if not _LANGCHAIN_AVAILABLE:
            raise ImportError(
                "tuner-langchain is required for LangChain support. "
                "Install it with: pip install tuner-langchain"
            )
        if self._lg_accumulator is None:
            self._lg_accumulator = TunerAccumulator(capture=capture)
        return _lg_wrap_chain(chain, accumulator=self._lg_accumulator)

    def _record_session_usage(self) -> None:
        """Read the usage totals once, at the end: 2.0 has no session event for them."""
        try:
            self._state.record_metrics(self._session.usage)
        except Exception:
            logger.warning(
                "Could not read session.usage; sending the call without usage",
                exc_info=True,
            )

    def _register_shutdown_hook(self) -> None:
        self._ctx.add_shutdown_callback(self._on_shutdown)

    async def _on_shutdown(self, reason: str) -> None:
        if self._config is None:
            return

        self._state.finalize(reason)

        # Fallback — only sets if nothing else did (write-once)
        self._state.set_shutdown_reason(DisconnectReason.USER_HANGUP)

        # Resolve recording URL — always required by Tuner.
        # Falls back to _default_recording_url_resolver which returns a placeholder
        # if the developer has not provided their own resolver.
        resolver = (
            self._config.recording_url_resolver or _default_recording_url_resolver
        )
        try:
            recording_url = await resolver(self._ctx.room.name, str(self._ctx.job.id))
        except Exception:
            logger.warning(
                "recording_url_resolver raised an error; falling back to placeholder",
                exc_info=True,
            )
            recording_url = _RECORDING_URL_PLACEHOLDER

        if not recording_url:
            recording_url = _RECORDING_URL_PLACEHOLDER

        # Snapshot conversation history at shutdown
        history_items = list(self._session.history.items)
        if not HAS_METRICS_EVENT:
            self._record_session_usage()
        self._backfill_sip_state_from_room()

        # Build Tuner payload
        try:
            payload = to_create_call_request(
                self._session,
                self._state,
                history_items,
                self._config,
                self._ctx,
                lg_acc=self._lg_accumulator,
                kb_retrievals=list(self._kb_retrievals),
            )
        except Exception:
            logger.exception("Failed to build Tuner payload; skipping submission")
            return

        payload["recording_url"] = recording_url

        # Submit with timeout guard.
        # Budget = per-request timeout × attempts + cumulative backoff delays.
        # Backoff delays in client.py: 2^0 + 2^1 + ... + 2^(n-1) seconds, plus up to
        # 0.5 s jitter per retry, where n = max_retries.
        _max_jitter_s = 0.5
        backoff_budget = (
            sum(2.0**i for i in range(self._config.max_retries))
            + _max_jitter_s * self._config.max_retries
        )
        total_timeout = (
            self._config.timeout_seconds * (self._config.max_retries + 1)
            + backoff_budget
        )
        try:
            await asyncio.wait_for(
                submit_call(payload, self._config),
                timeout=total_timeout,
            )
        except asyncio.TimeoutError:
            logger.error(
                "Tuner submission timed out after %.1fs for call_id=%s",
                total_timeout,
                payload.get("call_id"),
            )
        except Exception:
            logger.exception("Tuner submission raised an unexpected error")
