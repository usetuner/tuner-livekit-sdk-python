from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from ._kb_retrieval import (
    PREEMPTIVE_MATCH_WINDOW_S,
    insert_kb_retrievals,
    preemptive_match_window_s,
)

if TYPE_CHECKING:
    from livekit.agents import AgentSession

    from .collector import SessionState
    from .config import TunerConfig
    from ._kb_retrieval import KbRetrieval

try:
    from tuner_langchain import TunerAccumulator
    from tuner_langchain.segment_builder import segments_from_invocation
except ImportError:
    TunerAccumulator = None  # type: ignore[assignment]

logger = logging.getLogger("tuner.mapper")


def _seconds_to_milliseconds(value: Any) -> int | None:
    if value is None:
        return None

    try:
        return int(value * 1000)
    except (TypeError, ValueError):
        logger.debug("Could not convert metric value %r to milliseconds", value)
        return None


def map_history_to_segments(
    items: list[Any],
    session_start_ts: float = 0.0,
    lg_acc: "TunerAccumulator | None" = None,
    kb_retrievals: "Sequence[KbRetrieval] | None" = None,
    kb_match_window_s: float = PREEMPTIVE_MATCH_WINDOW_S,
) -> list[dict]:
    """
    Map LiveKit ChatContext items to Tuner PublicTranscriptSegment dicts.

    Args:
        items:            List of ChatContext items (ChatMessage, FunctionCall, etc.).
        session_start_ts: Session start time (epoch seconds). Used to compute
                          start_ms/end_ms relative to session start.
        lg_acc:           Optional TunerAccumulator. When provided, LangGraph
                          node transitions and tool calls are merged into the
                          timeline. FunctionCall / FunctionCallOutput items from
                          ChatContext are skipped — LangGraph already produced them
                          with richer timing data.
        kb_retrievals:    Retrievals recorded with TunerPlugin.record_kb_retrieval.
                          Each is placed right after its user turn.
        kb_match_window_s: Preemptive-copy match window for kb_retrievals, in seconds.

    Roles produced:
      - user          → ChatMessage(role="user")
      - agent         → ChatMessage(role="assistant")
      - agent_function → FunctionCall (merged with FunctionCallOutput)
      - node_transition → LangGraph node transition (only when lg_acc provided)
      - kb_retrieval   → recorded KB retrieval (only when kb_retrievals provided)
    """
    from livekit.agents.llm.chat_context import (
        ChatMessage,
        FunctionCall,
        FunctionCallOutput,
    )

    logger.debug("map_history_to_segments called with %d items", len(items))
    for idx, item in enumerate(items):
        logger.debug("  Item %d: %s - %s", idx, type(item).__name__, item)

    segments: list[dict] = []

    for i, item in enumerate(items):
        role = None
        if isinstance(item, ChatMessage):
            if item.role not in ("user", "assistant"):
                continue  # Skip system / developer instruction messages

            role = "user" if item.role == "user" else "agent"
            text = item.text_content or ""

            started = item.metrics.get("started_speaking_at")
            # started_speaking_at may be absent when the user speaks mid-agent-turn
            # (e.g. during preemptive generation); fall back to created_at which is always set
            if started is None:
                started = item.created_at or session_start_ts
            stopped = item.metrics.get("stopped_speaking_at", started)
            seg: dict = {
                "role": role,
                "text": text,
                "start_ms": max(0, int((started - session_start_ts) * 1000)),
                "end_ms": max(0, int((stopped - session_start_ts) * 1000)),
                "metadata": {
                    "id": item.id,
                    "interrupted": item.interrupted,
                    "llm_node_ttft": _seconds_to_milliseconds(
                        item.metrics.get("llm_node_ttft")
                    ),
                    "tts_node_ttfb": _seconds_to_milliseconds(
                        item.metrics.get("tts_node_ttfb")
                    ),
                    "stt_node_ttfb": _seconds_to_milliseconds(
                        item.metrics.get("transcription_delay")
                    ),
                    "eou_delay": _seconds_to_milliseconds(
                        item.metrics.get("end_of_turn_delay")
                    ),
                    "e2e_latency": _seconds_to_milliseconds(
                        item.metrics.get("e2e_latency")
                    ),
                    "transcript_confidence": item.transcript_confidence,
                },
            }
            if role == "user":
                seg["id"] = item.id
            segments.append(seg)

        elif isinstance(item, (FunctionCall, FunctionCallOutput)):
            # When LangGraph is active skip — LangGraph produced these with
            # real timing from the callback handler.
            if lg_acc is not None:
                continue

            tool_payload: dict[str, Any] = {
                "name": item.name,
                "request_id": item.call_id,
            }

            if isinstance(item, FunctionCall):
                role = "agent_function"
                try:
                    params = json.loads(item.arguments)
                except (json.JSONDecodeError, TypeError):
                    params = item.arguments  # Pass raw string if not valid JSON
                tool_payload["params"] = params
            elif isinstance(item, FunctionCallOutput):
                role = "agent_result"
                tool_payload["is_error"] = item.is_error
                if item.is_error:
                    tool_payload["error"] = item.output
                else:
                    tool_payload["result"] = {"value": item.output}

            segments.append(
                {
                    "role": role,
                    "start_ms": max(
                        0, int((item.created_at - session_start_ts) * 1000)
                    ),
                    "tool": tool_payload,
                }
            )

    #  Merge LangGraph segments and sort ──────────────
    if lg_acc is not None:
        session_start_ns = int(session_start_ts * 1_000_000_000)
        for inv in lg_acc.get_invocations():
            segments.extend(segments_from_invocation(inv, session_start_ns))
        segments.sort(key=lambda s: s.get("start_ms", 0))

    # After the sort: placement follows the turn link, not timestamps.
    if kb_retrievals:
        try:
            user_messages = [
                i for i in items if isinstance(i, ChatMessage) and i.role == "user"
            ]
            segments = insert_kb_retrievals(
                segments,
                kb_retrievals,
                user_messages,
                session_start_ts,
                kb_match_window_s,
            )
        except Exception as exc:
            # KB segments are optional; never lose the rest of the call over them.
            logger.warning(
                "Failed to add %d kb_retrieval segment(s) (%s); sending the call without them",
                len(kb_retrievals),
                type(exc).__name__,
            )
            logger.debug("kb_retrieval insertion error", exc_info=True)

    return segments


def build_plain_transcript(items: list[Any]) -> str:
    """Build a plain-text diarized transcript from conversation history."""
    from livekit.agents.llm.chat_context import ChatMessage

    lines: list[str] = []
    for item in items:
        if isinstance(item, ChatMessage) and item.role in ("user", "assistant"):
            speaker = "user" if item.role == "user" else "agent"
            text = item.text_content or ""
            if text:
                lines.append(f"{speaker}: {text}")

    return "\n".join(lines)


def _model_name(component: Any) -> str | None:
    # Handles None or components without a .model attribute
    return getattr(component, "model", None)


def to_create_call_request(
    session: "AgentSession",
    state: "SessionState",
    history_items: list[Any],
    config: "TunerConfig",
    ctx: Any,
    lg_acc: "TunerAccumulator | None" = None,
    kb_retrievals: "Sequence[KbRetrieval] | None" = None,
) -> dict:
    """
    Build the Tuner CreateCallRequest payload from session state and history.

    Args:
        state:         Finalized SessionState from the collector.
        history_items: List of ChatContext items (session.history.items).
        config:        TunerConfig instance.
        ctx:           LiveKit JobContext.
        lg_acc:        Optional TunerAccumulator for LangGraph instrumentation.
        kb_retrievals: Optional KB retrievals recorded during the session.

    Returns:
        Dict ready to POST to the Tuner API.

    Notes:
        ``config.recipient`` — callee phone number (e.g. ``"+15551234567"``) or SIP URL
        (e.g. ``"sip:alice@example.com"``). Not auto-collected; included in the payload
        only when the caller passes it explicitly to ``TunerPlugin``.
    """
    from livekit import rtc

    # --- Required fields ---
    call_id = str(ctx.job.id)

    # Determine call_type: explicit config > SIP detection > fallback
    if config.call_type:
        call_type = config.call_type
    elif state.is_sip:
        call_type = "phone_call"
    else:
        # Final fallback: inspect current room participants
        call_type = "web_call"
        try:
            for participant in ctx.room.remote_participants.values():
                if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
                    call_type = "phone_call"
                    break
        except Exception:
            logger.debug("Could not inspect room participants for call_type detection")

    end_ts = state.end_timestamp or time.time()

    segments = map_history_to_segments(
        history_items,
        session_start_ts=state.start_timestamp,
        lg_acc=lg_acc,
        kb_retrievals=kb_retrievals,
        kb_match_window_s=preemptive_match_window_s(session),
    )
    plain_transcript = build_plain_transcript(history_items)

    # --- Usage summary for metadata ---
    usage = state.get_usage_summary()
    usage_dict = {
        "llm_token": usage.llm_prompt_tokens
        + usage.llm_completion_tokens
        + usage.llm_prompt_cached_tokens,
        "tts_characters_count": usage.tts_characters_count,
        "stt_duration_seconds": usage.stt_audio_duration,
    }

    ai_models = {
        k: v
        for k, v in {
            "stt_model": _model_name(getattr(session, "stt", None)),
            "llm_model": _model_name(getattr(session, "llm", None)),
            "tts_model": _model_name(getattr(session, "tts", None)),
        }.items()
        if v is not None
    }

    general_meta: dict = {
        "livekit_job_id": str(ctx.job.id),
        "livekit_room_name": ctx.room.name,
        "usage_token": usage_dict,
        "ai_models": ai_models,
    }
    if config.extra_metadata:
        general_meta.update(config.extra_metadata)

    payload: dict = {
        "call_id": call_id,
        "call_type": call_type,
        "transcript_with_tool_calls": segments,
        "start_timestamp": int(state.start_timestamp),
        "end_timestamp": int(end_ts),
        "duration_ms": state.duration_ms,
        "call_status": state.call_status,
        "general_meta_data_raw": general_meta,
    }

    # Optional fields — omit when empty/None to keep payload clean
    if config.cost_calculator is not None:
        try:
            payload["call_cost"] = config.cost_calculator(usage)
        except Exception:
            logger.warning("cost_calculator function raised an error", exc_info=True)

    if plain_transcript:
        payload["transcript"] = plain_transcript

    if state.caller_phone_number:
        payload["caller_phone_number"] = state.caller_phone_number

    if config.recipient:
        payload["recipient"] = config.recipient

    resolved_sip_call_id = config.sip_call_id or state.sip_call_id
    if resolved_sip_call_id:
        general_meta.setdefault("sip_call_id_full", resolved_sip_call_id)
        payload["sip_call_id"] = resolved_sip_call_id

    sip_headers = dict(state.sip_headers)
    if state.correlation_id and not any(
        k.lower() == "x-correlation-id" for k in sip_headers
    ):
        sip_headers["X-Correlation-Id"] = state.correlation_id
    if sip_headers:
        payload["sip_headers"] = sip_headers

    if state.shutdown_reason:
        payload["disconnection_reason"] = state.shutdown_reason

    payload["call_successful"] = state.close_error is None

    if config.agent_version is not None:
        payload["agent_version"] = config.agent_version

    return payload
