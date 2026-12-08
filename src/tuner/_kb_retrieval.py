"""KB retrievals recorded by the customer: validation, turn linking and transcript placement.

Pure functions with no I/O. Log messages carry ids only, never chunk text or queries.
"""

from __future__ import annotations

import logging
import math
import numbers
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Any, TypedDict
from uuid import UUID

logger = logging.getLogger("tuner.mapper")


class _KbChunkOptional(TypedDict, total=False):
    source_id: str | int | UUID
    score: float


class KbChunk(_KbChunkOptional):
    """One retrieved chunk for ``TunerPlugin.record_kb_retrieval``.

    ``text`` is required; ``source_id`` and ``score`` are optional.
    """

    text: str


# livekit-agents creates the preemptive user message when the final transcript arrives and
# new_message at end of turn, so they differ by up to the max endpointing delay (default
# 3.0 s). The window is that delay plus a margin, and never less than this default.
PREEMPTIVE_MATCH_WINDOW_S = 5.0
_MATCH_WINDOW_MARGIN_S = 2.0

# Caps keep the shutdown POST bounded; past them data is dropped or cut, with one warning
# per kind per session.
MAX_CHUNKS_PER_RETRIEVAL = 20
MAX_CHUNK_TEXT_CHARS = 8000
MAX_QUERY_CHARS = 2000
MAX_RETRIEVALS_PER_SESSION = 500


class InvalidKbRetrievalError(ValueError):
    """Raised for unusable record_kb_retrieval input. Messages never include input values."""


@dataclass(frozen=True)
class KbRetrieval:
    user_turn_id: str
    user_text: str | None
    user_created_at: float | None
    recorded_at: float
    chunks: tuple[dict[str, Any], ...]
    query: str | None = None
    chunk_text_omitted: bool = False

    def __repr__(self) -> str:  # keep chunk text and queries out of logs and tracebacks
        return f"KbRetrieval(user_turn_id={self.user_turn_id!r}, chunks={len(self.chunks)})"


def _finite_float(value: Any) -> float | None:
    """``value`` as a finite float if it is a real number (numpy scalars included), else None."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _normalize_source_id(value: Any) -> str | int | None:
    if isinstance(value, str):
        return value
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, UUID):
        return str(value)
    return None


def _drop_field(turn_id: str, index: int, field: str) -> None:
    logger.warning(
        "record_kb_retrieval: user turn %s chunk %d: dropped invalid '%s'",
        turn_id,
        index,
        field,
    )


def warn_once(warned: set[str], kind: str, msg: str, *args: Any) -> None:
    """Log ``msg`` only the first time ``kind`` is seen in ``warned``."""
    if kind not in warned:
        warned.add(kind)
        logger.warning(msg + " (logged once per session)", *args)


def _cap_text(turn_id: str, index: int, text: str, warned: set[str]) -> str:
    if len(text) <= MAX_CHUNK_TEXT_CHARS:
        return text
    warn_once(
        warned,
        "chunk_text",
        "record_kb_retrieval: user turn %s chunk %d: text cut from %d to %d chars",
        turn_id,
        index,
        len(text),
        MAX_CHUNK_TEXT_CHARS,
    )
    return text[:MAX_CHUNK_TEXT_CHARS]


def _normalize_chunk(
    turn_id: str, index: int, chunk: Any, capture_text: bool, warned: set[str]
) -> dict[str, Any]:
    if isinstance(chunk, str):
        return (
            {"text": _cap_text(turn_id, index, chunk, warned)} if capture_text else {}
        )
    if not isinstance(chunk, Mapping):
        raise InvalidKbRetrievalError(f"chunk {index} must be a str or a dict")
    text = chunk.get("text")
    if not isinstance(text, str):
        raise InvalidKbRetrievalError(f"chunk {index} needs a str 'text'")
    out: dict[str, Any] = (
        {"text": _cap_text(turn_id, index, text, warned)} if capture_text else {}
    )
    # An invalid optional field drops only that field, never the chunk.
    raw_source_id = chunk.get("source_id")
    if raw_source_id is not None:
        source_id = _normalize_source_id(raw_source_id)
        if source_id is None:
            _drop_field(turn_id, index, "source_id")
        else:
            out["source_id"] = source_id
    raw_score = chunk.get("score")
    if raw_score is not None:
        score = _finite_float(raw_score)
        if score is None:
            _drop_field(turn_id, index, "score")
        else:
            out["score"] = score
    return out


def build_kb_retrieval(
    new_message: Any,
    chunks: Any,
    query: Any,
    *,
    capture_text: bool,
    recorded_at: float,
    warned: set[str] | None = None,
) -> KbRetrieval:
    """Copy what the customer passed into a KbRetrieval. Reads ``new_message`` only.

    ``warned`` holds the cap kinds already logged this session.
    """
    if warned is None:
        warned = set()
    turn_id = getattr(new_message, "id", None)
    if not isinstance(turn_id, str) or not turn_id:
        raise InvalidKbRetrievalError("new_message has no id")
    if isinstance(chunks, (str, bytes)) or not isinstance(chunks, Sequence):
        raise InvalidKbRetrievalError("chunks must be a list")
    if query is not None and not isinstance(query, str):
        logger.warning(
            "record_kb_retrieval: user turn %s: dropped invalid 'query'", turn_id
        )
        query = None
    if len(chunks) > MAX_CHUNKS_PER_RETRIEVAL:
        warn_once(
            warned,
            "chunks",
            "record_kb_retrieval: user turn %s: kept %d of %d chunks",
            turn_id,
            MAX_CHUNKS_PER_RETRIEVAL,
            len(chunks),
        )
        chunks = chunks[:MAX_CHUNKS_PER_RETRIEVAL]
    if capture_text and query is not None and len(query) > MAX_QUERY_CHARS:
        warn_once(
            warned,
            "query",
            "record_kb_retrieval: user turn %s: query cut from %d to %d chars",
            turn_id,
            len(query),
            MAX_QUERY_CHARS,
        )
        query = query[:MAX_QUERY_CHARS]

    user_text = getattr(new_message, "text_content", None)
    created_at = _finite_float(getattr(new_message, "created_at", None))
    return KbRetrieval(
        user_turn_id=turn_id,
        user_text=user_text if isinstance(user_text, str) else None,
        user_created_at=created_at,
        recorded_at=recorded_at,
        chunks=tuple(
            _normalize_chunk(turn_id, i, c, capture_text, warned)
            for i, c in enumerate(chunks)
        ),
        query=query if capture_text else None,  # the query is user text too
        chunk_text_omitted=not capture_text,
    )


def preemptive_match_window_s(session: Any) -> float:
    """Fallback match window for ``session``, read from its public ``options``.

    Session-level max endpointing delay plus a margin, never less than
    PREEMPTIVE_MATCH_WINDOW_S; that default when the option cannot be read.
    """
    try:
        options = session.options
        endpointing = getattr(options, "endpointing", None)  # livekit-agents >= 1.5
        if isinstance(endpointing, Mapping):
            max_delay = endpointing.get("max_delay")
        else:
            max_delay = getattr(options, "max_endpointing_delay", None)
    except Exception:
        return PREEMPTIVE_MATCH_WINDOW_S
    delay = _finite_float(max_delay)
    if delay is None:
        return PREEMPTIVE_MATCH_WINDOW_S
    return max(PREEMPTIVE_MATCH_WINDOW_S, delay + _MATCH_WINDOW_MARGIN_S)


def resolve_user_turn_id(
    retrieval: KbRetrieval,
    user_messages: Sequence[Any],
    claimed_ids: AbstractSet[str] = frozenset(),
    window_s: float = PREEMPTIVE_MATCH_WINDOW_S,
) -> str | None:
    """Id of the history user message this retrieval belongs to, or None.

    With preemptive generation, history can keep a copy of the user message with a
    different id but identical text. Fall back to that copy only when exactly one
    unclaimed message has the same text within ``window_s``.
    """
    if any(m.id == retrieval.user_turn_id for m in user_messages):
        return retrieval.user_turn_id
    if not retrieval.user_text:
        return None
    at = (
        retrieval.user_created_at
        if retrieval.user_created_at is not None
        else retrieval.recorded_at
    )
    candidates = [
        m
        for m in user_messages
        if m.text_content == retrieval.user_text
        and m.id not in claimed_ids
        and m.created_at is not None
        and abs(m.created_at - at) <= window_s
    ]
    return candidates[0].id if len(candidates) == 1 else None


def _to_segment(
    retrieval: KbRetrieval, user_turn_id: str, session_start_ts: float
) -> dict[str, Any]:
    seg: dict[str, Any] = {
        "role": "kb_retrieval",
        "user_turn_id": user_turn_id,
        "start_ms": max(0, int((retrieval.recorded_at - session_start_ts) * 1000)),
    }
    if retrieval.query is not None:
        seg["query"] = retrieval.query
    seg["chunks"] = [dict(c) for c in retrieval.chunks]
    if retrieval.chunk_text_omitted:
        seg["chunk_text_omitted"] = True
    return seg


def insert_kb_retrievals(
    segments: list[dict],
    retrievals: Sequence[KbRetrieval],
    user_messages: Sequence[Any],
    session_start_ts: float,
    match_window_s: float = PREEMPTIVE_MATCH_WINDOW_S,
) -> list[dict]:
    """Place each retrieval right after its user turn, in recorded order.

    The turn link decides placement; timestamps never move a retrieval to another turn.
    Unlinked retrievals go at the end with their original id (the backend flags them).
    """
    history_ids = {m.id for m in user_messages}
    claimed = {r.user_turn_id for r in retrievals if r.user_turn_id in history_ids}
    by_turn: dict[str, list[dict]] = {}
    unlinked: list[dict] = []
    for r in retrievals:
        turn_id = resolve_user_turn_id(r, user_messages, claimed, match_window_s)
        if turn_id is None:
            unlinked.append(_to_segment(r, r.user_turn_id, session_start_ts))
        else:
            claimed.add(turn_id)  # a fallback match must not be reused by a later one
            by_turn.setdefault(turn_id, []).append(
                _to_segment(r, turn_id, session_start_ts)
            )
    if unlinked:
        logger.warning(
            "%d kb_retrieval(s) match no single user message in history "
            "(user turn ids: %s); sending them unlinked. Likely causes: a realtime "
            "model whose history transcript differs from the STT message; a turn that "
            "got no reply after on_user_turn_completed (StopResponse, scheduling "
            "paused, or a non-interruptible speech playing); or, with preemptive "
            "generation, no single same-text message within %.1fs",
            len(unlinked),
            ", ".join(seg["user_turn_id"] for seg in unlinked),
            match_window_s,
        )

    out: list[dict] = []
    for seg in segments:
        out.append(seg)
        if seg.get("role") == "user":
            out.extend(by_turn.pop(str(seg.get("id")), []))
    # User turn in history but not mapped (e.g. skipped).
    for leftover in by_turn.values():
        out.extend(leftover)
    out.extend(unlinked)
    return out
