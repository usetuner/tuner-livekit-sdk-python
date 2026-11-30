from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Awaitable, Callable

if TYPE_CHECKING:
    from livekit.agents.metrics import UsageSummary


logger = logging.getLogger("tuner")

_DEFAULT_BASE_URL = "https://api.usetuner.ai"
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def _env_bool(name: str, default: bool, invalid: bool) -> bool:
    """Parse a boolean env var; an unrecognised value logs a warning and yields ``invalid``."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    logger.warning("%s must be true or false; using %s", name, invalid)
    return invalid


@dataclass
class TunerConfig:
    """Configuration for the Tuner integration plugin."""

    api_key: str
    workspace_id: int
    agent_id: str
    base_url: str = _DEFAULT_BASE_URL
    call_type: str | None = None  # None = auto-detect from participant kind
    recording_url_resolver: Callable[[str, str], Awaitable[str | None]] | None = None
    cost_calculator: Callable[[UsageSummary], float] | None = None
    extra_metadata: dict | None = None
    sip_call_id: str | None = None
    agent_version: str | None = None
    recipient: str | None = None  # callee phone number or SIP URL; not auto-collected
    enabled: bool = True
    # Forward the session's OTel spans to Tuner so the call's Trace tab is populated.
    # No-ops unless the optional OTel packages are installed: pip install
    # 'tuner-livekit-sdk[traces]'
    forward_traces: bool = True
    timeout_seconds: float = 30.0
    max_retries: int = 3
    # Send chunk text and query from record_kb_retrieval. When False, only source_id/score.
    capture_kb_chunk_text: bool = True

    @classmethod
    def from_env(
        cls,
        api_key: str | None = None,
        workspace_id: int | None = None,
        agent_id: str | None = None,
        base_url: str | None = None,
        call_type: str | None = None,
        recording_url_resolver: Callable[[str, str], Awaitable[str | None]]
        | None = None,
        cost_calculator: Callable[[UsageSummary], float] | None = None,
        extra_metadata: dict | None = None,
        sip_call_id: str | None = None,
        agent_version: str | int | None = None,
        recipient: str | None = None,
        enabled: bool = True,
        forward_traces: bool = True,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        capture_kb_chunk_text: bool | None = None,
    ) -> "TunerConfig":
        """
        Build config from keyword arguments, falling back to environment variables.

        Required env vars (when not passed explicitly):
            TUNER_API_KEY        - Bearer token (tr_api_ prefixed)
            TUNER_WORKSPACE_ID   - Integer workspace ID
            TUNER_AGENT_ID       - Agent identifier from Agent Settings

        Optional env vars:
            TUNER_BASE_URL       - API base URL (default: https://api.usetuner.ai)
            AGENT_VERSION        - Version identifier attached to every call
            TUNER_CAPTURE_KB_CHUNK_TEXT - "false" to send KB retrievals without chunk text
                                   or query (default: true)

        Optional args:
            recipient            - Callee phone number or SIP URL (e.g. "+15551234567"
                                   or "sip:alice@example.com"). Not auto-collected;
                                   pass explicitly when known.
        """
        resolved_api_key = api_key or os.environ.get("TUNER_API_KEY", "")
        if not resolved_api_key:
            raise ValueError(
                "TUNER_API_KEY is required. "
                "Set the TUNER_API_KEY env var or pass api_key= to TunerPlugin."
            )

        if workspace_id is None:
            ws_str = os.environ.get("TUNER_WORKSPACE_ID", "")
            if not ws_str:
                raise ValueError(
                    "TUNER_WORKSPACE_ID is required. "
                    "Set the TUNER_WORKSPACE_ID env var or pass workspace_id= to TunerPlugin."
                )
            try:
                workspace_id = int(ws_str)
            except ValueError:
                raise ValueError(
                    f"TUNER_WORKSPACE_ID must be an integer, got '{ws_str}'. "
                    "Set the TUNER_WORKSPACE_ID env var or pass workspace_id= to TunerPlugin."
                ) from None

        resolved_agent_id = agent_id or os.environ.get("TUNER_AGENT_ID", "")
        if not resolved_agent_id:
            raise ValueError(
                "TUNER_AGENT_ID is required. "
                "Set the TUNER_AGENT_ID env var or pass agent_id= to TunerPlugin."
            )

        resolved_base_url = base_url or os.environ.get(
            "TUNER_BASE_URL", _DEFAULT_BASE_URL
        )
        resolved_agent_version = (
            str(agent_version)
            if agent_version is not None
            else os.environ.get("AGENT_VERSION")
        )

        resolved_capture_kb_chunk_text = (
            capture_kb_chunk_text
            if capture_kb_chunk_text is not None
            else _env_bool("TUNER_CAPTURE_KB_CHUNK_TEXT", True, invalid=False)
        )

        return cls(
            api_key=resolved_api_key,
            workspace_id=workspace_id,
            agent_id=resolved_agent_id,
            base_url=resolved_base_url,
            call_type=call_type,
            recording_url_resolver=recording_url_resolver,
            cost_calculator=cost_calculator,
            extra_metadata=extra_metadata,
            sip_call_id=sip_call_id,
            agent_version=resolved_agent_version,
            recipient=recipient,
            enabled=enabled,
            forward_traces=forward_traces,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            capture_kb_chunk_text=resolved_capture_kb_chunk_text,
        )
