"""The session class under one name: livekit-agents 2.0 renamed AgentSession to VoiceSession."""

try:
    from livekit.agents import AgentSession
except ImportError:
    from livekit.agents import VoiceSession as AgentSession

__all__ = ["AgentSession"]
