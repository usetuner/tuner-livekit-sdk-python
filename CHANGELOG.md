# Changelog

All notable changes to `tuner-livekit-sdk` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Support for livekit-agents 2.0, tested with 2.0.0b3. `from tuner import TunerPlugin` failed there with an `ImportError`, because 2.0 removed `UsageCollector` and `UsageSummary`. Usage now comes from `session.usage`, and a `cost_calculator` gets the same fields as on 1.x. Traces are not forwarded on 2.0 yet.

## [0.2.0] - 2026-12-08

**Requires a Tuner backend that supports `kb_retrieval` segments.** Until then the backend rejects the whole call with a 422, so do not call `record_kb_retrieval` before that.

### Added

- `TunerPlugin.record_kb_retrieval(new_message, chunks, *, query=None)` records the KB chunks retrieved for a user turn. Each is sent as a `kb_retrieval` transcript segment right after its user turn, linked by `user_turn_id`, so Tuner's evals can use KB content as a source.
- `TunerPlugin.from_session(session)` returns the plugin created for an `AgentSession`, or `None`, so an `Agent` can call `TunerPlugin.from_session(self.session)` without being given the plugin.
- `KbChunk`, a `TypedDict` for the chunk dicts (`text`, optional `source_id` and `score`), exported from `tuner`.
- `capture_kb_chunk_text` option (env `TUNER_CAPTURE_KB_CHUNK_TEXT`, default on). When off, retrievals are sent with `chunk_text_omitted: true` and only `source_id` and `score`: no chunk text and no `query`.
- `user` transcript segments carry the item ID as a top-level `id` (it stays in `metadata.id` too).

## [0.1.13] - 2026-11-06

### Fixed

- `tuner.__version__` now reads the installed package version, so it always matches `pip show tuner-livekit-sdk` (releases 0.1.1 to 0.1.11 reported `0.1.0`).

## [0.1.12] - 2026-10-19

### Added

- `tuner.telephony`: `extract_sip(payload, provider=) -> SipInfo` and `forward_to_sip(info, sip_uri=) -> Forward` in your existing carrier webhook carry Tuner's `X-Correlation-Id` onto the call into LiveKit (Twilio: `Forward.twiml` / `sip_uri`; Telnyx: `Forward.transfer` / `custom_headers`), so simulations behind a carrier still link. Built-in providers: `twilio`, `telnyx`; others plug in via `register_provider`.
- `TunerPlugin.attach_sip(info, sip_call_id=, sip_headers=, recipient=)` overrides the SIP data captured from the participant.

## [0.1.11] - 2026-10-14

### Added

- Forward Tuner's `X-Correlation-Id` SIP header (participant attribute `sip.h.x-correlation-id`) as `sip_headers`, so Tuner can link LiveKit calls to their simulation. Requires the inbound trunk's `include_headers` to be `SIP_X_HEADERS` or `SIP_ALL_HEADERS`.

### Changed

- SIP participant identifiers are also captured from `participant_attributes_changed`, so values LiveKit sets after the participant joins are kept even if the caller leaves before shutdown.
- The first non-empty SIP phone number, `sip_call_id` and correlation id win; a later SIP participant no longer overwrites or clears them.

### Removed

- The `sip-correlation-id` key in `general_meta_data_raw`. It duplicated `sip_call_id_full`.

## [0.1.10] - 2026-08-19

### Added

- **OpenTelemetry trace forwarding to Tuner** — LiveKit Agents' own spans are exported to Tuner and shown as a trace tree on the call details page. Enabled by default; pass `forward_traces=False` to `TunerPlugin` to turn it off. Every span is tagged with the call id so the trace correlates to the call without any wiring on your side.
- `traces` optional extra (`pip install tuner-livekit-sdk[traces]`) for the OpenTelemetry SDK and OTLP HTTP exporter. Not a hard dependency: without it, trace forwarding is a no-op and nothing else changes.

## [0.1.9] - 2026-07-20

### Added

- `eou_delay` field in transcript segment metadata — time (ms) between the end of user speech and the decision to end their turn, read from LiveKit Agents' `end_of_turn_delay` metric.

## [0.1.8] - 2026-07-14

### Changed

- Bumped `tuner-langchain` minimum version to `0.1.1` (republish of 0.1.8).

## [0.1.7] - 2026-06-05

### Added

- Optional `recipient` field for the callee's phone number or SIP URL (#15).

### Changed

- Moved `_ToolMessageFilter` into the LiveKit SDK layer; applied automatically in `wrap_graph()` (#16).

## [0.1.6] - 2026-06-04

### Added

- Support for the `tuner-langchain` package — `wrap_graph()` / `wrap_chain()` for LangGraph/LangChain observability (#13).

## [0.1.5] - 2026-05-08

### Added

- SIP simulation correlation via `sip_call_id`, matching Tuner simulation calls to the production SIP trunk (#11).

## [0.1.4] - 2026-04-20

### Fixed

- User segments missing `started_speaking_at` / `stopped_speaking_at` timestamps (#10).

## [0.1.3] - 2026-03-31

### Added

- Disconnection reason tracking (`disconnection_reason` on the call payload) (#9).

## [0.1.2] - 2026-03-18

### Changed

- Documentation updates, including cost calculator usage (#7).

## [0.1.1] - 2026-03-16

### Added

- Call metadata support and expanded README documentation (#4).

## [0.1.0] - 2026-03-09

### Added

- Initial release: automatic ingestion of LiveKit Agents session data (transcript, tool calls, usage summary, call metadata) into the Tuner observability API.
