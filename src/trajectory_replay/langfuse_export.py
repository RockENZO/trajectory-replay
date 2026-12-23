"""Export a recorded cassette as OpenTelemetry spans in Langfuse's attribute format.

Each recorded tool call becomes a child span of one trace, typed ``tool`` so Langfuse shows it as
a tool observation. Nothing here sends data. The caller supplies a tracer provider. Use an
in-memory exporter to test, or a Langfuse OTLP exporter to upload once an account is authorized.

Requires the ``langfuse`` extra (OpenTelemetry SDK). The core package does not import this module.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from .cassette import ToolCall

# Attribute names from Langfuse's OpenTelemetry mapping (langfuse._client.attributes).
TRACE_NAME = "langfuse.trace.name"
OBSERVATION_TYPE = "langfuse.observation.type"
OBSERVATION_INPUT = "langfuse.observation.input"
OBSERVATION_OUTPUT = "langfuse.observation.output"
OBSERVATION_LEVEL = "langfuse.observation.level"
OBSERVATION_STATUS_MESSAGE = "langfuse.observation.status_message"

TOOL_TYPE = "tool"
TRAJECTORY_STEP = "trajectory.step"
CALL_ID = "trajectory.call_id"


def call_attributes(index: int, call: ToolCall) -> dict[str, Any]:
    """Span attributes for one recorded call. ``index`` is its position in the trajectory."""
    attributes: dict[str, Any] = {
        OBSERVATION_TYPE: TOOL_TYPE,
        OBSERVATION_INPUT: json.dumps(call.arguments, sort_keys=True, allow_nan=False),
        TRAJECTORY_STEP: index,
    }
    if call.call_id is not None:
        attributes[CALL_ID] = call.call_id
    if call.error is not None:
        attributes[OBSERVATION_LEVEL] = "ERROR"
        attributes[OBSERVATION_STATUS_MESSAGE] = call.error
    if call.result is not None:
        attributes[OBSERVATION_OUTPUT] = call.result
    return attributes


def export_trajectory(calls: Iterable[ToolCall], tracer_provider: Any, *, trace_name: str = "trajectory") -> None:
    """Write one trace for the trajectory: a root span, then one tool span per call, in order.

    The spans end immediately, so the call's timing is not recorded. Only the order, arguments,
    result and error are exported.
    """
    from opentelemetry.context import Context

    tracer = tracer_provider.get_tracer("trajectory_replay")
    with tracer.start_as_current_span(trace_name, context=Context(), attributes={TRACE_NAME: trace_name}):
        for index, call in enumerate(calls):
            with tracer.start_as_current_span(call.name, attributes=call_attributes(index, call)):
                pass
