import pytest

pytest.importorskip("opentelemetry.sdk.trace")

from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402

from trajectory_replay import ToolCall  # noqa: E402
from trajectory_replay import langfuse_export as lf  # noqa: E402


def _provider():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


def test_trace_has_root_and_one_tool_span_per_call_in_order() -> None:
    provider, exporter = _provider()
    calls = [
        ToolCall("fetch", {"url": "https://shop.example/item"}, result="PRICE: 12.50", call_id="c1"),
        ToolCall("write", {"key": "price", "value": "12.50"}, result="ok"),
    ]
    lf.export_trajectory(calls, provider, trace_name="price-run")
    spans = exporter.get_finished_spans()
    root = [s for s in spans if s.name == "price-run"]
    tools = [s for s in spans if s.name != "price-run"]
    assert len(root) == 1
    assert [s.name for s in tools] == ["fetch", "write"]
    assert all(s.parent is not None and s.parent.span_id == root[0].context.span_id for s in tools)
    assert root[0].attributes[lf.TRACE_NAME] == "price-run"


def test_tool_span_attributes_match_the_recorded_call() -> None:
    provider, exporter = _provider()
    call = ToolCall("fetch", {"url": "https://shop.example/item"}, result="PRICE: 12.50", call_id="c1")
    lf.export_trajectory([call], provider)
    span = [s for s in exporter.get_finished_spans() if s.name == "fetch"][0]
    attrs = dict(span.attributes)
    assert attrs[lf.OBSERVATION_TYPE] == "tool"
    assert attrs[lf.OBSERVATION_INPUT] == '{"url": "https://shop.example/item"}'
    assert attrs[lf.OBSERVATION_OUTPUT] == "PRICE: 12.50"
    assert attrs[lf.TRAJECTORY_STEP] == 0
    assert attrs[lf.CALL_ID] == "c1"
    assert lf.OBSERVATION_LEVEL not in attrs


def test_failed_call_is_marked_as_an_error_with_its_text() -> None:
    provider, exporter = _provider()
    call = ToolCall("fetch", {"url": "https://missing.example/item"},
                    result="unknown url: https://missing.example/item", error="unknown url")
    lf.export_trajectory([call], provider)
    span = [s for s in exporter.get_finished_spans() if s.name == "fetch"][0]
    assert span.attributes[lf.OBSERVATION_LEVEL] == "ERROR"
    assert span.attributes[lf.OBSERVATION_STATUS_MESSAGE] == "unknown url"


def test_attribute_names_match_the_langfuse_sdk() -> None:
    attributes = pytest.importorskip("langfuse._client.attributes")
    names = attributes.LangfuseOtelSpanAttributes
    assert lf.TRACE_NAME == names.TRACE_NAME
    assert lf.OBSERVATION_TYPE == names.OBSERVATION_TYPE
    assert lf.OBSERVATION_INPUT == names.OBSERVATION_INPUT
    assert lf.OBSERVATION_OUTPUT == names.OBSERVATION_OUTPUT
    assert lf.OBSERVATION_LEVEL == names.OBSERVATION_LEVEL
    assert lf.OBSERVATION_STATUS_MESSAGE == names.OBSERVATION_STATUS_MESSAGE


def test_export_inside_another_span_starts_a_separate_trace() -> None:
    provider, exporter = _provider()
    outer = provider.get_tracer("app").start_span("request")
    from opentelemetry import trace

    with trace.use_span(outer, end_on_exit=True):
        lf.export_trajectory([ToolCall("fetch", {"url": "u"}, result="r")], provider, trace_name="run")
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert spans["run"].context.trace_id != spans["request"].context.trace_id
    assert spans["fetch"].context.trace_id == spans["run"].context.trace_id
    assert spans["fetch"].parent.span_id == spans["run"].context.span_id
