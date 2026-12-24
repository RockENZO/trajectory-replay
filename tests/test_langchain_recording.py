import importlib.util
from pathlib import Path

import pytest

from trajectory_replay import Replayer, load, score, score_outputs

# Skip only when the optional langchain extra is not installed; CI installs it.
pytest.importorskip("langchain")

_SPEC = importlib.util.spec_from_file_location(
    "langchain_recording",
    Path(__file__).resolve().parents[1] / "examples" / "langchain_recording.py",
)
example = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(example)


def test_langchain_run_records_exact_calls_and_results(tmp_path: Path) -> None:
    out = tmp_path / "price.json"
    recorded = example.record(out)
    assert [(c.name, c.arguments) for c in recorded] == example.PLAN
    assert [c.result for c in recorded] == ["PRICE: 12.50", "12.50", "ok"]
    assert load(out) == recorded


def test_recorded_run_replays_exactly(tmp_path: Path) -> None:
    out = tmp_path / "price.json"
    live = example.record(out)
    replayer = Replayer(load(out))
    tools = replayer.tools()
    replayed = [example.ToolCall(name, dict(args), result=tools[name](**args)) for name, args in example.PLAN]
    replayer.assert_exhausted()
    assert score(replayed, live).exact
    assert score_outputs(replayed, live).exact == 3


def test_failed_tool_records_the_text_the_model_received(tmp_path: Path) -> None:
    from langchain_core.messages import ToolMessage

    out = tmp_path / "missing.json"
    plan = [("fetch", {"url": "https://missing.example/item"})]
    recorded = example.record(out, plan=plan)
    assert [(c.name, c.result) for c in recorded] == [("fetch", "unknown url: https://missing.example/item")]

    # The text in the recording is what the agent's ToolMessage carried back to the model.
    store: dict[str, str] = {}
    recorder = example.Recorder()
    agent = example.build_agent(store, plan, recorder)
    state = agent.invoke({"messages": [{"role": "user", "content": "get the price"}]},
                         config={"callbacks": [recorder]})
    tool_messages = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert [m.content for m in tool_messages] == [recorded[0].result]

    # Replay returns the same text rather than raising.
    replayer = Replayer(load(out))
    assert replayer.tools()["fetch"](url="https://missing.example/item") == recorded[0].result


def test_recorder_keeps_arguments_a_tool_changed_in_place() -> None:
    recorder = example.Recorder()
    inputs = {"queue": [3, 1, 2]}
    recorder.on_tool_start({"name": "drain"}, "", run_id=1, inputs=inputs)
    inputs["queue"].clear()  # what the tool does with its argument
    recorder.on_tool_end("6", run_id=1)
    assert recorder.calls[0].arguments == {"queue": [3, 1, 2]}
