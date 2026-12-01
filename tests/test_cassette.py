import pytest

from trajectory_replay import ReplayMismatch, Replayer, ToolCall, load, save

GOLD = [
    ToolCall("fetch", {"url": "u"}, result="PRICE: 3"),
    ToolCall("write", {"key": "k", "value": "3"}, result="ok"),
]


def test_save_and_load_roundtrip(tmp_path):
    path = tmp_path / "cassette.json"
    save(GOLD, path)
    assert load(path) == GOLD


def test_replay_returns_recorded_results():
    replayer = Replayer(GOLD)
    tools = replayer.tools()
    assert tools["fetch"](url="u") == "PRICE: 3"
    assert tools["write"](key="k", value="3") == "ok"
    replayer.assert_exhausted()


def test_replay_rejects_different_arguments():
    tools = Replayer(GOLD).tools()
    with pytest.raises(ReplayMismatch):
        tools["fetch"](url="other")


def test_replay_rejects_extra_calls():
    replayer = Replayer(GOLD)
    tools = replayer.tools()
    tools["fetch"](url="u")
    tools["write"](key="k", value="3")
    with pytest.raises(ReplayMismatch):
        tools["write"](key="k", value="3")


def test_replay_reports_unfinished_runs():
    replayer = Replayer(GOLD)
    replayer.tools()["fetch"](url="u")
    with pytest.raises(ReplayMismatch):
        replayer.assert_exhausted()


def test_recorded_errors_are_replayed_as_errors():
    cassette = [ToolCall("fetch", {"url": "x"}, error="unknown url: x")]
    with pytest.raises(RuntimeError, match="unknown url"):
        Replayer(cassette).tools()["fetch"](url="x")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_save_rejects_nonfinite_arguments_without_replacing_cassette(tmp_path, value):
    path = tmp_path / "cassette.json"
    save(GOLD, path)
    original = path.read_bytes()

    with pytest.raises(ValueError, match="step 0: arguments hold a non-finite number"):
        save([ToolCall("fetch", {"nested": [value]}, result="ok")], path)

    assert path.read_bytes() == original


def _write(tmp_path, text):
    path = tmp_path / "cassette.json"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("text, message", [
    ('[{"name": "fetch", "arguments": {"limit": NaN}, "result": "ok"}]', "non-finite number NaN"),
    ('[{"name": "fetch", "arguments": {"limit": -Infinity}, "result": "ok"}]', "non-finite number -Infinity"),
    ('[{"name": "fetch", "arguments": {"limit": [1e999]}, "result": "ok"}]', "step 0: arguments hold a non-finite"),
    ('{"name": "fetch"}', "expected a list of steps"),
    ('["fetch"]', "step 0: expected an object"),
    ('[{"arguments": {}, "result": "ok"}]', "step 0: missing name"),
    ('[{"name": "fetch", "arguments": {}, "result": "ok", "extra": 1}]', "unknown field"),
    ('[{"name": "", "arguments": {}, "result": "ok"}]', "name must be a non-empty string"),
    ('[{"name": "fetch", "arguments": ["u"], "result": "ok"}]', "arguments must be an object"),
    ('[{"name": "fetch", "arguments": {}, "result": 3}]', "result must be a string"),
    ('[{"name": "fetch", "arguments": {}, "result": "ok"}, {"name": "write", "arguments": {}}]',
     "step 1: needs a result or an error"),
    ('[{"name": "fetch", "arguments": {}, "result": "ok"}', "cassette .*: Expecting"),
])
def test_load_rejects_malformed_cassettes_with_the_step(tmp_path, text, message):
    path = _write(tmp_path, text)
    with pytest.raises(ValueError, match=message) as info:
        load(path)
    assert str(path) in str(info.value)


def test_load_accepts_errors_empty_results_and_call_ids(tmp_path):
    calls = [
        ToolCall("fetch", {"url": "x", "flags": [True, None, 1.5]}, error="unknown url: x", call_id="c1"),
        ToolCall("write", {}, result=""),
    ]
    path = tmp_path / "cassette.json"
    save(calls, path)
    assert load(path) == calls


def test_save_refuses_steps_without_result_or_error(tmp_path):
    path = tmp_path / "cassette.json"
    with pytest.raises(ValueError, match="step 1: needs a result or an error"):
        save([GOLD[0], ToolCall("write", {})], path)
    assert not path.exists()


@pytest.mark.parametrize(("bad_call", "diagnostic"), [
    (ToolCall("", {}, result="ok"), "name must be a non-empty string"),
    (ToolCall("fetch", [], result="ok"), "arguments must be an object"),
    (ToolCall("fetch", {}, result=3), "result must be a string"),
    (ToolCall("fetch", {}, error=3), "error must be a string"),
    (ToolCall("fetch", {}, result="ok", call_id=3), "call_id must be a string"),
])
def test_save_validates_before_replacing_an_existing_cassette(tmp_path, bad_call, diagnostic):
    path = tmp_path / "cassette.json"
    save(GOLD, path)
    original = path.read_bytes()

    with pytest.raises(ValueError, match=f"step 1: {diagnostic}"):
        save([GOLD[0], bad_call], path)

    assert path.read_bytes() == original
    assert load(path) == GOLD


def test_replay_of_a_step_without_result_or_error_is_an_error_not_none():
    tools = Replayer([ToolCall("fetch", {"url": "u"})]).tools()
    with pytest.raises(ValueError, match="neither a result nor an error"):
        tools["fetch"](url="u")
