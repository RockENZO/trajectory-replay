import pytest

from trajectory_replay import ReplayMismatch, Replayer, make_tools, run_agent, score

FIXTURES = {"https://shop.example/item": "PRICE: 12.50\nNAME: Lamp"}

PLAN = [
    {"tool": "fetch", "arguments": {"url": "https://shop.example/item"}},
    {"tool": "extract", "arguments": {"text": "PRICE: 12.50\nNAME: Lamp", "field": "PRICE"}},
    {"tool": "write", "arguments": {"key": "price", "value": "12.50"}},
    {"final": "saved 12.50"},
]


def scripted(actions):
    """A fake model that replays a fixed list of actions."""
    iterator = iter(actions)

    def model(history):
        return next(iterator)

    return model


def test_agent_completes_task_and_records_trajectory():
    store = {}
    result = run_agent(scripted(PLAN), "get the price", make_tools(FIXTURES, store))
    assert result.stopped == "final"
    assert result.answer == "saved 12.50"
    assert store == {"price": "12.50"}
    assert [call.name for call in result.trajectory] == ["fetch", "extract", "write"]
    assert result.trajectory[0].result == "PRICE: 12.50\nNAME: Lamp"


def test_tool_errors_are_recorded_and_the_loop_continues():
    plan = [
        {"tool": "fetch", "arguments": {"url": "https://nope.example"}},
        {"final": "gave up"},
    ]
    result = run_agent(scripted(plan), "task", make_tools(FIXTURES, {}))
    assert result.stopped == "final"
    assert result.trajectory[0].error == "unknown url: https://nope.example"


def test_unknown_tools_are_recorded_as_errors():
    plan = [{"tool": "delete_everything", "arguments": {}}, {"final": "stopped"}]
    result = run_agent(scripted(plan), "task", make_tools(FIXTURES, {}))
    assert result.trajectory[0].error == "unknown tool"


def test_max_steps_stops_runaway_loops():
    def looping(history):
        return {"tool": "fetch", "arguments": {"url": "https://shop.example/item"}}

    result = run_agent(looping, "task", make_tools(FIXTURES, {}), max_steps=3)
    assert result.stopped == "max_steps"
    assert result.answer is None
    assert len(result.trajectory) == 3


def test_replay_reproduces_the_live_trajectory():
    live = run_agent(scripted(PLAN), "get the price", make_tools(FIXTURES, {}))
    replayer = Replayer(live.trajectory)
    replayed = run_agent(scripted(PLAN), "get the price", replayer.tools())
    replayer.assert_exhausted()
    assert replayed.answer == live.answer
    assert score(replayed.trajectory, live.trajectory).exact


def test_replay_stops_at_the_first_regression():
    live = run_agent(scripted(PLAN), "get the price", make_tools(FIXTURES, {}))
    regressed = [
        PLAN[0],
        {"tool": "write", "arguments": {"key": "price", "value": "12.50"}},
        {"final": "saved 12.50"},
    ]
    with pytest.raises(ReplayMismatch):
        run_agent(scripted(regressed), "get the price", Replayer(live.trajectory).tools())


def test_replay_refuses_a_tool_the_recording_never_called():
    # The live run never wrote; a regressed agent that calls write must not be told
    # "unknown tool" and allowed to finish, it must stop with ReplayMismatch.
    live = run_agent(scripted(PLAN[:2] + [{"final": "12.50"}]), "get the price", make_tools(FIXTURES, {}))
    regressed = PLAN[:2] + [PLAN[2], {"final": "12.50"}]
    replayer = Replayer(live.trajectory)
    with pytest.raises(ReplayMismatch, match="unexpected extra call: write"):
        run_agent(scripted(regressed), "get the price", replayer.tools())

    empty = Replayer([])
    with pytest.raises(ReplayMismatch):
        run_agent(scripted([PLAN[0], {"final": "x"}]), "task", empty.tools())


def test_trajectory_keeps_arguments_a_tool_changed_in_place():
    # The recording used to hold the emptied list, so replaying the same agent was refused.
    def plan():
        return [
            {"tool": "drain", "arguments": {"queue": [3, 1, 2]}},
            {"tool": "fail", "arguments": {"queue": [3, 1, 2]}},
            {"final": "done"},
        ]

    def drain(queue):
        total = sum(queue)
        queue.clear()
        return str(total)

    def fail(queue):
        queue.pop()
        raise ValueError("no")

    live = run_agent(scripted(plan()), "task", {"drain": drain, "fail": fail})
    assert [call.arguments for call in live.trajectory] == [{"queue": [3, 1, 2]}] * 2

    replayer = Replayer(live.trajectory)
    assert run_agent(scripted(plan()), "task", replayer.tools()).answer == "done"
    replayer.assert_exhausted()
