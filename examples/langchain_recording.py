"""Record a LangChain agent run into a cassette.

The agent is built with ``langchain.agents.create_agent`` and uses the three test tools
(fetch, extract, write) as LangChain tools. A callback handler records each tool call, with its
arguments and the text the agent saw. A scripted chat model stands in for the LLM, so the example
runs offline with no API key.
"""

import copy
import functools
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool, ToolException

from trajectory_replay import ToolCall, ToolError, make_tools, save

FIXTURES = {"https://shop.example/item": "PRICE: 12.50"}

PLAN = [
    ("fetch", {"url": "https://shop.example/item"}),
    ("extract", {"text": "PRICE: 12.50", "field": "PRICE"}),
    ("write", {"key": "price", "value": "12.50"}),
]


class ScriptedChatModel(BaseChatModel):
    """Requests the planned tool calls one per turn, then gives a final answer."""

    plan: list[tuple[str, dict[str, Any]]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                  run_manager: Any = None, **kwargs: Any) -> ChatResult:
        if self.plan:
            name, arguments = self.plan.pop(0)
            message = AIMessage(content="", tool_calls=[
                {"name": name, "args": arguments, "id": f"call_{len(messages)}"},
            ])
        else:
            message = AIMessage(content="done")
        return ChatResult(generations=[ChatGeneration(message=message)])


class Recorder(BaseCallbackHandler):
    """Keeps each tool call, with its arguments and the text the agent saw, in order."""

    def __init__(self) -> None:
        self.calls: list[ToolCall] = []
        self._open: dict[Any, tuple[str, dict[str, Any]]] = {}

    def on_tool_start(self, serialized: dict[str, Any], input_str: str, *, run_id: Any,
                      inputs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        self._open[run_id] = (str(serialized.get("name")), copy.deepcopy(inputs or {}))

    def on_tool_end(self, output: Any, *, run_id: Any, **kwargs: Any) -> None:
        name, arguments = self._open.pop(run_id)
        self.calls.append(ToolCall(name, arguments, result=str(getattr(output, "content", output))))

    def on_tool_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        name, arguments = self._open.pop(run_id)
        self.calls.append(ToolCall(name, arguments, result=str(error)))


def build_agent(store: dict[str, str], plan: list, recorder: Recorder):
    tools = make_tools(FIXTURES, store)

    def fetch(url: str) -> str:
        """Fetch a fixture page by URL."""
        return tools["fetch"](url=url)

    def extract(text: str, field: str) -> str:
        """Extract the value of a field from text."""
        return tools["extract"](text=text, field=field)

    def write(key: str, value: str) -> str:
        """Store a value under a key."""
        return tools["write"](key=key, value=value)

    # A ToolError becomes model-visible text: the agent gets str(error) back, and that same text
    # is what the recorder stores.
    def _guard(fn):
        @functools.wraps(fn)
        def run(**kwargs: Any) -> str:
            try:
                return fn(**kwargs)
            except ToolError as exc:
                raise ToolException(str(exc)) from exc
        return run

    agent_tools = [
        StructuredTool.from_function(_guard(f), name=f.__name__, description=f.__doc__,
                                     handle_tool_error=lambda exc: str(exc))
        for f in (fetch, extract, write)
    ]

    model = ScriptedChatModel(plan=list(plan))
    return create_agent(model=model, tools=agent_tools,
                        system_prompt="Get the price and store it.")


def record(cassette_path: Path, plan: list | None = None) -> list[ToolCall]:
    store: dict[str, str] = {}
    recorder = Recorder()
    agent = build_agent(store, PLAN if plan is None else plan, recorder)
    agent.invoke({"messages": [{"role": "user", "content": "get the price"}]},
                 config={"callbacks": [recorder]})
    save(recorder.calls, cassette_path)
    return recorder.calls


if __name__ == "__main__":
    import sys
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "cassettes/langchain-price.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    for call in record(out):
        print(call.name, "->", call.result)
