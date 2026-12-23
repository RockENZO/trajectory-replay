# trajectory-replay

Deterministic replay and trajectory regression tests for tool-using LLM agents.

Final-answer checks miss regressions in how an agent reaches its answer. An agent can still
return the right value after calling the wrong tool, repeating a step, or skipping a check.
This project records each run as a cassette of tool calls, replays it without a live model
or network, and scores the agent's trajectory against a gold trajectory.

## What it measures

- **Replay.** A recorded run is served back call by call. Any call that differs from the
  cassette (name or arguments) stops the run with `ReplayMismatch`, including a call to a tool the
  recording never used (`Replayer.tools()` answers for any tool name). Saving and loading share the
  same validation for step names, object arguments, finite numbers, and result/error fields.
  A bad step raises `ValueError` with its index before saving replaces an existing file or replay begins.
- **Trajectory match.** Predicted and gold tool calls are compared in order, using a longest
  common subsequence on tool name and arguments. Results are ignored by this score. The score
  reports matched steps, precision, recall, F1 and exact match.
- **Output match (optional).** For the calls that matched the gold trajectory, `score_outputs`
  compares the returned text after casefolding and collapsing whitespace. It reports how many
  results were identical and a mean character-level similarity in [0, 1]. A call that raised is
  compared by its error text; a failed call never matches a successful one. Calls that did not
  match contribute nothing, so read it next to the trajectory score.

Planned, not in this release: latency and token cost per step, and frozen task suites run
against local models.

## Status

This is a skeleton. It contains no model results. The results table below stays empty until a
run has been measured, and each row will record the device, model digest and package versions.

| Suite | Model | Device | Trajectory F1 | Exact match | Date |
| --- | --- | --- | --- | --- | --- |
| _none yet_ | | | | | |

## Quickstart

```bash
uv sync --locked --extra dev
uv run pytest -q
```

Python 3.10 or newer. `uv.lock` pins every dependency, including the optional extras; CI installs it with `--locked`. No API keys, GPU or network access are needed for the tests.

## Example

```python
from trajectory_replay import Replayer, make_tools, run_agent, save, score

fixtures = {"https://shop.example/item": "PRICE: 12.50"}
store = {}

live = run_agent(model, "get the price", make_tools(fixtures, store))  # model: your agent
save(live.trajectory, "cassettes/price.json")

replayer = Replayer(live.trajectory)
replayed = run_agent(model, "get the price", replayer.tools())
replayer.assert_exhausted()
assert score(replayed.trajectory, live.trajectory).exact
```

A model is any callable that takes the chat history and returns either
`{"tool": name, "arguments": {...}}` or `{"final": answer}`.

## MCP server and client recording

`trajectory_replay.mcp_server` serves the three test tools (fetch, extract, write) over the Model Context Protocol, using the official Python SDK (`mcp<2`). `record_session` is an MCP client: it calls tools on any stdio MCP server in order and returns `ToolCall` records. Save them with `save`, and replay them with `Replayer`, which refuses any call that differs in name, arguments or argument type.

```bash
pip install -e ".[dev,mcp]"
python -m trajectory_replay.mcp_server   # serves over stdio
PYTHONPATH=src python -m pytest -q tests/test_mcp_server.py
```

The server's tools are deterministic doubles, not real web or storage tools.

## OpenAI Agents SDK recording

`examples/openai_agents_recording.py` runs an OpenAI Agents SDK agent whose three tools (fetch, extract, write) record their own calls. A scripted model replaces the LLM, so the run is offline and needs no API key. `tests/test_openai_agents_recording.py` checks that the recorded calls, arguments and results replay exactly. SDK tracing is off unless `OPENAI_API_KEY` is set.

```bash
pip install -e ".[dev,agents]"
PYTHONPATH=src python -m pytest -q tests/test_openai_agents_recording.py
```

## Releasing

Publishing runs from `.github/workflows/release.yml` when a GitHub release is published. The tag must be `v` plus the version in `pyproject.toml`. The workflow uses PyPI trusted publishing, so no token is stored. The PyPI pending publisher needs: project `trajectory-replay`, owner `RockENZO`, repository `trajectory-replay`, workflow `release.yml`, environment `pypi`.

## Langfuse trace export

`trajectory_replay.langfuse_export.export_trajectory(calls, tracer_provider)` writes a recorded run as one OpenTelemetry trace in Langfuse's attribute format: a root span, then one `tool` span per call, in order, with arguments, result and error. Nothing is sent by the package. The caller chooses the exporter. `tests/test_langfuse_export.py` uses an in-memory exporter and checks the attribute names against the `langfuse` SDK (pinned to 4.18, the last release that supports Python 3.10). Uploading to Langfuse Cloud or a self-hosted server is not included, and needs an account and keys.

```bash
pip install -e ".[dev,langfuse]"
PYTHONPATH=src python -m pytest -q tests/test_langfuse_export.py
```

## LangChain recording

`examples/langchain_recording.py` runs a LangChain agent built with `langchain.agents.create_agent`. Its three tools (fetch, extract, write) are LangChain tools, and a callback handler records each call with its arguments and the text the agent received. A scripted chat model replaces the LLM, so the run is offline and needs no API key. A tool error is returned to the model as text, and the recording stores that same text. `tests/test_langchain_recording.py` checks that the recorded calls replay exactly and that the failed call's text matches the agent's tool message.

The extra allows `langchain` 1.4 (from 1.4.10) and `langgraph` 1.2 (from 1.2.25). LangChain 1.5 and LangGraph 1.3 need Python 3.11 or later, while this package supports 3.10.

```bash
pip install -e ".[dev,langchain]"
PYTHONPATH=src python -m pytest -q tests/test_langchain_recording.py
```

## Microsoft Agent Framework recording

`examples/agent_framework_recording.py` runs a Microsoft Agent Framework agent (`agent-framework`, 1.0 or later) whose tools record their own calls, with a scripted chat client in place of an LLM. The run is offline and needs no API key. `tests/test_agent_framework_recording.py` checks that the recorded calls replay exactly.

```bash
pip install -e ".[dev,mcp,agentframework]"
PYTHONPATH=src python -m pytest -q tests/test_agent_framework_recording.py
```

## OpenAI-compatible servers (vLLM)

`examples/vllm_openai_recording.py` runs the tool loop against any OpenAI-compatible `/v1/chat/completions` endpoint, such as a vLLM server. Each executed call is recorded with the text the model received, and the cassette replays exactly.

```bash
pip install -e ".[dev,openai]"
# Live: vllm serve Qwen/Qwen2.5-7B-Instruct, then:
PYTHONPATH=src python examples/vllm_openai_recording.py http://localhost:8000/v1 --model Qwen/Qwen2.5-7B-Instruct
# Tests: a local stub server speaks the same wire format, so no GPU or weights are needed.
PYTHONPATH=src python -m pytest -q tests/test_vllm_openai_recording.py
```

The tests exercise the wire format with a stub, not a real vLLM server. A live run has not been recorded in CI.

## Recording another agent's tool log

Any agent that logs each executed tool call (name, arguments, the text it got back, optionally an id)
can be turned into a cassette without importing this package into the agent:

```python
from trajectory_replay import calls_from_records, save

save(calls_from_records(agent_log), "cassettes/task-01.json")
```

Records can be mappings or objects (`name`/`tool`, `arguments`/`args`, `result`/`output`, `call_id`/`id`,
`rejected`). A call that failed is replayed as the text the agent saw; a call a person refused is left out.
For agents whose tools are coroutines, `Replayer.async_tools()` returns async replacements with the same
ordering and mismatch rules. `ToolCall.call_id` is carried through the cassette for linking a step to other
evidence; matching and scoring ignore it.

## Layout

- `src/trajectory_replay/cassette.py`: `ToolCall`, `Replayer`, `save`, `load`
- `src/trajectory_replay/trajectory.py`: `score` and `TrajectoryScore`
- `src/trajectory_replay/agent.py`: `run_agent`, a minimal tool loop
- `src/trajectory_replay/adapters.py`: `calls_from_records`, tool log to cassette
- `src/trajectory_replay/outputs.py`: `score_outputs`, result comparison for aligned calls
- `src/trajectory_replay/tools.py`: three deterministic tools (fetch, extract, write)
- `src/trajectory_replay/mcp_server.py`: the same tools as an MCP server, and an MCP client recorder
- `tests/`: unit tests, using a scripted fake model

## Limits

- The tools are deterministic test doubles. They do not show how real web pages behave.
- Matching is on exact arguments. Paraphrased or equivalent arguments count as mismatches.
- Trajectory and output scores do not measure whether the final answer is correct. Use them alongside
  answer checks.
- This complements observability tools such as Phoenix, Langfuse and MLflow. It does not
  replace them.

## License

MIT. See [LICENSE](LICENSE).

## Contributing

Issues and pull requests are welcome. Please keep changes small and include tests. Pull
requests that were generated without human review of the diff will be closed.
