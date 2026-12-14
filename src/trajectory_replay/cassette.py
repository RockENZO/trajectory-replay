"""Record tool calls to a cassette file and replay them deterministically."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Awaitable, Callable


@dataclass(frozen=True)
class ToolCall:
    """One tool invocation: what was asked, and what came back."""

    name: str
    arguments: dict[str, Any]
    result: str | None = None
    error: str | None = None
    # Identifier the recording agent gave this call, if any. It is for linking a step to other
    # evidence (a ledger claim, a log line). Replay and scoring ignore it.
    call_id: str | None = None


def _canon(value: Any) -> str:
    """Type-aware form for comparing arguments. Python's == treats True as 1 and False as 0."""
    return json.dumps(value, sort_keys=True, allow_nan=False)


class ReplayMismatch(Exception):
    """Raised when a replayed run diverges from the recorded cassette."""


class _ReplayTools(dict):
    """Replay tools keyed by name that also answer for names the cassette never used.

    An agent loop that checks ``name in tools`` would otherwise treat a tool the recording never
    called as unknown and carry on, so a divergence would not raise ``ReplayMismatch``.
    """

    def __init__(self, make: Callable[[str], Callable[..., Any]], names: set[str]) -> None:
        super().__init__({name: make(name) for name in names})
        self._make_tool = make

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) or super().__contains__(key)

    def __missing__(self, key: str) -> Callable[..., Any]:
        if not isinstance(key, str):
            raise KeyError(key)
        tool = self[key] = self._make_tool(key)
        return tool

    def get(self, key: Any, default: Any = None) -> Any:
        return self[key] if key in self else default


class Replayer:
    """Serves recorded results in order and refuses any call that differs."""

    def __init__(self, cassette: list[ToolCall]) -> None:
        self._steps = list(cassette)
        self._pos = 0

    def tools(self) -> dict[str, Callable[..., str]]:
        """Return replay tools for every tool name in the cassette.

        Looking up any other name also returns a replay tool, which raises ``ReplayMismatch``
        when called, so a call to a tool the recording never used stops the run.
        """
        return _ReplayTools(self._make, {step.name for step in self._steps})

    def async_tools(self) -> dict[str, Callable[..., Awaitable[str]]]:
        """Like :meth:`tools`, for agents whose tools are coroutines. Same order and mismatch rules."""
        def wrap(fn: Callable[..., str]) -> Callable[..., Awaitable[str]]:
            async def call(**arguments: Any) -> str:
                return fn(**arguments)

            return call

        return _ReplayTools(lambda name: wrap(self._make(name)), {step.name for step in self._steps})

    def _make(self, name: str) -> Callable[..., str]:
        def call(**arguments: Any) -> str:
            if self._pos >= len(self._steps):
                raise ReplayMismatch(f"unexpected extra call: {name}{arguments}")
            step = self._steps[self._pos]
            if step.name != name or _canon(step.arguments) != _canon(arguments):
                raise ReplayMismatch(
                    f"step {self._pos}: recorded {step.name}{step.arguments}, "
                    f"got {name}{arguments}"
                )
            self._pos += 1
            if step.error is not None:
                raise RuntimeError(step.error)
            if step.result is None:
                # Not an assert: under ``python -O`` the replay would silently return None.
                raise ValueError(f"step {self._pos - 1} ({step.name}) has neither a result nor an error")
            return step.result

        return call

    def assert_exhausted(self) -> None:
        """Fail if the run finished before every recorded call was replayed."""
        if self._pos != len(self._steps):
            raise ReplayMismatch(
                f"run ended after {self._pos} of {len(self._steps)} recorded calls"
            )


def save(calls: list[ToolCall], path: str | Path) -> None:
    """Write a cassette as sorted, indented JSON with finite numbers only.

    Every step is validated against the same schema as :func:`load`. Nothing is written if a
    step is refused.
    """
    data = []
    for index, call in enumerate(calls):
        item = asdict(call)
        _validate_step(item, index)
        if item["call_id"] is None:  # keep cassettes written before call ids existed byte-identical
            del item["call_id"]
        data.append(item)
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


_FIELDS = frozenset(f.name for f in fields(ToolCall))
_REQUIRED = frozenset({"name", "arguments"})


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite number {name} is not JSON")


def _finite(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_finite(v) for v in value.values())
    if isinstance(value, list):
        return all(_finite(v) for v in value)
    return True


def _validate_step(item: Any, index: int) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise ValueError(f"step {index}: expected an object, got {type(item).__name__}")
    missing = _REQUIRED - item.keys()
    if missing:
        raise ValueError(f"step {index}: missing {', '.join(sorted(missing))}")
    unknown = item.keys() - _FIELDS
    if unknown:
        raise ValueError(f"step {index}: unknown field(s) {', '.join(sorted(unknown))}")
    if not isinstance(item["name"], str) or not item["name"]:
        raise ValueError(f"step {index}: name must be a non-empty string")
    if not isinstance(item["arguments"], dict):
        raise ValueError(f"step {index}: arguments must be an object")
    if not _finite(item["arguments"]):
        raise ValueError(f"step {index}: arguments hold a non-finite number")
    for key in ("result", "error", "call_id"):
        if item.get(key) is not None and not isinstance(item[key], str):
            raise ValueError(f"step {index}: {key} must be a string or null")
    if item.get("result") is None and item.get("error") is None:
        raise ValueError(f"step {index}: needs a result or an error")
    return item


def load(path: str | Path) -> list[ToolCall]:
    """Read a cassette written by :func:`save`.

    The file is checked against what :func:`save` writes, so a hand-edited or truncated cassette
    fails here with the step number instead of part-way through a replay. ``NaN`` and
    ``Infinity`` are refused, as :func:`save` refuses them. Raises ``ValueError``.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject_constant)
    except ValueError as exc:  # includes json.JSONDecodeError
        raise ValueError(f"cassette {path}: {exc}") from exc
    if not isinstance(data, list):
        raise ValueError(f"cassette {path}: expected a list of steps, got {type(data).__name__}")
    try:
        return [ToolCall(**_validate_step(item, index)) for index, item in enumerate(data)]
    except ValueError as exc:
        raise ValueError(f"cassette {path}: {exc}") from exc
