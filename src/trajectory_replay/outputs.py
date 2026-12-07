"""Compare the tool results of aligned calls, in addition to the call trajectory.

Trajectory scoring ignores results. This module scores what a tool returned for the
calls that matched the gold trajectory. It is a text comparison, not a judgement of
whether the agent's final answer is correct.

A call that raised is compared by its error text, as replay treats it (an error wins
over a result). A failed call never matches a successful one, even when the result is
empty, and two failed calls match only when their error texts do.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher

from .cassette import ToolCall
from .trajectory import aligned_pairs


def normalize_output(text: str | None) -> str:
    """Casefold and collapse runs of whitespace. ``None`` becomes the empty string."""
    return " ".join((text or "").split()).casefold()


def output_similarity(predicted: str | None, gold: str | None) -> float:
    """Similarity in [0, 1] between two normalized tool results (1.0 means identical)."""
    a, b = normalize_output(predicted), normalize_output(gold)
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


@dataclass(frozen=True)
class OutputScore:
    """Result comparison over the calls that were aligned with the gold trajectory."""

    compared: int
    exact: int
    mean_similarity: float

    @property
    def exact_rate(self) -> float:
        return self.exact / self.compared if self.compared else 0.0


def _outcome(call: ToolCall) -> tuple[bool, str | None]:
    """(failed, text) for a call, using the same precedence as replay: an error wins."""
    if call.error is not None:
        return True, call.error
    return False, call.result


def _compare(predicted: ToolCall, gold: ToolCall) -> tuple[float, bool]:
    """(similarity, exact) of two aligned calls' outcomes."""
    p_failed, p_text = _outcome(predicted)
    g_failed, g_text = _outcome(gold)
    if p_failed != g_failed:
        return 0.0, False
    return output_similarity(p_text, g_text), normalize_output(p_text) == normalize_output(g_text)


def score_outputs(predicted: list[ToolCall], gold: list[ToolCall]) -> OutputScore:
    """Score results of calls aligned by :func:`trajectory.aligned_pairs`.

    Calls that the trajectory score does not match contribute nothing here, so this
    score is only meaningful alongside the trajectory score.
    """
    pairs = aligned_pairs(predicted, gold)
    if not pairs:
        return OutputScore(compared=0, exact=0, mean_similarity=0.0)
    sims = []
    exact = 0
    for i, j in pairs:
        sim, same = _compare(predicted[i], gold[j])
        sims.append(sim)
        exact += same
    return OutputScore(compared=len(pairs), exact=exact, mean_similarity=sum(sims) / len(sims))
