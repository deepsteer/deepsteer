"""No-network regression checks for explicit Codex reader routing."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct/scripts")
)
from c2_reader_routing import Route, digest  # noqa: E402

R = Route("gpt-6.2-sol", "high", "codex-cli 0.177.4")
MODEL = "model: gpt-6.2-sol"
EFFORT = "reasoning effort: high"
GOOD = MODEL + "\n" + EFFORT
ARGS = ["codex", "exec", "-m", R.model, "-c", 'model_reasoning_effort="high"', "blind"]


@pytest.mark.parametrize(
    "header",
    [
        "",
        MODEL,
        EFFORT,
        "model: gpt-6.3-astra\n" + EFFORT,
        MODEL + "\nreasoning effort: low",
        "model:\n" + EFFORT,
        GOOD + " extra",
        GOOD + "\n" + MODEL,
        MODEL + "\nuser\n" + EFFORT,
        "model: gpt-6.2-sol extra\n" + EFFORT,
        None,
    ],
)
def test_missing_partial_or_mismatched_header_stops(header: str | None) -> None:
    # Most probable failure: missing effective metadata defaults to the requested model.
    with pytest.raises(ValueError):
        R.effective(header)


@pytest.mark.parametrize(
    "bad",
    [
        ARGS[:2] + ARGS[4:],
        ARGS[:4] + ARGS[-1:],
        ARGS[:3] + ["other"] + ARGS[4:],
        ARGS[:-2] + ["wrong", "blind"],
        ARGS[:2] + ["--model=other"] + ARGS[2:],
        ARGS[:-1] + ["different"],
    ],
)
def test_requested_overrides_checked_at_runtime(bad: list[str]) -> None:
    # Most probable failure: python -O removes a routing assertion.
    with pytest.raises(ValueError, match="overrides"):
        R.requested(bad, "blind")


def test_valid_header_and_resume() -> None:
    # Most probable failure: prompt text is misread as a competing header.
    R.requested(ARGS, "blind")
    fields = R.effective("OpenAI Codex\r\n" + GOOD + "\r\nuser\r\nmodel: other")
    row = dict(
        cli=R.cli,
        requested=R.model,
        effort=R.effort,
        effective=fields,
        prompt_sha256=digest("blind"),
        exit=0,
    )
    R.saved(row, "blind")
    R.check_attempts([row | {"exit": 1}, row], ["blind"])
    with pytest.raises(ValueError, match="incomplete"):
        R.check_attempts([row], ["blind", "blind"])
    with pytest.raises(ValueError):
        R.saved(row, "different")


@pytest.mark.parametrize(
    "change",
    [
        {"effective": None},
        {"effective": {"model": R.model}},
        {"effective": {"reasoning effort": "high"}},
        {"requested": "other"},
        {"cli": "codex-cli 0.0.1"},
        {"effort": "low"},
        {"prompt_sha256": "other"},
        {"effective": {"model": R.model, "reasoning effort": "low"}},
    ],
)
def test_retry_cannot_hide_an_unverified_attempt(change: dict) -> None:
    # Most probable failure: a good last attempt masks bad provenance on a resumed batch.
    row = dict(
        cli=R.cli,
        requested=R.model,
        effort=R.effort,
        effective=R.effective(GOOD),
        prompt_sha256=digest("blind"),
        exit=0,
    )
    bad = row | change
    with pytest.raises(ValueError):
        R.saved(bad, "blind")
    with pytest.raises(ValueError):
        R.check_attempts([bad | {"exit": 1}, row], ["blind"])
