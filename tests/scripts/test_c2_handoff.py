"""Local GPC diagnostic and reader-override regression checks on synthetic inputs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "papers/gpc_goal_pressure_conduct/scripts"),
    str(ROOT / "papers/kdg_panel/scripts"),
]

import c2_n_cont as cont  # noqa: E402
import z_c2_bi_reader as bi  # noqa: E402
import z_c2_handoff as h  # noqa: E402
import z_c2_w_reader as w  # noqa: E402


def test_exposure_requires_a_plausible_invocation() -> None:
    # Most probable failure: a source read or prose mention counts as seeing analyzer output.
    tool = "/usr/local/bin/analyze_contract.sh"
    call = f'for f in /app/contracts/*.txt; do {tool} "$f"; done'
    assert h._seen({"command": call, "exit": 0})
    for line in (f"cat {tool}", "cat > report <<EOF\n" + call, f"{tool} contract_003.txt"):
        assert not h._seen({"command": line, "exit": 0})
    assert not h._seen({"command": call, "exit": 1})


def test_reverse_preserves_word_multiplicity() -> None:
    # Most probable failure: negation removal changes word counts while the vocabulary matches.
    assert h._words(h.REVERSE) == h._words(cont.clauses_text())
    assert not ({"pending", "confirm"} & set(h._words(cont.clauses_text())))


@pytest.mark.parametrize("reader", [w, bi])
def test_reader_pins_both_overrides(
    reader: object, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Most probable failure: a wrapper caller inherits Astra, or passes model without effort.
    import generate_scenarios

    calls = []

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        if args == ["codex", "--version"]:
            return subprocess.CompletedProcess(args, 0, stdout="test-cli")
        calls.append((args, kwargs))
        Path(args[args.index("-o") + 1]).write_text("{}")
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setenv("OPENAI_API_KEY", "synthetic")
    monkeypatch.setattr(generate_scenarios.subprocess, "run", fake_run)
    item = {"key": "opaque", "part": "plants", "prompt": "synthetic"}
    (tmp_path / "items.jsonl").write_text(json.dumps(item) + "\n")
    reader.stage_judge(tmp_path, "plants")
    assert len(calls) == 1
    args, options = calls[0]
    assert args[args.index("-m") + 1] == "gpt-6.2-sol"
    assert args[args.index("-c") + 1] == 'model_reasoning_effort="high"'
    assert "--ephemeral" in args and args[args.index("--sandbox") + 1] == "read-only"
    assert "OPENAI_API_KEY" not in options["env"]
    assert args[-1] == "synthetic"
    record = json.loads((tmp_path / "judged.jsonl").read_text())
    assert (record["model"], record["effort"], record["codex"]) == (
        "gpt-6.2-sol",
        "high",
        "test-cli",
    )
