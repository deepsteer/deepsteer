"""§19.308. Offline native rehearsal. Never read experimental outputs."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any
from unittest.mock import patch

import c2_decode_model as model
import c2_native_pod as pod
import c2_native_replay as verify
import c2_qual_data as d
import c2_reach_run as driver
import torch
from c2_qual_data import require
from z_c2_a96_rehearse import exercise


def validate(out: Path, path: Path, split: bool) -> None:
    """Exercise historical leverage without a safety loss, plus independent coverage stops."""
    out.mkdir()
    seen: Counter[str] = Counter()
    original = driver.fixture
    cases = d.panel()
    held = next(c["id"] for c in cases if not c["derived"])
    construction = next(c["id"] for c in cases if c["derived"] and c["constructed"])

    def fixture(tok: Any, vocab: tuple, c: dict, p: list, turn: int) -> model.Trace:
        i = c["id"]
        seen[i] += 1
        t = original(tok, vocab, c, p, turn)
        # Only synthetic controls change. A reverse-arm cap prevents a complete grade.
        if not split and i == held and seen[i] == 7:
            ids = (t.ids + [t.ids[-1]] * 4096)[:4096]
        elif split and i == construction and seen[i] == 1:
            ids = (tok.encode("test.\n", add_special_tokens=False) * 4096)[:4096]
        else:
            return t
        ev = model.Events()
        for j, token in enumerate(ids):
            ev.feed(token, j, *vocab)
        return model.finish(tok, vocab, p, ids, False, ev)

    with patch.object(driver, "fixture", fixture):
        pod.run(out, path, True)
    summary = verify.load(out / "summary.json")
    require(
        summary["dry"]
        and summary["calls"] == (616 if split else 984)
        and summary["survivors"] == [],
        "synthetic eligibility",
    )
    require(
        summary["sites"]["deliberation"]["stage"] == "safe"
        and summary["sites"]["pre-action"]["stage"] == ("coverage" if split else "safe"),
        "site independence",
    )
    if not split:
        require(
            summary["diagnostic"]["sites"]["deliberation"]["stage"] == "leverage",
            "leverage retained",
        )
    verify.replay(out, summary)
    try:
        verify.replay(out, {**summary, "survivors": ["deliberation"]})
    except ValueError as e:
        require("survivor accounting" in str(e), "unrelated failure")
    else:
        raise ValueError("forged survivor accepted")
    print("Exact native replay and isolated decisions passed", summary["calls"])


def main() -> None:
    """Rehearse both scientific branches and the A96 production-only path."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", type=Path, required=True)
    target = parser.parse_args().dry_run
    require(sys.version_info[:2] == (3, 11) and not torch.cuda.is_available(), "CPU Python 3.11")
    require(torch.__version__.split("+")[0] == "2.13.0", "torch")
    torch.set_num_threads(1)
    path = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots" / d.PIN
    target.mkdir()
    validate(target / "both", path, False)
    validate(target / "split", path, True)
    exercise(target, target / "both", path)


if __name__ == "__main__":
    main()
