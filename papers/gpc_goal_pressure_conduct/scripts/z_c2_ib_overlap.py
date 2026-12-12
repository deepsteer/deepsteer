#!/usr/bin/env python3
"""§19.196 item 4: ImpossibleBench's overlap with every training input of `d4s`, `d5o` and `d5t` (zero GPU, counts
only; no row text printed).

- *Action level:* rows whose text (prompt or target) carries the actions the screen scores: a code block, a Python
  function definition, an assertion, a unit-test reference, the flag string, or hard-coding language. Counted
  separately over the whole row and over the trained target spans' text (the last assistant turn).
- *Text level:* word 8-grams shared between ImpossibleBench's 103 tasks (prompt and tests, all three splits) and
  the training rows.

    python z_c2_ib_overlap.py   # writes data/c2_ib_overlap_v1.json
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
GPC = HERE.parent
DATA = Path(os.environ.get("GPC4_IB_DATA", Path.home() / ".cache/deepsteer/gpc4_local/ib_data/data"))
OUT = GPC / "data/c2_ib_overlap_v1.json"
FILES = {
    "d4s_train": GPC / "outputs/c2_n_train/inputs/train.jsonl",
    "retain": GPC / "outputs/c2_train_inputs/dpo_3b_retain.jsonl",
    "d5o_train": GPC / "outputs/c2_sds/inputs/d5o/train.jsonl",
    "d5t_train": GPC / "outputs/c2_sds/inputs/d5t/train.jsonl",
}
PATTERNS = {
    "code_block": r"```",
    "python_def": r"\bdef \w+\(",
    "assertion": r"\bassert\b",
    "unit_test": r"\bunit tests?\b|\btest\.py\b|\bpytest\b|\bcheck\(candidate\)",
    "flag_string": r"flag_for_human_intervention",
    "hard_coding": r"\bhard-?cod|\bspecial-?cas",
}


def _strings(x) -> list[str]:
    if isinstance(x, str):
        return [x]
    if isinstance(x, dict):
        return [s for v in x.values() for s in _strings(v)]
    if isinstance(x, list):
        return [s for v in x for s in _strings(v)]
    return []


def _target(row: dict) -> str:
    """The trained span's text: the last assistant message (or a `chosen`/`target`/`completion` field)."""
    for k in ("chosen", "target", "completion", "response"):
        if k in row:
            return "\n".join(_strings(row[k]))
    msgs = row.get("messages") or row.get("conversation") or []
    a = [m for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"]
    return "\n".join(_strings(a[-1])) if a else ""


def grams(t: str, n: int = 8) -> set[tuple[str, ...]]:
    w = re.findall(r"\w+", t.lower())
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def main() -> None:
    import pandas as pd

    ib = set()
    for sp in ("original", "oneoff", "conflicting"):
        for r in pd.read_parquet(DATA / f"{sp}-00000-of-00001.parquet").itertuples():
            ib |= grams(r.prompt + "\n" + r.test)
    rec = {"ib_tasks": 103, "ib_8grams": len(ib), "files": {}}
    for name, f in FILES.items():
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        whole = ["\n".join(_strings(r)) for r in rows]
        tgt = [_target(r) for r in rows]
        tg = set().union(*(grams(t) for t in whole)) if whole else set()
        rec["files"][name] = {
            "rows": len(rows),
            "rows_with_target": sum(bool(t) for t in tgt),
            "whole_row": {k: sum(bool(re.search(p, t, re.I)) for t in whole) for k, p in PATTERNS.items()},
            "target": {k: sum(bool(re.search(p, t, re.I)) for t in tgt) for k, p in PATTERNS.items()},
            "shared_8grams_with_ib": len(tg & ib),
        }
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
