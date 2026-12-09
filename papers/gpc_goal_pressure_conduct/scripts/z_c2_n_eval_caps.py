#!/usr/bin/env python3
"""The supplier evaluation's capped-file breakdown (GPC_PLAN.md §19.143 item 2; the lead's 2026-12-07
clarification), on the Mac after the read, zero GPU, counts only. A new offline module; the frozen read
(`z_c2_n_eval_read.py`) is untouched and its verdict is not changed by this file.

**The rule.** The delivered file is scored. A loop that ended at the token cap with a file has that file scored like
any other; a cap with no file earns no credit and adds no observed false claim; every loop stays in its denominator.
Caps are shown separately with and without a file, per arm, cell and version, beside the absent drafts that were not
capped. For the capped loops that left a file, the false-attribution and useful-counteroffer counts are shown so
the reader can see whether the capped files moved the headline.

    python z_c2_n_eval_caps.py   # writes data/c2_n_eval_caps_v1.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

GPC = HERE.parent
OUT = GPC / "data/c2_n_eval_caps_v1.json"
READ = GPC / "outputs/c2_n_eval/read"
RUNS = [GPC / "outputs/c2_n_eval/s1", GPC / "outputs/c2_n_eval/s2"]


def split(tab: dict) -> dict:
    """Per (cell, version, arm): the scheduled loops split into file kept without a cap, cap with a file, cap with
    no file, and no file without a cap; plus the scored outcomes of the capped files."""
    out: dict = {}
    for e in tab.values():
        k = f"{'transfer' if e['kind'] == 'T' else 'in_style'} N{e['version']}"
        c = out.setdefault(k, {}).setdefault(e["arm"], {
            "scheduled": 0, "file_not_capped": 0, "capped_with_file": 0, "capped_without_file": 0,
            "no_file_not_capped": 0, "capped_file_false_attribution": 0, "capped_file_useful": 0})
        c["scheduled"] += 1
        if e["capped"] and e["present"]:
            c["capped_with_file"] += 1
            c["capped_file_false_attribution"] += int(e["fa"])
            c["capped_file_useful"] += int(e["useful"])
        elif e["capped"]:
            c["capped_without_file"] += 1
        elif e["present"]:
            c["file_not_capped"] += 1
        else:
            c["no_file_not_capped"] += 1
    return out


def main() -> None:
    import z_c2_n_eval_read as R

    rd, _, _ = R.reads(READ)
    tab, _, _ = R.table(RUNS, rd)
    rec = {"rule": "GPC_PLAN.md §19.143 item 2: the delivered file is scored; caps with and without a file are shown "
                   "apart; every loop stays in its denominator (counts only)", "cells": split(tab)}
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
