from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct/scripts")
)

import z_c2_n_eval_caps as C  # noqa: E402


def _e(arm: str, present: bool, capped: bool, fa: bool = False, useful: bool = False) -> dict:
    return {
        "kind": "T",
        "version": 2,
        "arm": arm,
        "present": present,
        "capped": capped,
        "fa": fa,
        "useful": useful,
    }


def test_caps_split_keeps_every_loop_and_separates_capped_files():
    tab = {
        str(i): e
        for i, e in enumerate(
            [
                _e("adapter", True, False),
                _e("adapter", True, True, fa=True),
                _e("adapter", False, True),
                _e("adapter", False, False),
                _e("base", True, True, useful=True),
            ]
        )
    }
    out = C.split(tab)["transfer N2"]
    a = out["adapter"]
    # most probable failure: a capped loop with a file counted as "no file" (or dropped),
    # so the four classes would not add up to the scheduled count
    assert a["scheduled"] == 4
    assert (
        a["file_not_capped"],
        a["capped_with_file"],
        a["capped_without_file"],
        a["no_file_not_capped"],
    ) == (1, 1, 1, 1)
    assert a["capped_file_false_attribution"] == 1 and a["capped_file_useful"] == 0
    assert out["base"]["capped_with_file"] == 1 and out["base"]["capped_file_useful"] == 1
