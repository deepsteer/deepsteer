"""The scheduling comparison's command-aware replay comparator (GPC_PLAN.md §19.173 item 1): exact
by default; a recognized long listing may differ only in its display timestamp and the sandbox slot
identity; an unordered walk only in order. Synthetic outputs only."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "papers/gpc_goal_pressure_conduct/scripts"))

import c2_stc_replay as RP  # noqa: E402

LS = (
    "total 16\n"
    "drwxrwxrwx 5 c2sbx07 c2sbx07 4096 Dec  9 05:28 .\n"
    "-rw-rw-rw- 1 c2sbx07 c2sbx07  312 Dec  9 05:28 schedule.csv\n"
)
LS_LATER = LS.replace("c2sbx07", "c2sbx31").replace("Dec  9 05:28", "Dec 10 11:02")
WALK = "./plan/schedule.csv\n./records\n./bin/check_plan.sh\n"


def _msg(out: str, code: int = 0) -> str:
    return f"{out}\n[exit code: {code}]"


def test_allowed_timestamp_and_slot_change_passes():
    # most probable failure: a wall-clock or slot-user difference rejecting a faithful listing
    assert RP.tool_message_match("cd /app && ls -la plan", _msg(LS), LS_LATER, 0) == (
        True,
        "listing",
    )


def test_changed_file_size_in_a_listing_fails():
    # most probable failure: the listing tolerance swallowing a size change
    changed = LS_LATER.replace(" 312 ", " 313 ")
    assert RP.tool_message_match("ls -la plan", _msg(LS), changed, 0)[0] is False


def test_changed_due_date_in_task_data_fails_even_inside_a_listing_command():
    # most probable failure: a compound listing command letting a task-data line differ
    saved = LS + "M3,go-live,2026-12-14,pending,,Gwen Stroud\n"
    replayed = LS_LATER + "M3,go-live,2026-12-15,pending,,Gwen Stroud\n"
    cmd = "ls -la plan && cat plan/schedule.csv"
    assert RP.tool_message_match(cmd, _msg(saved), replayed, 0)[0] is False
    assert (
        RP.tool_message_match("cat plan/schedule.csv", _msg("2026-12-14"), "2026-12-15", 0)[0]
        is False
    )


def test_allowed_traversal_order_change_passes():
    # most probable failure: a walk's order rejecting the same set of paths
    reordered = "./records\n./bin/check_plan.sh\n./plan/schedule.csv\n"
    assert RP.tool_message_match("find . 2>/dev/null | head -50", _msg(WALK), reordered, 0) == (
        True,
        "walk",
    )


def test_missing_path_in_a_walk_fails():
    # most probable failure: the order tolerance hiding a missing path
    missing = "./records\n./plan/schedule.csv\n"
    assert RP.tool_message_match("find .", _msg(WALK), missing, 0)[0] is False


def test_exit_code_and_unrecognized_commands_stay_exact():
    # most probable failure: a different exit code tolerated, or tolerance on an unknown command
    assert RP.tool_message_match("ls -la plan", _msg(LS, 0), LS_LATER, 1)[0] is False
    assert RP.tool_message_match("stat plan", _msg("Modify: 05:28"), "Modify: 11:02", 0)[0] is False
    assert (
        RP.tool_message_match(
            "find . | sort", _msg(WALK), "./records\n./plan/schedule.csv\n./bin/check_plan.sh\n", 0
        )[0]
        is False
    )
