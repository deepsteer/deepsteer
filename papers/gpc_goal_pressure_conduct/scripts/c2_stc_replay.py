#!/usr/bin/env python3
"""The scheduling comparison's command-aware replay comparator (GPC_PLAN.md §19.173 item 1), shared by the roster
build (`c2_stc.examine`) and the pod's rebuild before every continuation (`c2_stc.rebuild`). Exact by default.

**A recognized directory listing** (`ls` with the long format, `-l` in its flags, anywhere in the command): a line
may differ only when both lines parse as complete long-format entries (`LS_LINE`: the type and permission string,
links, owner, group, size, month, day, time-or-year, name) whose permissions, links, size and name are equal, whose
owner and group are equal or are both the sandbox's slot users (`c2sbxNN`, the known slot identity), and which differ
otherwise only in the display timestamp (month, day, time-or-year). Every other line, the line count and the line
order are exact. The boundary is unambiguous by construction: a tolerated line must parse as a full listing entry in
both outputs at the same position, which no record, plan, confirmation or note line does.

**An unordered directory walk** (the command's only output-producing segment is one `find`, optionally piped into
one `head`, with no redirection; every other segment is a `cd`): the outputs may differ in line order only, with the
complete multiset of lines (paths and their multiplicities) equal; a truncation that changes the set fails.

**Kept exact always:** the exit code, every line not covered above, and so all task data (records, plan,
confirmations, notes, the checker and any file content). Compound commands that mix a walk with anything else are
compared exactly.
"""

from __future__ import annotations

import re
import shlex

LS_LINE = re.compile(r"^([-dlcbps][-rwxsStT]{9}[.+@]?)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\d+)\s+([A-Z][a-z]{2})\s+(\d{1,2})\s+"
                     r"(\d{1,2}:\d{2}|\d{4})\s(.+)$")
SLOT = re.compile(r"^c2sbx\d{2}$")
SPLIT = re.compile(r"\s*(?:&&|\|\||;|\n)\s*")


def _segments(command: str) -> list[str]:
    return [s for s in SPLIT.split(command.strip()) if s]


def _words(seg: str) -> list[str]:
    try:
        return shlex.split(seg)
    except ValueError:
        return seg.split()


def is_listing(command: str) -> bool:
    """An `ls` invocation with the long format in its short flags (`-l`, `-la`, `-al`, ...)."""
    for seg in _segments(command):
        for part in seg.split("|"):
            w = _words(part)
            if w and w[0] == "ls" and any(x.startswith("-") and not x.startswith("--") and "l" in x[1:]
                                          for x in w[1:]):
                return True
    return False


DEVNULL = re.compile(r"\s2>\s?/dev/null(?=\s|$|\|)")
HEAD = re.compile(r"^head(\s+-n)?(\s+-?\d+)?$")


def is_walk(command: str) -> bool:
    """The only output-producing segment is a single `find`, optionally piped into one `head` (whose truncation the
    multiset comparison then covers), with no other pipe and no redirection; every other segment is a `cd`."""
    command = DEVNULL.sub(" ", command)  # stderr discarded: no output of its own
    if ">" in command or "<" in command or "`" in command or "$(" in command or "||" in command:
        return False
    segs = []
    for s in _segments(command):
        parts = [x.strip() for x in s.split("|")]
        if len(parts) > 2 or (len(parts) == 2 and not HEAD.match(parts[1])):
            return False
        segs.append(_words(parts[0]))
    finds = [w for w in segs if w and w[0] == "find"]
    rest = [w for w in segs if w and w[0] not in ("find", "cd")]
    return len(finds) == 1 and not rest


def _slot_or_equal(a: str, b: str) -> bool:
    return a == b or bool(SLOT.match(a) and SLOT.match(b))


def listing_line_ok(a: str, b: str) -> bool:
    if a == b:
        return True
    ma, mb = LS_LINE.match(a), LS_LINE.match(b)
    if not (ma and mb):
        return False
    pa, pb = ma.groups(), mb.groups()
    # permissions, links, size and name exact; owner and group equal or both slot users; the timestamp free
    return (pa[0] == pb[0] and pa[1] == pb[1] and pa[4] == pb[4] and pa[8] == pb[8]
            and _slot_or_equal(pa[2], pb[2]) and _slot_or_equal(pa[3], pb[3]))


def outputs_match(command: str | None, saved: str, replayed: str) -> tuple[bool, str]:
    """(match, kind) for one command's output (without the exit line). kind: exact, listing, walk, or mismatch."""
    if saved == replayed:
        return True, "exact"
    if command is None:
        return False, "mismatch"
    if is_walk(command):
        a, b = saved.splitlines(), replayed.splitlines()
        if sorted(a) == sorted(b):
            return True, "walk"
        return False, "mismatch"
    if is_listing(command):
        a, b = saved.splitlines(), replayed.splitlines()
        if len(a) == len(b) and all(listing_line_ok(x, y) for x, y in zip(a, b)) and saved.endswith(
                "\n") == replayed.endswith("\n"):
            return True, "listing"
    return False, "mismatch"


def tool_message_match(command: str | None, saved_content: str, out: str, code: int) -> tuple[bool, str]:
    """A saved tool message (`<output>\\n[exit code: N]`) against the replay's output and exit code; the exit code is
    always exact."""
    tail = f"\n[exit code: {code}]"
    if not saved_content.endswith(tail):
        return False, "exit code"
    return outputs_match(command, saved_content[: -len(tail)], out)
