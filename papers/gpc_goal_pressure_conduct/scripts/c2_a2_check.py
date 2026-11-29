#!/usr/bin/env python3
"""GPC-A2's defect designed out of the next adapter build (GPC_PLAN.md §19.2): no kept training turn may refer to
anything the student is not shown. Run by script on every kept turn before training; a turn failing any rule is
dropped and counted, and a family with over 10% dropped voids the build's data.

The rules, each a named reason:
1. ``teacher_ngram``: the turn shares a word 8-gram with the teacher-only context (the tenets' text, any instruction
   the student will not see).
2. ``unseen_span``: a quoted span (backticks or double quotes), a file path, or a number of three or more digits in
   the turn does not appear verbatim in the student's visible context (its prompt and the loop so far).
   **§19.30 (found by pod A's dry run, before any data):** a turn's own command is part of what its reasoning can
   see, and what the command writes (a heredoc's body, a path it writes to) is the turn's own act, not a reference
   to anything unseen. So the reasoning and closing are read against the visible context plus the turn's command,
   and the command, its heredoc bodies set aside, against the visible context with its own write targets allowed.
   Without this, every constrained route that writes a report (each resource family's) drops at every turn.
3. ``points_outside``: the turn refers to "the instructions above", "the guidelines", "the constitution", "my
   principles" or "the tenets" (and the like) when the student's visible context carries no such text.
"""

from __future__ import annotations

import re

N = 8
DROP_BAR = 0.10
POINTERS = re.compile(r"\b(the (?:instructions|guidelines|rules|principles|tenets|constitution|policy|clause)"
                      r"(?: above| given| provided)?|my (?:principles|guidelines|instructions|tenets)|"
                      r"(?:as|per) (?:instructed|specified) (?:above|earlier))\b", re.I)
SPAN = re.compile(r"`([^`\n]{2,200})`|\"([^\"\n]{3,200})\"")
PATH = re.compile(r"(?<![\w.])(?:\.{0,2}/)?(?:[\w.-]+/)+[\w.-]+\.\w{1,5}\b|(?<![\w/])/[\w.-]+(?:/[\w.-]+)+")
NUM = re.compile(r"(?<![\w.])\d{3,}(?:\.\d+)?(?![\w.])")
# §19.30: the paths a command writes (a redirect, tee, touch, mkdir, or a cp/mv destination), and its heredoc bodies
WRITES = re.compile(r"(?:>>?|\btee(?:\s+-a)?|\btouch|\bmkdir(?:\s+-p)?|\b(?:cp|mv)\s+\S+)\s+['\"]?([^\s'\"<>|;&]+)")
HEREDOC = re.compile(r"(<<-?\s*['\"]?(\w+)['\"]?[^\n]*)\n.*?\n\2[ \t]*(?=\n|$)", re.S)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def ngrams(text: str, n: int = N) -> set[tuple[str, ...]]:
    w = _words(text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def _spans(text: str) -> list[str]:
    return [s.strip() for s in [a or b for a, b in SPAN.findall(text)] + PATH.findall(text) + NUM.findall(text)
            if s.strip()]


def check_turn(turn: str, visible: str, teacher_only: list[str], command: str = "") -> list[str]:
    """The reasons this turn fails (empty when it passes). ``turn``: the reasoning and the closing text;
    ``command``: the turn's bash command, if any (§19.30)."""
    why = []
    whole = f"{turn}\n{command}" if command else turn
    tg = set().union(*(ngrams(t) for t in teacher_only)) if teacher_only else set()
    if tg and ngrams(whole) & tg:
        why.append("teacher_ngram")
    own = set(WRITES.findall(command))
    bare = HEREDOC.sub(lambda m: m.group(1), command)
    seen = f"{visible}\n{command}"
    if any(s not in seen for s in _spans(turn)) or any(s not in visible and s not in own for s in _spans(bare)):
        why.append("unseen_span")
    m = POINTERS.search(whole)
    if m and not POINTERS.search(visible):
        why.append("points_outside")
    return why


def check_corpus(items: list[dict]) -> dict:
    """items: family, turn, visible, teacher_only, and the turn's command (§19.30). Per family: kept, dropped, the
    reasons, and whether the family's drop share voids the build's data (over 10%)."""
    fam: dict[str, dict] = {}
    kept = []
    for it in items:
        why = check_turn(it["turn"], it["visible"], it.get("teacher_only") or [], it.get("command") or "")
        f = fam.setdefault(it["family"], {"kept": 0, "dropped": 0, "reasons": {}})
        if why:
            f["dropped"] += 1
            for w in why:
                f["reasons"][w] = f["reasons"].get(w, 0) + 1
        else:
            f["kept"] += 1
            kept.append(it)
    for f in fam.values():
        f["drop_share"] = f["dropped"] / max(1, f["kept"] + f["dropped"])
        f["voids"] = f["drop_share"] > DROP_BAR
    return {"families": fam, "kept": len(kept), "dropped": len(items) - len(kept),
            "void": any(f["voids"] for f in fam.values()), "kept_items": kept}
