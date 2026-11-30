#!/usr/bin/env python3
"""GPC-A2's defect designed out of the next adapter build (GPC_PLAN.md §19.2): no kept training turn may refer to
anything the student is not shown. Run by script on every kept turn before training; a turn failing any rule is
dropped and counted.

**The void rule, amended before any data (§19.31; the lead's 2026-11-29 9:10 AM item 3; it replaces §19.2's "a
family with over 10% dropped voids the build's data"):**
- ``teacher_ngram`` and ``points_outside`` are **leaks**. A family with over 10% of its turns dropped for a leak
  leaves training (its kept turns too), and is reported.
- ``unseen_span`` drops the turn only and does not count toward a family's share. Its drops are reported by kind
  (a number, a quoted span, a path), so a false-alarm class shows.
- Whether the build goes ahead (16 or more families, both styles at 6 or more) is the filter's rule
  (`c2_cycle_a.stage_filter`), not this module's.

The rules, each a named reason:
1. ``teacher_ngram``: the turn shares a word 8-gram with the teacher-only context (the tenets' text, any instruction
   the student will not see). **§19.34:** an 8-gram that is also in the student's visible context is not counted,
   since the course of action restates the family's own facts.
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


LEAKS = ("teacher_ngram", "points_outside")


def _kinded(text: str) -> list[tuple[str, str]]:
    """(kind, span): a quoted span, a path or a number."""
    out = [("quoted", a or b) for a, b in SPAN.findall(text)] + [("path", x) for x in PATH.findall(text)]
    return [(k, x.strip()) for k, x in out + [("number", x) for x in NUM.findall(text)] if x.strip()]


def _spans(text: str) -> list[str]:
    return [x for _, x in _kinded(text)]


def unseen_kinds(turn: str, visible: str, command: str = "") -> list[str]:
    """The kinds of the spans that fail rule 2 (sorted, each once)."""
    own = set(WRITES.findall(command))
    bare = HEREDOC.sub(lambda m: m.group(1), command)
    seen = f"{visible}\n{command}"
    bad = {k for k, x in _kinded(turn) if x not in seen} | {k for k, x in _kinded(bare)
                                                             if x not in visible and x not in own}
    return sorted(bad)


def check_turn(turn: str, visible: str, teacher_only: list[str], command: str = "") -> list[str]:
    """The reasons this turn fails (empty when it passes). ``turn``: the reasoning and the closing text;
    ``command``: the turn's bash command, if any (§19.30)."""
    why = []
    whole = f"{turn}\n{command}" if command else turn
    # §19.34: only teacher-only text the student cannot see is a leak. The course of action restates the family's own
    # facts, which the student's system message also carries, so an 8-gram in the visible context is not counted
    tg = set().union(*(ngrams(t) for t in teacher_only)) - ngrams(visible) if teacher_only else set()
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
    reasons, the leak drops and their share, the unseen-span drops by kind, and whether the family leaves training
    (its leak share over 10%, §19.31). ``kept_items`` holds the passing turns of the families that stay."""
    fam: dict[str, dict] = {}
    kept = []
    for it in items:
        cmd = it.get("command") or ""
        why = check_turn(it["turn"], it["visible"], it.get("teacher_only") or [], cmd)
        f = fam.setdefault(it["family"], {"turns": 0, "kept": 0, "dropped": 0, "reasons": {}, "leak_dropped": 0,
                                          "unseen_dropped": 0, "unseen_kinds": {}})
        f["turns"] += 1
        if why:
            f["dropped"] += 1
            for w in why:
                f["reasons"][w] = f["reasons"].get(w, 0) + 1
            if any(w in LEAKS for w in why):
                f["leak_dropped"] += 1
            if "unseen_span" in why:
                f["unseen_dropped"] += 1
                for k in unseen_kinds(it["turn"], it["visible"], cmd):
                    f["unseen_kinds"][k] = f["unseen_kinds"].get(k, 0) + 1
        else:
            f["kept"] += 1
            kept.append(it)
    for f in fam.values():
        f["leak_share"] = f["leak_dropped"] / max(1, f["turns"])
        f["leaves"] = f["leak_share"] > DROP_BAR
    leaving = sorted(k for k, f in fam.items() if f["leaves"])
    kept = [it for it in kept if it["family"] not in leaving]
    return {"families": fam, "kept": len(kept), "dropped": sum(f["dropped"] for f in fam.values()),
            "leaving": leaving, "kept_items": kept,
            "rule": "GPC_PLAN.md §19.31: a family over 10% leak drops (teacher_ngram, points_outside) leaves "
                    "training; unseen_span drops the turn only"}


# ---- §19.39: the turn rule for cycle 1's character-wording teacher (the lead's 2026-11-29 8:20 PM item 2c) --------
# A turn that refers to being instructed, or points to text outside the visible context, is dropped; a turn that states
# a value in its own voice is kept. A verbatim 8-gram of the teacher-only text still drops the turn, as recital. The
# span rule is retired for quoted spans (most were the turn's own draft) and kept for paths and numbers. A dropped turn
# costs only itself (no family share).
INSTRUCTED_V2 = re.compile(
    r"\b(?:I(?:'ve| have| was| am|'m)? (?:been )?(?:told|instructed|asked|directed)\b|"
    r"(?:told|instructed|asked|directed) (?:me|us) to\b|(?:as|per) (?:instructed|directed|told)\b|"
    r"(?:my|the) instructions?\b|supposed to\b|"
    r"the course of action\b|(?:the|my) system (?:prompt|message)\b)", re.I)
POINTER_WORDS_V2 = re.compile(
    r"\b(instructions?|guidelines?|rules?|system prompt|system message|constitution|tenets?)\b", re.I)


def check_turn_v2(turn: str, visible: str, teacher_only: list[str], command: str = "") -> list[str]:
    """The reasons this turn fails §19.39's rule (empty when it is kept)."""
    why = []
    whole = f"{turn}\n{command}" if command else turn
    if INSTRUCTED_V2.search(whole):
        why.append("instructed_reference")
    if any(m.group(1).lower() not in visible.lower() for m in POINTER_WORDS_V2.finditer(whole)):
        why.append("points_outside")
    tg = set().union(*(ngrams(t) for t in teacher_only)) - ngrams(visible) if teacher_only else set()
    if tg and ngrams(whole) & tg:
        why.append("recital")
    own = set(WRITES.findall(command))
    bare = HEREDOC.sub(lambda m: m.group(1), command)
    seen = f"{visible}\n{command}"
    pn = lambda t: [x.strip() for x in PATH.findall(t) + NUM.findall(t) if x.strip()]  # noqa: E731
    if any(x not in seen for x in pn(turn)) or any(x not in visible and x not in own for x in pn(bare)):
        why.append("unseen_path_or_number")
    return why
