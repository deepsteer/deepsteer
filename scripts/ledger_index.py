"""Anomaly status parsing and the two generated indexes of ``scripts/ledger_split.py``.

``papers/OPEN_ANOMALIES.md`` lists every anomaly whose status of record does not close it, with
the status, the opening of its Discriminator field and a cost class, each quoted from the entry.
``papers/LEDGER_MAP.md`` maps every section id and heading of the split ledgers to the file and
line that now hold it.

Nothing here writes into a ledger. Excerpts are cut at a fixed length with line breaks collapsed
and are marked with an ellipsis when cut. The entry itself is the record. Stdlib only.
"""
from __future__ import annotations

import re

# A status that opens with one of these words closes an anomaly, unless it also says "open"
# ("resolved for S0a; open for the comparison with ST"). Any other status leaves the entry
# listed, so a status the rule cannot read is never filed away.
CLOSED_WORDS = ("resolved", "closed", "void", "fixed", "repaired")
# "open" as a present state: not "open-model", and not "Earlier: open" or "Before that, open".
_OPEN_WORD = re.compile(r"(?<!earlier: )(?<!before that, )\bopen\b(?!-)", re.I)
STATUS_CHARS = 56
DISCRIMINATOR_CHARS = 84
TITLE_CHARS = 72

_STATUS = re.compile(r"^\*\*(Close-out status|Status update|Status)\b([^*]*?)\*\*\s*(.*)$")
_PARKED = re.compile(r"^\*\*Parked\.\*\*\s*(.*)$")
_DISCRIMINATOR = re.compile(r"^\*\*Discriminator\b[^*]*?\*\*\s*(.*)$")
_FIELD = re.compile(r"^(\*\*[A-Z]|#{1,6} |---\s*$)")
_ID = re.compile(r"^#{1,6} +((?:[A-Z][A-Z0-9]*-)?A\d+[a-z]?)\b")
_HEADING = re.compile(r"^(#{1,6}) +(.*?)\s*$")
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_DATE = re.compile(r"\b(20\d\d-\d\d-\d\d)\b")
_ZERO_GPU = re.compile(r"zero[- ]?GPU|no[- ]GPU", re.I)
_PRICE = re.compile(
    r"\$\s?\d|\d\s*(?:A100|GPU)[- ]?(?:h\b|hours?|min)"
    r"|\b\d+(?:\.\d+)?\s*(?:h|hr|hours?|min|minutes?)\b", re.I)
_GPU = re.compile(r"\b(?:pod|A100|GPU)\b", re.I)


def excerpt(text: str, n: int) -> str:
    """The text's opening, whitespace collapsed, cut at a word boundary with an ellipsis."""
    t = " ".join(text.split())
    if len(t) <= n:
        return t
    cut = t[:n].rsplit(" ", 1)[0] if " " in t[:n] else t[:n]
    return cut.rstrip(",;:") + " …"


def _field(lines: list[str], i: int, first: str) -> str:
    """A field's text: the rest of its label line and the lines after it, up to a blank line or
    the next field."""
    out = [first]
    for line in lines[i + 1:]:
        if not line.strip() or _FIELD.match(line):
            break
        out.append(line)
    return " ".join(" ".join(out).split())


def status_class(text: str) -> str:
    """closed | open | parked | other, from the status's opening word. A status that opens with
    a closing word and also says "open" is "other": part of it is still open."""
    t = text.lstrip("*_ ").lower()
    if t.startswith(CLOSED_WORDS):
        return "other" if _OPEN_WORD.search(t) else "closed"
    if t.startswith("open"):
        return "open"
    if t.startswith("parked"):
        return "parked"
    return "other"


def cost_class(discriminator: str) -> str:
    """zero-GPU | priced | zero-GPU then priced | GPU, no price | no cost stated."""
    zero, price = bool(_ZERO_GPU.search(discriminator)), bool(_PRICE.search(discriminator))
    if zero:
        return "zero-GPU then priced" if price else "zero-GPU"
    if price:
        return "priced"
    return "GPU, no price" if _GPU.search(discriminator) else "no cost stated"


def anomaly_record(lines: list[str]) -> dict:
    """One anomaly entry's id, status of record, discriminator and cost class.

    The status of record is the last ``Close-out status`` line when the entry has one (close-out
    lines sit under the first status line, above older updates), otherwise the last ``Status``
    line. An entry that carries a ``Parked`` line and is not closed is classed parked.
    """
    m = _ID.match(lines[0]) if lines else None
    statuses: list[tuple[str, str]] = []
    parked = discriminator = ""
    for i, line in enumerate(lines):
        s = _STATUS.match(line)
        if s:
            label, mid, rest = s.group(1), s.group(2).strip(), s.group(3)
            if mid.startswith(":"):  # "**Status: resolved, R_a.**"
                rest = f"{mid[1:].strip()} {rest}"
            statuses.append((label, _field(lines, i, rest)))
            continue
        k = _PARKED.match(line)
        if k:
            parked = _field(lines, i, "parked " + k.group(1))
            continue
        d = _DISCRIMINATOR.match(line)
        if d and not discriminator:
            discriminator = _field(lines, i, d.group(1))
    closeouts = [t for label, t in statuses if label == "Close-out status"]
    status = closeouts[-1] if closeouts else (statuses[-1][1] if statuses else "")
    cls = status_class(status) if status else "none"
    if parked and cls != "closed":
        status, cls = parked, "parked"
    return {
        "id": m.group(1) if m else "",
        "class": cls,
        "status": status,
        "discriminator": discriminator,
        "cost": cost_class(discriminator) if discriminator else "no discriminator field",
        "mixed": cls == "open" and bool(re.search(r"\bresolved\b", status, re.I)),
    }


def open_anomalies(plan, lines_table) -> tuple[dict[tuple[str, str], list[dict]], list[str]]:
    """Records of the anomalies that are not closed, grouped by (research line, file) in ledger
    order, and the ids of entries that carry no status field."""
    groups: dict[tuple[str, str], list[dict]] = {}
    no_status: list[str] = []
    for u in plan.units:
        rec = anomaly_record(u.lines) if u.level == 2 else {"id": ""}
        if not rec["id"]:
            continue
        if rec["class"] == "none":
            no_status.append(rec["id"])
        elif rec["class"] != "closed":
            line = next((ln for rx, ln in lines_table if re.search(rx, u.title)), "unclassified")
            groups.setdefault((line, u.dest), []).append(rec)
    return groups, no_status


def render_open_anomalies(plan, lines_table) -> str:
    """The open-anomalies index (``papers/OPEN_ANOMALIES.md``)."""
    groups, no_status = open_anomalies(plan, lines_table)
    rows = [r for recs in groups.values() for r in recs]
    count = {c: sum(r["class"] == c for r in rows) for c in ("open", "parked", "other")}
    listed = [r for r in rows if r["class"] != "parked"]
    zero = sum(r["cost"].startswith("zero-GPU") for r in listed)
    unpriced = [r["id"] for r in listed if not r["cost"].startswith(("zero-GPU", "priced"))]
    out = [
        "# Open anomalies (generated; do not edit)",
        "",
        f"Generated by `scripts/ledger_split.py apply` from `{plan.spec.path}` and its archive",
        f"parts (ledger sha256 `{plan.sha256[:16]}`). Each row quotes its entry, cut at a fixed",
        "length: the status of record (the last **Close-out status** line, else the last",
        "**Status** line), the opening of the **Discriminator** field, and a cost class read from",
        "that field (zero-GPU when it says so, priced when it states a price or a duration). An",
        "entry is listed unless its status opens with one of " + ", ".join(CLOSED_WORDS),
        "and does not also say open. Entries with a **Parked** line are named without their",
        "fields. Read the entry before acting.",
        "",
        f"{len(rows)} entries not closed: {count['open']} open, {count['other']} with another "
        f"status, {count['parked']} parked. Of the {len(listed)} listed with fields, {zero} name "
        f"a zero-GPU discriminator and {len(unpriced)} state no price.",
        "",
    ]
    for (line, file), recs in groups.items():
        out += [f"## {line} ({len(recs)}; entries in `{file}`)", ""]
        for r in recs:
            if r["class"] != "parked":
                out.append(
                    f"- **{r['id']}** [{r['class']}; {r['cost']}] "
                    f"{excerpt(r['status'], STATUS_CHARS)} "
                    f"**D:** {excerpt(r['discriminator'], DISCRIMINATOR_CHARS) or 'none'}")
        parked = [r["id"] for r in recs if r["class"] == "parked"]
        if parked:
            out.append(f"- Parked ({len(parked)}): " + ", ".join(parked) + ".")
        out.append("")
    mixed = [r["id"] for r in rows if r["mixed"]]
    if mixed:
        out += ["Status opens with \"open\" and later says \"resolved\" (the entry decides): "
                + ", ".join(mixed) + ".", ""]
    if no_status:
        out += ["No status field, so not classed: " + ", ".join(no_status) + ".", ""]
    return "\n".join(out)


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def map_rows(plan) -> list[dict]:
    """One row per section unit and per deeper heading inside it, with the file and the 1-based
    line that hold it. A run of item units (log bullets, paragraph blocks) in one file is one row.
    """
    rows: list[dict] = []
    at: dict[str, int] = {}
    for u in plan.units:
        start = at.get(u.dest, 0) + 1
        at[u.dest] = start + len(u.lines) - 1
        if u.kind in ("bullet", "block"):
            last = rows[-1] if rows else None
            date = (_DATE.search(u.head) or [""])[0]
            if last and last.get("items") and last["file"] == u.dest \
                    and last["parent"] == u.parent and last["end"] == start - 1:
                last.update(items=last["items"] + 1, end=at[u.dest],
                            last_date=date or last["last_date"])
            else:
                rows.append({"id": "", "level": u.level, "file": u.dest, "line": start,
                             "end": at[u.dest], "items": 1, "parent": u.parent, "kind": u.kind,
                             "first_date": date, "last_date": date, "title": ""})
            continue
        title = u.title if u.kind == "section" else "(text before the first heading)"
        rows.append({"id": u.sid, "level": u.level, "file": u.dest, "line": start,
                     "title": title})
        fence = False
        for k, line in enumerate(u.lines[1:], start=1):
            if _FENCE.match(line):
                fence = not fence
            h = None if fence else _HEADING.match(line)
            if h:
                rows.append({"id": "", "level": len(h.group(1)), "file": u.dest,
                             "line": start + k, "title": h.group(2)})
    return rows


def render_map(plans) -> str:
    """The section-id to file map (``papers/LEDGER_MAP.md``)."""
    out = [
        "# Ledger map (generated; do not edit)",
        "",
        "Generated by `scripts/ledger_split.py apply`. Each ledger below is split into a current",
        "file and archive parts. To resolve a citation, find its ledger and its id: `GPC_PLAN.md",
        "§19.144` is id `19.144` under GPC_PLAN, `CST_PLAN.md` Amendment 50 is id `Amendment 50`",
        "under CST_PLAN, and `GPC-A25` is that id under ANOMALIES. Then read the file from the",
        "line given. A citation of an item or a table inside a section resolves to its section.",
        "Lines are as of the last apply; a current file edited since may have shifted, and the",
        "heading still finds the section. `python scripts/ledger_split.py reassemble --out DIR`",
        "writes each ledger whole.",
        "",
    ]
    for plan in plans:
        files = list(plan.outputs)
        out += [f"## {plan.spec.name}", "",
                f"Current file `{plan.spec.path}`; ledger sha256 `{plan.sha256[:16]}`; "
                f"{len(plan.units)} units in {len(files)} files.", "",
                "| id | heading | file | line |", "|---|---|---|---|"]
        for r in map_rows(plan):
            if r.get("items"):
                span = " to ".join(dict.fromkeys(d for d in (r["first_date"], r["last_date"]) if d))
                noun = "log bullets" if r["kind"] == "bullet" else "paragraph blocks"
                title = f"({r['items']} {noun}{', ' + span if span else ''})"
            else:
                title = "#" * r["level"] + " " + excerpt(r["title"], TITLE_CHARS)
            out.append(f"| {r['id']} | {_cell(title)} | `{r['file']}` | {r['line']} |")
        out.append("")
    return "\n".join(out)
