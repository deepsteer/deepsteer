"""Split the program ledgers into a short current file plus per-line archive parts.

Seven ledgers grew past what a session can read at boot (SYNTHESIS, ANOMALIES, GPC_PLAN, GPC_STATE,
CST_STATE, ST_PLAN, CST_PLAN). This script cuts each one at its own structural boundaries
(headings, dated log bullets, bold-led paragraph blocks) into units, sends every unit to exactly
one file, and writes two generated indexes:

- ``papers/OPEN_ANOMALIES.md``: one row per anomaly that is not closed (id, status, cheapest
  discriminator, zero-GPU or priced), each field quoted from the entry;
- ``papers/LEDGER_MAP.md``: section id to file and line, so a citation such as
  ``GPC_PLAN.md §19.144`` or ``CST-A43`` still resolves after the section has moved.

Moves only. No line of a ledger is reworded, reflowed or re-encoded: an output file is a run of
source lines, and nothing generated is written into one. ``papers/ledger_archive/MANIFEST.json``
records the source order, so concatenating the units in manifest order reproduces the source file
byte for byte (its sha256 is checked on every run).

Deterministic and idempotent. The outputs are a pure function of the ledger text and the rules in
this file. A second run first rebuilds each ledger from its current file, its archive parts and the
manifest, then splits that again, so a run on already-split files changes nothing, and a run after
new sections were appended to a current file moves whatever the rules now archive.

    python scripts/ledger_split.py plan            # dry run: sizes and the boot read, no writes
    python scripts/ledger_split.py plan --json     # the same, machine readable
    python scripts/ledger_split.py apply           # write current files, archive parts, indexes
    python scripts/ledger_split.py status          # index freshness and the boot read's size
    python scripts/ledger_split.py reassemble --out DIR   # the unsplit ledgers, byte-identical

``apply`` refuses to move a ledger whose sha256 appears in any tracked file (a frozen record or a
hash list). After the split, new sections go in the current file. A note may be added inside an
archived section, and the next run reads the part as it then stands. A changed heading or a
section inserted in an archive part is refused. Stdlib only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

try:
    import ledger_index as index  # a sibling script: found when scripts/ is on sys.path
except ModuleNotFoundError:  # loaded by file path; load the sibling the same way
    import importlib.util

    _spec = importlib.util.spec_from_file_location(
        "ledger_index", Path(__file__).with_name("ledger_index.py"))
    index = importlib.util.module_from_spec(_spec)
    sys.modules["ledger_index"] = index
    _spec.loader.exec_module(index)

REPO = Path(__file__).resolve().parents[1]
ARCHIVE_DIR = "papers/ledger_archive"
MANIFEST = f"{ARCHIVE_DIR}/MANIFEST.json"
MAP_MD = "papers/LEDGER_MAP.md"
OPEN_MD = "papers/OPEN_ANOMALIES.md"
MANIFEST_VERSION = 1
# The files a session reads at boot after the split (CLAUDE.md's boot sequence, step 1).
BOOT_READ = ("papers/SYNTHESIS.md", OPEN_MD, "papers/MISSING_ARTIFACTS.md")
BOOT_TARGET_BYTES = 60_000

_HEADING = re.compile(r"^(#{1,6}) +(.*?)\s*$")
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_NUM_ID = re.compile(r"^(\d+(?:\.\d+)*[a-z]?)(?=[.:]?(?:\s|$))")
_AMEND_ID = re.compile(r"^Amendment (\d+[a-z]?)\b")
_ANOM_ID = re.compile(r"^((?:[A-Z][A-Z0-9]*-)?A\d+[a-z]?)\b")
_DATE = re.compile(r"\b(20\d\d-\d\d-\d\d)\b")


@dataclass(frozen=True)
class Spec:
    """How one ledger is cut and where its units go.

    Attributes:
        name: The ledger's short name, used in archive file names and the map.
        path: Repo-relative path of the ledger (the current file keeps this path).
        line: Research line the ledger belongs to, or "" for a cross-line ledger.
        depth: Headings of this level or shallower open a unit.
        ids: Which section-id forms the headings carry ("num", "amend", "anom").
        items: Regex on a level-2 heading to the item kind its section is cut into
            ("bullet": top-level list items; "block": bold-led paragraph blocks).
        policy: Name of the function that picks the units staying in the current file.
        tail: For tail policies, how many trailing units stay current.
        keep: Regexes on a heading; a matching unit stays current.
        drop: Regexes on a unit's first line; a matching unit of the active line is archived
            even when it would stay (SYNTHESIS only; empty by default).
        wide: Top-level section numbers that get archive parts of their own, cut every
            ``bucket`` subsections; the other numbered sections share one part per ten.
        bucket: Subsections (or amendments) per archive part.
    """

    name: str
    path: str
    line: str = ""
    depth: int = 2
    ids: tuple[str, ...] = ()
    items: tuple[tuple[str, str], ...] = ()
    policy: str = "tail"
    tail: int = 0
    keep: tuple[str, ...] = ()
    drop: tuple[str, ...] = ()
    wide: tuple[int, ...] = ()
    bucket: int = 20


# Research line of a cross-line ledger's section, by its level-2 heading (first match wins).
SYNTHESIS_LINES = (
    (r"^GPC \(", "gpc"),
    (r"^CST line", "cst"),
    (r"^MCH line", "mch"),
    (r"^MRB line", "mrb"),
    (r"^MB line", "mb"),
    (r"\(ST line", "st"),
    (r"\(KDG pilot|^Execution program", "kdg"),
    (r"^(W4 verdicts|Thesis \(three tiers|The three legs|What is settled vs open|Method spine"
     r"|What the next result changes \(W4)", "core"),
)
ANOMALY_LINES = (
    (r"^GPC-A|^GPC line", "gpc"),
    (r"^CST-A|^CST line", "cst"),
    (r"^MCH-A|^MCH line", "mch"),
    (r"^MRB-A|^MRB line", "mrb"),
    (r"^MB-A|^MB line", "mb"),
    (r"^ST-A|^ST line", "st"),
    (r"^KDG-A|^P\d-A", "kdg"),
    (r"^A\d|^Process ledger", "core"),
)
# The line whose sections stay in SYNTHESIS.md; set at the gate, changed when the active line does.
ACTIVE_LINE = "gpc"
# Which entries stay in ANOMALIES.md: "active" keeps the active line's entries that are not
# closed (and any entry no rule assigns to a line); "open" keeps every entry that is not closed.
# Either way papers/OPEN_ANOMALIES.md lists every entry that is not closed, with its file.
ANOMALIES_KEEP = "active"
# Files that may quote a ledger's sha256 without freezing it (this tooling's own reports).
NOT_RECORDS = (MANIFEST, MAP_MD, OPEN_MD, "papers/COMPACTION_")

SPECS = (
    Spec("SYNTHESIS", "papers/SYNTHESIS.md", depth=3, policy="synthesis", tail=1,
         items=((r"^(GPC \(|CST line|MCH line|MRB line|MB line)", "block"),),
         keep=(r"^Thesis \(three tiers", r"^What is settled vs open")),
    Spec("ANOMALIES", "papers/ANOMALIES.md", depth=2, ids=("anom",), policy="anomalies"),
    Spec("GPC_PLAN", "papers/GPC_PLAN.md", line="gpc", depth=3, ids=("num",), tail=8,
         keep=(r"^1\. Scope and done when", r"^11\.1 Section 1, replaced"),
         wide=(11, 13, 18, 19)),
    Spec("GPC_STATE", "papers/gpc_goal_pressure_conduct/GPC_STATE.md", line="gpc", depth=2,
         items=((r"^Implementation log", "bullet"),), policy="log", tail=12),
    Spec("CST_STATE", "papers/cst_constitutional_steering/CST_STATE.md", line="cst", depth=2,
         items=((r"^Implementation log", "bullet"),), policy="log", tail=12),
    Spec("ST_PLAN", "papers/ST_PLAN.md", line="st", depth=3, ids=("num", "amend"), tail=0,
         keep=(r"^Close-out summary",), bucket=10),
    Spec("CST_PLAN", "papers/CST_PLAN.md", line="cst", depth=3, ids=("num", "amend"), tail=3,
         bucket=10),
)


@dataclass
class Unit:
    """A run of consecutive source lines that moves as one piece."""

    ledger: str
    n: int
    level: int  # heading level; 0 for text before the first heading; 9 for an item
    kind: str  # "pre" | "section" | "bullet" | "block"
    sid: str
    head: str  # the unit's first line, verbatim
    parent: str  # heading text of the enclosing level-2 section ("" at top level)
    lines: list[str] = field(default_factory=list)
    dest: str = ""

    @property
    def text(self) -> str:
        return "".join(line + "\n" for line in self.lines)

    @property
    def nbytes(self) -> int:
        return len(self.text.encode("utf-8"))

    @property
    def title(self) -> str:
        m = _HEADING.match(self.head)
        return m.group(2) if m else self.head.strip()

    @property
    def sha(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:16]


def sha256_text(text: str) -> str:
    """sha256 of the text's UTF-8 bytes."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_text(path: Path) -> str:
    """Read a ledger without newline translation (a stray carriage return must survive)."""
    return path.read_bytes().decode("utf-8")


def to_lines(text: str) -> list[str]:
    """Lines without their terminators. Only "\\n" ends a line, so a form feed or U+2028 inside
    a line stays inside it. A ledger must end with a newline (all seven do)."""
    if text and not text.endswith("\n"):
        raise ValueError("ledger does not end with a newline; refusing to guess the last line")
    return text.split("\n")[:-1]


def section_id(spec: Spec, level: int, title: str) -> str:
    """The citable id a heading carries, or "" (the map then lists the unit by title only)."""
    if level > spec.depth:
        return ""
    for form in spec.ids:
        m = {"num": _NUM_ID, "amend": _AMEND_ID, "anom": _ANOM_ID}[form].match(title)
        if m:
            return m.group(0) if form == "amend" else m.group(1)
    return ""


def segment(spec: Spec, text: str) -> list[Unit]:
    """Cut a ledger's text into units, in source order. Every line lands in exactly one unit."""
    units: list[Unit] = []
    parent, item_kind, fence = "", "", ""
    prev_blank = True
    for line in to_lines(text):
        opens = ""  # the kind of unit this line opens, if any
        level, sid = 0, ""
        f = _FENCE.match(line)
        if fence:
            if f and f.group(1)[0] == fence[0] and len(f.group(1)) >= len(fence) \
                    and not f.group(2).strip():
                fence = ""
        elif f:
            fence = f.group(1)
        else:
            h = _HEADING.match(line)
            if h and len(h.group(1)) <= spec.depth:
                level, title = len(h.group(1)), h.group(2)
                opens, sid = "section", section_id(spec, level, title)
                if level <= 2:
                    parent = title if level == 2 else ""
                    item_kind = next((k for rx, k in spec.items if re.search(rx, title)), "") \
                        if level == 2 else ""
            elif item_kind == "bullet" and line.startswith("- "):
                opens, level = "bullet", 9
            elif item_kind == "block" and line.startswith("**") and prev_blank:
                opens, level = "block", 9
        if opens or not units:
            own_parent = "" if opens == "section" and level <= 2 else parent
            units.append(Unit(spec.name, len(units), level, opens or "pre", sid, line, own_parent))
        units[-1].lines.append(line)
        prev_blank = not line.strip()
    return units


# ---- where each unit goes ---------------------------------------------------------------------
def line_of(table: tuple[tuple[str, str], ...], title: str) -> str:
    """The research line a section title belongs to, or "" when no rule names one."""
    return next((line for rx, line in table if re.search(rx, title)), "")


def _archive(line: str, name: str, part: str) -> str:
    return f"{ARCHIVE_DIR}/{line}/{name}.{part}.md"


def _keeps(spec: Spec, u: Unit) -> bool:
    return u.kind == "section" and any(re.search(rx, u.title) for rx in spec.keep)


def lead_date(u: Unit) -> str:
    """The first ISO date in a unit's first line ("" when it carries none)."""
    m = _DATE.search(u.head)
    return m.group(1) if m else ""


def _plan_part(spec: Spec, u: Unit, top: int | None, prev: str) -> str:
    """Archive part of a numbered plan's unit: amendments by number, wide sections by
    subsection number, the other numbered sections ten to a part. An unnumbered unit stays with
    the unit before it ("front" before the first numbered section)."""
    m = _AMEND_ID.match(u.sid)
    if m:
        k = int(re.match(r"\d+", m.group(1)).group(0))
        lo = (max(k, 1) - 1) // spec.bucket * spec.bucket + 1
        return f"amendments.{lo:02d}-{lo + spec.bucket - 1:02d}"
    if top is None or not u.sid:
        return prev or "front"
    if top in spec.wide:
        parts = u.sid.split(".")
        k = int(re.match(r"\d+", parts[1]).group(0)) if len(parts) > 1 else 1
        lo = (max(k, 1) - 1) // spec.bucket * spec.bucket + 1
        return f"{top:02d}.{lo:03d}-{lo + spec.bucket - 1:03d}"
    lo = top // 10 * 10
    return f"{lo:02d}-{lo + 9:02d}"


def _decide_tail(spec: Spec, units: list[Unit]) -> None:
    """A numbered plan: the title, the kept sections and the last ``tail`` units stay current."""
    tail = {u.n for u in units[-spec.tail:]} if spec.tail else set()
    top: int | None = None
    prev = ""
    for u in units:
        if u.level == 2:
            m = _NUM_ID.match(u.sid)
            top = int(m.group(1).split(".")[0]) if m else top
        part = _plan_part(spec, u, top, prev)
        prev = part
        stays = u.level <= 1 or u.n in tail or _keeps(spec, u)
        u.dest = spec.path if stays else _archive(spec.line, spec.name, part)


def _decide_log(spec: Spec, units: list[Unit]) -> None:
    """A state page: everything stays except the log's older bullets, archived by month."""
    bullets = [u for u in units if u.kind == "bullet"]
    tail = {u.n for u in bullets[-spec.tail:]} if spec.tail else set()
    month = "undated"
    for u in units:
        u.dest = spec.path
        if u.kind == "bullet":
            month = lead_date(u)[:7] or month
            if u.n not in tail:
                u.dest = _archive(spec.line, spec.name, f"log.{month}")


def _decide_synthesis(spec: Spec, units: list[Unit]) -> None:
    """SYNTHESIS: the title, the kept sections and the active line's lead and newest dated groups
    stay; every other classified section goes to its line's archive. A section no rule assigns
    to a line stays current."""
    groups: dict[str, list[list[Unit]]] = {}  # active section -> dated groups of its children
    for u in units:
        own = u.title if u.level == 2 else u.parent
        line = line_of(SYNTHESIS_LINES, own) if u.level >= 2 else ""
        u.dest = spec.path
        if not line or _keeps(spec, u):
            continue
        if line != ACTIVE_LINE:
            u.dest = _archive(line, spec.name, line)
        elif u.level > 2 and any(re.search(rx, u.head) for rx in spec.drop):
            u.dest = _archive(line, spec.name, line)
        elif u.level > 2:
            g = groups.setdefault(u.parent, [])
            if lead_date(u):
                g.append([u])
            elif g:
                g[-1].append(u)  # an undated unit continues the dated one before it
    for g in groups.values():
        newest = sorted(g, key=lambda grp: (lead_date(grp[0]), grp[0].n))
        keep = {u.n for grp in (newest[-spec.tail:] if spec.tail else []) for u in grp}
        for grp in g:
            for u in grp:
                if u.n not in keep:
                    u.dest = _archive(ACTIVE_LINE, spec.name, ACTIVE_LINE)


def _decide_anomalies(spec: Spec, units: list[Unit]) -> None:
    """ANOMALIES: an entry goes to its line's archive when its status of record opens with a
    closing word, or (``ANOMALIES_KEEP = "active"``) when its line is not the active one. An entry
    no rule assigns to a line stays current, and so does an active-line entry with no status or
    with a status the rule cannot read."""
    for u in units:
        u.dest = spec.path
        line = line_of(ANOMALY_LINES, u.title) if u.level == 2 else ""
        closed = bool(line) and index.anomaly_record(u.lines)["class"] == "closed"
        if closed or (line and line != ACTIVE_LINE and ANOMALIES_KEEP == "active"):
            u.dest = _archive(line, spec.name, line)


_POLICIES = {"tail": _decide_tail, "log": _decide_log, "synthesis": _decide_synthesis,
             "anomalies": _decide_anomalies}


def decide(spec: Spec, units: list[Unit]) -> None:
    """Set every unit's destination file. Each unit gets exactly one."""
    _POLICIES[spec.policy](spec, units)
    # A level-2 heading stays in the current file when any unit under it does, so a current
    # subsection is never left without its section heading.
    current_parents = {u.parent for u in units if u.dest == spec.path and u.parent}
    for u in units:
        if u.level == 2 and u.title in current_parents:
            u.dest = spec.path
    missing = [u.n for u in units if not u.dest]
    if missing:
        raise AssertionError(f"{spec.name}: units without a destination: {missing[:5]}")


# ---- the manifest and the rebuilt source -------------------------------------------------------
def _keys(heads: list[str]) -> list[tuple[str, int]]:
    """(first line, occurrence number) per unit, so repeated headings stay distinguishable."""
    seen: dict[str, int] = {}
    out = []
    for h in heads:
        seen[h] = seen.get(h, 0) + 1
        out.append((h, seen[h]))
    return out


def load_manifest(root: Path) -> dict:
    """The manifest of the last apply, or an empty one."""
    p = root / MANIFEST
    if not p.exists():
        return {"version": MANIFEST_VERSION, "ledgers": {}}
    m = json.loads(p.read_text(encoding="utf-8"))
    if m.get("version") != MANIFEST_VERSION:
        raise SystemExit(f"{MANIFEST}: version {m.get('version')}, expected {MANIFEST_VERSION}")
    return m


def slice_part(name: str, lines: list[str], rows: list[list]) -> list[str]:
    """An archive part's units as they now read, in order.

    A part may be edited inside a unit (a void note, a status update), so a unit is found by its
    first line, not by a stored line count: at the expected offset when the unit before it is
    unchanged, otherwise at the next line that equals it. A part whose units no longer appear in
    order is refused: new sections go in the current file, and a heading in a part is not edited.
    """
    starts: list[int] = []
    expect = 0
    for _fi, n, _sha, head in rows:
        if expect < len(lines) and lines[expect] == head:
            start = expect
        else:
            lo = starts[-1] + 1 if starts else 0
            start = next((i for i in range(lo, len(lines)) if lines[i] == head), -1)
        if start < 0 or (not starts and start != 0):
            raise SystemExit(f"{name}: cannot find the unit that opens {head[:60]!r} where "
                             f"{MANIFEST} places it. Edit inside a section only; add new "
                             "sections to the current file and leave archived headings as "
                             "they are.")
        starts.append(start)
        expect = start + n
    ends = starts[1:] + [len(lines)]
    return ["".join(line + "\n" for line in lines[a:b]) for a, b in zip(starts, ends)]


def rebuild(spec: Spec, root: Path, entry: dict | None) -> str:
    """The ledger as one text: the file itself before any split; after one, the current file's
    units merged with the archived units in manifest order.

    Every unit is taken as it now reads: archived units by ``slice_part``, the current file's
    units by cutting it afresh and matching them to the manifest by first line. A unit the
    manifest does not know (a section added since the last apply) is
    placed after every archived unit that precedes the next known current unit, so an appended
    section lands at the end.
    """
    current = read_text(root / spec.path)
    if not entry:
        return current
    files, rows = entry["files"], entry["units"]  # row: [file index, line count, sha16, head]
    cur_i = files.index(spec.path)
    archived: dict[int, str] = {}
    for fi, name in enumerate(files):
        if fi == cur_i:
            continue
        mine = [pos for pos, row in enumerate(rows) if row[0] == fi]
        texts = slice_part(name, to_lines(read_text(root / name)), [rows[pos] for pos in mine])
        archived.update(zip(mine, texts))
    cur_pos = [pos for pos, row in enumerate(rows) if row[0] == cur_i]
    known = dict(zip(_keys([rows[pos][3] for pos in cur_pos]), cur_pos))
    units = segment(spec, current)
    where = [known.get(k) for k in _keys([u.head for u in units])]
    out: list[str] = []
    last = -1  # manifest position up to which archived units have been emitted

    def flush(upto: int) -> None:
        nonlocal last
        out.extend(archived[pos] for pos in range(last + 1, upto) if pos in archived)
        last = max(last, upto - 1)

    for i, u in enumerate(units):
        pos = where[i]
        if pos is None or pos <= last:  # new since the last apply (or moved): see the docstring
            nxt = next((w for w in where[i + 1:] if w is not None and w > last), len(rows))
            flush(nxt)
        else:
            flush(pos)
            last = pos
        out.append(u.text)
    flush(len(rows))
    return "".join(out)


@dataclass
class Plan:
    """One ledger's split: its rebuilt source, its units with destinations, its output files."""

    spec: Spec
    source: str
    units: list[Unit]
    outputs: dict[str, str]

    @property
    def sha256(self) -> str:
        return sha256_text(self.source)

    def manifest_entry(self) -> dict:
        files = list(self.outputs)
        return {
            "path": self.spec.path,
            "sha256": self.sha256,
            "bytes": len(self.source.encode("utf-8")),
            "lines": len(to_lines(self.source)),
            "files": files,
            "units": [[files.index(u.dest), len(u.lines), u.sha, u.head] for u in self.units],
        }


def plan_ledger(spec: Spec, root: Path, manifest: dict | None = None) -> Plan:
    """Rebuild one ledger, cut it and assign every unit a destination. Writes nothing."""
    manifest = load_manifest(root) if manifest is None else manifest
    source = rebuild(spec, root, manifest["ledgers"].get(spec.name))
    units = segment(spec, source)
    decide(spec, units)
    outputs: dict[str, str] = {spec.path: ""}
    for u in units:
        outputs[u.dest] = outputs.get(u.dest, "") + u.text
    return Plan(spec, source, units, outputs)


def reassemble(entry: dict, read) -> str:
    """Concatenate a ledger's units in manifest order. ``read(path)`` returns a file's text."""
    cache: dict[int, list[str]] = {}
    offsets: dict[int, int] = {}
    out: list[str] = []
    for fi, n, _sha, _head in entry["units"]:
        if fi not in cache:
            cache[fi] = to_lines(read(entry["files"][fi]))
        a = offsets.get(fi, 0)
        out.extend(line + "\n" for line in cache[fi][a:a + n])
        offsets[fi] = a + n
    for fi, lines in cache.items():
        if offsets[fi] != len(lines):
            raise AssertionError(f"{entry['files'][fi]}: {len(lines) - offsets[fi]} lines that "
                                 "no unit claims")
    return "".join(out)


def check_plan(plan: Plan) -> None:
    """Every source line in exactly one output, and the outputs reassemble to the source."""
    entry = plan.manifest_entry()
    n_out = sum(len(to_lines(t)) for t in plan.outputs.values())
    if n_out != entry["lines"]:
        raise AssertionError(f"{plan.spec.name}: {entry['lines']} source lines, {n_out} written")
    back = reassemble(entry, plan.outputs.__getitem__)
    if sha256_text(back) != plan.sha256 or back != plan.source:
        raise AssertionError(f"{plan.spec.name}: reassembly does not reproduce the source")
    # The current file must cut into the very units that were sent to it, or the next run would
    # rebuild a different source and the split would not be idempotent.
    sent = [(u.head, len(u.lines)) for u in plan.units if u.dest == plan.spec.path]
    found = [(u.head, len(u.lines)) for u in segment(plan.spec, plan.outputs[plan.spec.path])]
    if sent != found:
        bad = next((a for a, b in zip(sent, found) if a != b), sent[-1] if sent else None)
        raise AssertionError(f"{plan.spec.name}: the current file re-cuts differently at {bad}")


def ledger_text(name: str, root: Path = REPO) -> str:
    """A ledger's full text whether or not it has been split (for tests that quote a plan)."""
    spec = next(s for s in SPECS if s.name == name)
    return rebuild(spec, root, load_manifest(root)["ledgers"].get(name))


# ---- frozen records ------------------------------------------------------------------------------
def tracked_files(root: Path) -> list[Path]:
    """Files git tracks under ``root`` (every regular file when ``root`` is not a repository)."""
    try:
        out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True,
                             check=True).stdout.decode("utf-8")
        paths = [root / p for p in out.split("\0") if p]
    except (subprocess.CalledProcessError, FileNotFoundError):
        paths = []
    if not paths:
        paths = [p for p in root.rglob("*") if ".git" not in p.parts]
    return sorted(p for p in paths if p.is_file() and not p.is_symlink())


def frozen_hits(root: Path, rels: list[str],
                blobs: dict[str, bytes] | None = None) -> dict[str, list[str]]:
    """For each file in ``rels``, the tracked files that pin it: they hold its sha256, or its
    name beside a hash. ``blobs`` (path to bytes) saves reading the tree again."""
    if blobs is None:
        blobs = {p.relative_to(root).as_posix(): p.read_bytes() for p in tracked_files(root)}
    probes = []
    for rel in rels:
        name = re.escape(Path(rel).name.encode())
        beside = re.compile(rb'"[^"\n]*' + name + rb'"\s*:\s*"[0-9a-f]{40,64}"'
                            rb"|[0-9a-f]{40,64}\s+\S*" + name + rb"\s*$", re.M)
        probes.append((rel, hashlib.sha256((root / rel).read_bytes()).hexdigest().encode(),
                       Path(rel).name.encode(), beside))
    hits: dict[str, list[str]] = {rel: [] for rel in rels}
    for other, data in sorted(blobs.items()):
        if other.startswith(NOT_RECORDS):
            continue
        for rel, digest, name, beside in probes:
            if other != rel and (digest in data or (name in data and beside.search(data))):
                hits[rel].append(other)
    return hits


# ---- commands -----------------------------------------------------------------------------------
def plan_all(root: Path = REPO, names: list[str] | None = None,
             specs: tuple[Spec, ...] | None = None) -> list[Plan]:
    """Plan every ledger (or the named ones) and check each plan."""
    manifest = load_manifest(root)
    plans = []
    for spec in SPECS if specs is None else specs:
        if (names and spec.name not in names) or not (root / spec.path).exists():
            continue
        plan = plan_ledger(spec, root, manifest)
        check_plan(plan)
        plans.append(plan)
    return plans


def dump_manifest(ledgers: dict[str, dict]) -> str:
    """The manifest as JSON with one unit per line, so a diff shows which units moved."""
    out = ['{', f' "version": {MANIFEST_VERSION},', ' "ledgers": {']
    for i, (name, e) in enumerate(ledgers.items()):
        head = {k: v for k, v in e.items() if k != "units"}
        out.append(f'  {json.dumps(name)}: {json.dumps(head, ensure_ascii=False)[:-1]}, "units": [')
        rows = [json.dumps(row, ensure_ascii=False) for row in e["units"]]
        out.extend(f"   {r}{',' if j < len(rows) - 1 else ''}" for j, r in enumerate(rows))
        out.append("  ]}" + ("," if i < len(ledgers) - 1 else ""))
    out.extend([" }", "}"])
    return "\n".join(out) + "\n"


def generated(plans: list[Plan]) -> dict[str, str]:
    """The generated files: the manifest and the two indexes."""
    out = {MANIFEST: dump_manifest({p.spec.name: p.manifest_entry() for p in plans}),
           MAP_MD: index.render_map(plans)}
    anomalies = next((p for p in plans if p.spec.policy == "anomalies"), None)
    if anomalies:
        out[OPEN_MD] = index.render_open_anomalies(anomalies, ANOMALY_LINES)
    return out


def summary(plans: list[Plan], root: Path = REPO) -> dict:
    """Sizes before and after, per ledger and for the boot read."""
    gen = generated(plans)
    ledgers = {}
    for p in plans:
        sizes = {f: len(t.encode("utf-8")) for f, t in p.outputs.items()}
        ledgers[p.spec.name] = {
            "path": p.spec.path, "sha256": p.sha256, "units": len(p.units),
            "source_bytes": sum(sizes.values()), "source_lines": len(to_lines(p.source)),
            "current_bytes": sizes[p.spec.path],
            "current_lines": len(to_lines(p.outputs[p.spec.path])),
            "parts": {f: n for f, n in sizes.items() if f != p.spec.path},
        }
    after = {f: len(t.encode("utf-8")) for p in plans for f, t in p.outputs.items()}
    after.update({f: len(t.encode("utf-8")) for f, t in gen.items()})
    boot = {}
    for f in BOOT_READ:
        before = (root / f).stat().st_size if (root / f).exists() else 0
        boot[f] = {"after": after.get(f, before), "before": before}
    boot[OPEN_MD]["before"] = ledgers.get("ANOMALIES", {}).get("source_bytes", 0)
    boot["papers/SYNTHESIS.md"]["before"] = ledgers.get("SYNTHESIS", {}).get("source_bytes", 0)
    return {"ledgers": ledgers, "generated": {f: len(t.encode("utf-8")) for f, t in gen.items()},
            "boot_read": boot, "boot_bytes": sum(b["after"] for b in boot.values()),
            "boot_bytes_before": sum(b["before"] for b in boot.values()),
            "boot_target": BOOT_TARGET_BYTES}


def apply(root: Path = REPO, check_frozen: bool = True) -> dict:
    """Write the current files, the archive parts and the generated files. Returns the summary."""
    old = load_manifest(root)
    plans = plan_all(root)
    moved = [p.spec.path for p in plans if p.outputs[p.spec.path] != read_text(root / p.spec.path)]
    for rel, hits in (frozen_hits(root, moved) if check_frozen and moved else {}).items():
        if hits:
            raise SystemExit(f"{rel} is pinned by {hits[:3]}; a frozen ledger is not moved")
    writes: dict[str, str] = {}
    for p in plans:
        writes.update(p.outputs)
    writes.update(generated(plans))
    stale = {f for e in old["ledgers"].values() for f in e["files"]} - set(writes)
    for f in sorted(stale):
        (root / f).unlink()
    for f, text in writes.items():
        path = root / f
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_bytes() != text.encode("utf-8"):
            path.write_bytes(text.encode("utf-8"))
    new = load_manifest(root)
    for p in plans:  # read back what was written, and confirm a second run would change nothing
        back = reassemble(new["ledgers"][p.spec.name], lambda f: read_text(root / f))
        again = plan_ledger(p.spec, root, new)
        if sha256_text(back) != p.sha256 or again.outputs != p.outputs:
            raise SystemExit(f"{p.spec.name}: the written files do not reproduce the source")
    return summary(plans, root)


def status(root: Path = REPO) -> dict:
    """Whether the indexes match the ledgers as they now read, and the boot read's size."""
    manifest = load_manifest(root)
    stale = []
    for spec in SPECS:
        entry = manifest["ledgers"].get(spec.name)
        if entry and sha256_text(rebuild(spec, root, entry)) != entry["sha256"]:
            stale.append(spec.name)
    sizes = {f: (root / f).stat().st_size for f in BOOT_READ if (root / f).exists()}
    return {"split": sorted(manifest["ledgers"]), "stale": stale, "boot_read": sizes,
            "boot_bytes": sum(sizes.values()), "boot_target": BOOT_TARGET_BYTES}


def _print_summary(s: dict) -> None:
    print(f"{'ledger':10} {'source':>10} {'current':>9} {'parts':>5} {'largest part':>13}")
    for name, e in s["ledgers"].items():
        big = max(e["parts"].values(), default=0)
        print(f"{name:10} {e['source_bytes']:>10,} {e['current_bytes']:>9,} "
              f"{len(e['parts']):>5} {big:>13,}")
    for f, n in s["generated"].items():
        print(f"generated  {n:>10,}  {f}")
    print(f"boot read: {s['boot_bytes']:,} bytes after, {s['boot_bytes_before']:,} before "
          f"(target under {s['boot_target']:,})")
    for f, b in s["boot_read"].items():
        print(f"  {b['after']:>8,}  {f}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["plan", "apply", "status", "reassemble"])
    ap.add_argument("--root", type=Path, default=REPO)
    ap.add_argument("--only", nargs="*", help="ledger names (default: all seven)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--out", type=Path, help="reassemble: directory for the unsplit ledgers")
    a = ap.parse_args(argv)
    if a.command == "status":
        s = status(a.root)
    elif a.command == "reassemble":
        if not a.out:
            ap.error("reassemble needs --out DIR")
        s = {}
        for spec in SPECS:
            if not a.only or spec.name in a.only:
                text = ledger_text(spec.name, a.root)
                (a.out / spec.path).parent.mkdir(parents=True, exist_ok=True)
                (a.out / spec.path).write_bytes(text.encode("utf-8"))
                s[spec.path] = sha256_text(text)
    else:
        if a.command == "apply" and a.only:
            ap.error("apply splits every ledger; --only is for plan and reassemble")
        s = apply(a.root) if a.command == "apply" else summary(plan_all(a.root, a.only), a.root)
    if a.json or a.command in ("status", "reassemble"):
        print(json.dumps(s, indent=1))
    else:
        _print_summary(s)
    if a.command == "status" and s["stale"]:
        print(f"stale: {s['stale']} changed since the last apply; run `apply` to refresh the "
              "indexes", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
