"""The ledger splitter (``scripts/ledger_split.py``) and its indexes (``scripts/ledger_index.py``).

The first test runs on the repository's own ledgers, split or not: every source line lands in
exactly one output and reassembly reproduces the source sha256. The rest use small synthetic
ledgers in ``tmp_path``. Every test names the failure it guards. Nothing here calls a model.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "scripts"))  # appended, so it shadows no other test's imports

import ledger_index as I  # noqa: E402, E741
import ledger_split as S  # noqa: E402

PLAN = S.Spec("PLAN", "papers/PLAN.md", line="x", depth=3, ids=("num",), tail=2,
              keep=(r"^1\. Scope",), wide=(3,), bucket=2)
STATE = S.Spec("STATE", "papers/x/STATE.md", line="x", depth=2,
               items=((r"^Implementation log", "bullet"),), policy="log", tail=1)
LEDGER = S.Spec("ANOMALIES", "papers/ANOMALIES.md", depth=2, ids=("anom",), policy="anomalies")
THESIS = S.Spec("SYNTHESIS", "papers/SYNTHESIS.md", depth=3, policy="synthesis", tail=1,
                items=((r"^(GPC \(|CST line)", "block"),), keep=(r"^Thesis \(three tiers",))

PLAN_TEXT = """# Plan

Intro line.

## 1. Scope and done when

Scope: one sentence.

## 2. Instruments

```
## 9. not a heading, inside a fence
### 3.9 nor this
```

## 3. Amendments

Lead text of section 3.

### 3.1 First

body 3.1

#### A deeper heading stays inside 3.1

### 3.2 Second

body 3.2

### 3.3 Third

body 3.3

### 3.4 Fourth

body 3.4
"""

STATE_TEXT = """# State

## Pending

1. One thing.

## Implementation log (one line each)

- 2026-11-29: first entry
  wrapped onto a second line.
- 2026-11-30: second entry.
- 2026-12-01: third entry.
"""

LEDGER_TEXT = """# Anomalies

Header text.

## A1 — a finding with no status

**Observation.** Something.

## GPC-A1 (ledger) — closed one

**Discriminator.** Zero GPU, from the saved rows.
**Status.** open.
**Update (2026-12-01).** Read.
**Status.** closed (R_a).

## GPC-A2 (ledger) — open one

**Discriminator.** One pod, about 2 A100-h ($2.40).
**Status.** open (not scheduled).

## CST-A1 (ledger) — open, on another line

**Discriminator.** A rerun on the pod.
**Status.** open; escalated.

## CST-A2 (ledger) — parked

**Discriminator.** Zero-GPU read of the saved traces, then a 20 min pod.
**Status.** open.
**Parked.** 2026-11-14 (the author's decisions).

## ST-A1 (ledger) — close-out line sits above an older update

**Status.** open.
**Close-out status (2026-10-30).** resolved (calibration).
**Status update (2026-10-22).** open; priced.
"""

THESIS_TEXT = """# Synthesis

## Thesis (three tiers by evidence scope)

The thesis.

## CST line: Constitutional Steering

**CST-G0 (2026-11-04), positive voice.** Text.

## GPC (Goal-Pressure Conduct), opened 2026-11-15

**Scope (the author's).** Undated lead.

**GPC-1 (2026-11-15), positive voice.** Old block.

**The limits:** an undated block that continues GPC-1.

**The transfer pilot (2026-12-04; positive voice first).** Newest block.

**What the next result changes.** Undated, continues the newest block.

## A new line nobody has classified

Text.
"""

SPECS = (PLAN, STATE, LEDGER, THESIS)
TEXTS = {"PLAN": PLAN_TEXT, "STATE": STATE_TEXT, "ANOMALIES": LEDGER_TEXT, "SYNTHESIS": THESIS_TEXT}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A scratch repository root holding the four synthetic ledgers, with SPECS pointed at them."""
    monkeypatch.setattr(S, "SPECS", SPECS)
    for spec in SPECS:
        path = tmp_path / spec.path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(TEXTS[spec.name].encode("utf-8"))
    (tmp_path / "papers/MISSING_ARTIFACTS.md").write_text("# Missing artifacts\n")
    return tmp_path


def whole(root: Path, name: str) -> str:
    return S.ledger_text(name, root)


def tree(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*"))
            if p.is_file()}


# ---- the repository's own ledgers ----------------------------------------------------------------
@pytest.mark.parametrize("spec", S.SPECS, ids=lambda s: s.name)
def test_every_source_line_lands_in_exactly_one_output_and_reassembly_reproduces_the_sha256(spec):
    # most probable failure: a unit claimed by two rules (a section heading kept current because a
    # subsection under it stays, while its own route sends it to an archive part) is written twice
    # or not at all, so a line is duplicated or dropped and the outputs no longer add up to the
    # source
    plan = S.plan_ledger(spec, ROOT)
    entry = plan.manifest_entry()
    source = plan.source.split("\n")[:-1]
    out_lines = {f: t.split("\n")[:-1] for f, t in plan.outputs.items()}
    assert sum(len(v) for v in out_lines.values()) == len(source) == entry["lines"]
    # reassembly written out here, apart from the script's own: walk the manifest, take each
    # unit's lines from its file in order, and require that every file is used up exactly
    taken = dict.fromkeys(out_lines, 0)
    back: list[str] = []
    for fi, n, _sha, head in entry["units"]:
        f = entry["files"][fi]
        assert out_lines[f][taken[f]] == head
        back.extend(out_lines[f][taken[f]:taken[f] + n])
        taken[f] += n
    assert taken == {f: len(v) for f, v in out_lines.items()}  # no line outside a unit
    assert back == source
    assert sha("".join(line + "\n" for line in back)) == entry["sha256"] == sha(plan.source)
    if not S.load_manifest(ROOT)["ledgers"]:  # before the split the source is the file itself
        assert entry["sha256"] == hashlib.sha256((ROOT / spec.path).read_bytes()).hexdigest()


@pytest.mark.parametrize("spec", S.SPECS, ids=lambda s: s.name)
def test_every_map_row_points_at_the_line_that_holds_its_heading(spec):
    # most probable failure: the map's line is counted in the source, not in the destination file,
    # so an old citation resolves to the wrong line of an archive part
    plan = S.plan_ledger(spec, ROOT)
    lines = {f: t.split("\n") for f, t in plan.outputs.items()}
    rows = [r for r in I.map_rows(plan) if not r.get("items")]
    assert rows
    ids = [r["id"] for r in rows if r["id"]]
    for r in rows:
        at = lines[r["file"]][r["line"] - 1]
        if r["title"] != "(text before the first heading)":
            assert at.startswith("#" * r["level"] + " ") and r["title"] in at, r
        if r["id"]:
            assert at.lstrip("# ").startswith(r["id"]), r
    if spec.ids:
        assert len(ids) > 5 and len(set(ids)) == len(ids)  # an id names one section


def test_the_real_boot_read_is_reported_against_its_target():
    # most probable failure: the boot read counts the unsplit ledgers, so the report says the
    # target is met while a session still reads the whole of ANOMALIES
    s = S.summary(S.plan_all(ROOT), ROOT)
    assert set(s["boot_read"]) == set(S.BOOT_READ)
    assert s["boot_bytes"] == sum(b["after"] for b in s["boot_read"].values())
    assert s["boot_read"]["papers/SYNTHESIS.md"]["after"] == s["ledgers"]["SYNTHESIS"][
        "current_bytes"]
    assert s["boot_bytes"] < s["boot_bytes_before"]


# ---- cutting -------------------------------------------------------------------------------------
def test_a_heading_inside_a_code_fence_does_not_open_a_unit():
    # most probable failure: a "## ..." line inside a fenced block opens a phantom section
    units = S.segment(PLAN, PLAN_TEXT)
    assert [u.sid for u in units if u.level == 2] == ["1", "2", "3"]
    assert "".join(u.text for u in units) == PLAN_TEXT
    two = next(u for u in units if u.sid == "2")
    assert "## 9. not a heading, inside a fence" in two.lines
    assert all("A deeper heading" not in u.head for u in units)  # level 4 stays inside 3.1


def test_only_a_newline_ends_a_line():
    # most probable failure: str.splitlines cuts at a form feed, a carriage return or U+2028, and
    # the join puts a newline where the source had none
    text = "# T\n\na\x0cb\rc d\r\n\n## 1. S\n\nx\n"
    units = S.segment(PLAN, text)
    assert "".join(u.text for u in units) == text
    assert len(S.to_lines(text)) == text.count("\n")
    with pytest.raises(ValueError):
        S.to_lines("# T\nno final newline")


# ---- where units go ------------------------------------------------------------------------------
def test_a_plan_keeps_its_title_its_kept_section_and_its_tail(root):
    # most probable failure: a kept subsection is left in the current file without the section
    # heading it sits under, or a section heading follows its subsections into the archive
    p = S.plan_ledger(PLAN, root)
    current = p.outputs[PLAN.path]
    assert [u.sid for u in p.units if u.dest == PLAN.path] == ["", "1", "3", "3.3", "3.4"]
    assert current.index("## 3. Amendments") < current.index("### 3.3 Third")
    assert set(p.outputs) == {PLAN.path, "papers/ledger_archive/x/PLAN.00-09.md",
                              "papers/ledger_archive/x/PLAN.03.001-002.md"}
    assert "body 3.1" in p.outputs["papers/ledger_archive/x/PLAN.03.001-002.md"]


def test_a_state_page_archives_only_its_older_log_bullets_by_month(root):
    # most probable failure: a bullet's wrapped second line is cut off from its bullet
    p = S.plan_ledger(STATE, root)
    assert "third entry" in p.outputs[STATE.path] and "## Pending" in p.outputs[STATE.path]
    nov = p.outputs["papers/ledger_archive/x/STATE.log.2026-11.md"]
    assert nov == ("- 2026-11-29: first entry\n  wrapped onto a second line.\n"
                   "- 2026-11-30: second entry.\n")


def test_synthesis_keeps_the_thesis_the_active_lead_and_the_newest_dated_group(root):
    # most probable failure: an undated block is separated from the dated block it continues, or
    # a section no rule assigns to a line is archived by default
    p = S.plan_ledger(THESIS, root)
    current = p.outputs[THESIS.path]
    for kept in ("## Thesis (three tiers", "**Scope (the author's).**", "**The transfer pilot",
                 "**What the next result changes.**", "## A new line nobody has classified"):
        assert kept in current, kept
    gpc = p.outputs["papers/ledger_archive/gpc/SYNTHESIS.gpc.md"]
    assert gpc.startswith("**GPC-1 (2026-11-15)") and "**The limits:**" in gpc
    assert p.outputs["papers/ledger_archive/cst/SYNTHESIS.cst.md"].startswith("## CST line")


def test_an_anomaly_moves_only_when_closed_or_off_the_active_line(root, monkeypatch):
    # most probable failure: an entry whose first status says open and whose last says closed is
    # read by its first status and kept, or one with no status is filed as closed
    p = S.plan_ledger(LEDGER, root)
    here = [u.sid for u in p.units if u.dest == LEDGER.path]
    assert here == ["", "GPC-A2"]
    assert "## GPC-A1" in p.outputs["papers/ledger_archive/gpc/ANOMALIES.gpc.md"]
    assert "## A1 " in p.outputs["papers/ledger_archive/core/ANOMALIES.core.md"]
    monkeypatch.setattr(S, "ANOMALIES_KEEP", "open")
    p = S.plan_ledger(LEDGER, root)
    assert [u.sid for u in p.units if u.dest == LEDGER.path] == ["", "A1", "GPC-A2", "CST-A1",
                                                                  "CST-A2"]


# ---- the status of record and the indexes --------------------------------------------------------
def test_the_status_of_record_is_the_close_out_line_then_the_last_status_line():
    # most probable failure: the last status line in the entry wins over a close-out line that
    # sits above an older update, so a closed ST entry reads as open
    recs = {r["id"]: r for r in (I.anomaly_record(u.lines) for u in S.segment(LEDGER, LEDGER_TEXT))}
    assert {k: v["class"] for k, v in recs.items() if k} == {
        "A1": "none", "GPC-A1": "closed", "GPC-A2": "open", "CST-A1": "open", "CST-A2": "parked",
        "ST-A1": "closed"}
    assert recs["ST-A1"]["status"] == "resolved (calibration)."
    assert recs["GPC-A2"]["cost"] == "priced" and recs["GPC-A1"]["cost"] == "zero-GPU"
    assert recs["CST-A2"]["cost"] == "zero-GPU then priced"
    assert recs["CST-A1"]["cost"] == "GPU, no price"
    assert I.anomaly_record(["## X-A9 — t", "**Status: resolved, R_a.**"])["class"] == "closed"
    assert I.anomaly_record(["## X-A9 — t", "**Status.** **Resolved** by"])["class"] == "closed"
    assert I.anomaly_record(["## X-A9 — t", "**Status.** partly resolved: a"])["class"] == "other"
    part = I.anomaly_record(["## X-A9 — t", "**Status.** resolved for S0a; open for the rest."])
    assert part["class"] == "other"  # a closing word with an open remainder stays listed
    past = I.anomaly_record(["## X-A9 — t", "**Status.** closed 2026-12-01. Before that, open; "
                             "the open-model numbers stand."])
    assert past["class"] == "closed"  # an earlier open state does not reopen it
    mixed = I.anomaly_record(["## X-A9 — t", "**Status.** open; later RESOLVED on the readout"])
    assert mixed["class"] == "open" and mixed["mixed"]


def test_the_open_index_lists_every_entry_that_is_not_closed_with_its_file(root):
    # most probable failure: an open entry that lives in an archive part (another line's) drops
    # out of the index, so nobody is told it is open
    text = I.render_open_anomalies(S.plan_ledger(LEDGER, root), S.ANOMALY_LINES)
    assert "- **GPC-A2** [open; priced] open (not scheduled). **D:** One pod" in text
    assert "## cst (2; entries in `papers/ledger_archive/cst/ANOMALIES.cst.md`)" in text
    assert "- **CST-A1** [open; GPU, no price]" in text and "- Parked (1): CST-A2." in text
    assert "**GPC-A1**" not in text and "**ST-A1**" not in text  # closed entries
    assert "No status field, so not classed: A1." in text
    assert "0 name a zero-GPU discriminator and 1 state no price" in text


def test_an_excerpt_is_a_prefix_of_the_field_and_says_when_it_is_cut():
    # most probable failure: the excerpt rewords or silently truncates the entry's text
    field = "Zero GPU,  from the saved\ntrajectories of the 56 loops."
    assert I.excerpt(field, 200) == "Zero GPU, from the saved trajectories of the 56 loops."
    cut = I.excerpt(field, 30)
    assert cut.endswith(" …") and " ".join(field.split()).startswith(cut[:-2])


# ---- apply, twice, and after edits ---------------------------------------------------------------
def test_apply_is_idempotent_and_reassembles_every_ledger(root):
    # most probable failure: the current file re-cuts into different units than were sent to it,
    # so a second run rebuilds a different source and moves lines again
    before = {s.name: TEXTS[s.name] for s in SPECS}
    S.apply(root)
    first = tree(root)
    S.apply(root)
    assert tree(root) == first
    for name, text in before.items():
        assert whole(root, name) == text
    manifest = json.loads(first[S.MANIFEST])
    assert {n: e["sha256"] for n, e in manifest["ledgers"].items()} == {
        n: sha(t) for n, t in before.items()}
    assert S.status(root)["stale"] == []
    assert S.MAP_MD in first and S.OPEN_MD in first


def test_edits_after_the_split_equal_the_same_edits_on_the_whole_ledger(root):
    # most probable failure: a section appended to the current file, or a line added inside an
    # archived unit, is dropped or lands twice when the ledger is rebuilt for the next run
    S.apply(root)
    plan_file, part = root / PLAN.path, root / "papers/ledger_archive/x/PLAN.03.001-002.md"
    plan_file.write_text(plan_file.read_text() + "\n### 3.5 Fifth\n\nbody 3.5\n")
    part.write_text(part.read_text().replace("body 3.1\n", "body 3.1\n*[Void, 2026-12-09.]*\n"))
    expect = PLAN_TEXT.replace("body 3.1\n", "body 3.1\n*[Void, 2026-12-09.]*\n") \
        + "\n### 3.5 Fifth\n\nbody 3.5\n"
    assert whole(root, "PLAN") == expect
    assert S.status(root)["stale"] == ["PLAN"]
    S.apply(root)
    assert whole(root, "PLAN") == expect and S.status(root)["stale"] == []
    current = plan_file.read_text()
    assert "### 3.5 Fifth" in current and "### 3.3 Third" not in current  # the tail moved on
    assert "body 3.3" in (root / "papers/ledger_archive/x/PLAN.03.003-004.md").read_text()
    again = tree(root)
    S.apply(root)
    assert tree(root) == again


def test_an_archived_anomaly_reopened_in_place_returns_to_the_current_file(root):
    # most probable failure: a status edited inside an archive part is ignored because the part is
    # read from the manifest's stored lines, not from the file
    S.apply(root)
    part = root / "papers/ledger_archive/gpc/ANOMALIES.gpc.md"
    part.write_text(part.read_text() + "**Status.** open (reopened, 2026-12-09).\n")
    S.apply(root)
    assert "open (reopened, 2026-12-09)" in (root / LEDGER.path).read_text()
    assert not part.exists()  # its only entry left, so the part is removed
    assert "- **GPC-A1** [open; zero-GPU]" in (root / S.OPEN_MD).read_text()
    # the entry's trailing blank line is part of it, so the appended line follows that blank
    assert whole(root, "ANOMALIES") == LEDGER_TEXT.replace(
        "**Status.** closed (R_a).\n\n", "**Status.** closed (R_a).\n\n**Status.** open "
        "(reopened, 2026-12-09).\n")


def test_a_section_added_to_an_archive_part_is_refused(root):
    # most probable failure: text placed before an archive part's first unit, or a heading edited
    # there, is silently attached to a neighbouring unit and reordered on the next run
    S.apply(root)
    part = root / "papers/ledger_archive/x/PLAN.03.001-002.md"
    original = part.read_text()
    part.write_text("### 3.0 Inserted first\n\n" + original)
    with pytest.raises(SystemExit, match="cannot find the unit"):
        S.apply(root)
    part.write_text(original.replace("### 3.2 Second", "### 3.2 Second, retitled"))
    with pytest.raises(SystemExit, match="cannot find the unit"):
        S.apply(root)


def test_a_ledger_pinned_by_a_hash_record_is_not_moved(root):
    # most probable failure: the guard looks only for the path, so a record that pins the ledger
    # by sha256 alone lets the split through and the record stops verifying
    record = root / "papers/x/frozen_v1.json"
    record.write_text(json.dumps({"sha256": {"PLAN.md": sha(PLAN_TEXT)}}))
    assert S.frozen_hits(root, [PLAN.path]) == {PLAN.path: ["papers/x/frozen_v1.json"]}
    with pytest.raises(SystemExit, match="pinned by"):
        S.apply(root)
    assert (root / PLAN.path).read_text() == PLAN_TEXT  # nothing was written
    record.write_text(json.dumps({"sha256": {"other.py": sha("x")}}))
    assert S.frozen_hits(root, [PLAN.path]) == {PLAN.path: []}
    S.apply(root)
