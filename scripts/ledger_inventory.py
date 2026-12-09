"""Inventory of the program ledgers and of every inbound reference to them, and the dry-run
report of ``scripts/ledger_split.py``.

    python scripts/ledger_inventory.py inventory   # papers/COMPACTION_INVENTORY.md and its TSV
    python scripts/ledger_inventory.py dry-run     # papers/COMPACTION_DRY_RUN.md

The inventory scans every tracked file for three kinds of reference: a ledger's name
(``GPC_PLAN.md``, ``ANOMALIES``), a section citation (``§19.144``, ``Amendment 50``) and an anomaly
id (``GPC-A25``). A section citation is attributed to the ledger named just before it, to the one
the citation before it was attributed to (``§19.115/§19.116``), or, failing both, to the one plan
the file names. A referring file is marked frozen when its sha256 appears in another tracked file
(a frozen record or a hash list): its citations cannot be rewritten, so they have to resolve
through ``papers/LEDGER_MAP.md``. Neither command changes a ledger. Stdlib only.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import ledger_split as split  # run as a script, so scripts/ is on sys.path

index = split.index

REPO = split.REPO
INVENTORY_MD = "papers/COMPACTION_INVENTORY.md"
INVENTORY_TSV = "papers/COMPACTION_INVENTORY_REFS.tsv"
DRY_RUN_MD = "papers/COMPACTION_DRY_RUN.md"
OWN = (INVENTORY_MD, INVENTORY_TSV, DRY_RUN_MD, "papers/COMPACTION_", "scripts/ledger_",
       "tests/scripts/test_ledger_split.py", split.MAP_MD, split.OPEN_MD, split.ARCHIVE_DIR)
# Harness frozen by commit SHA in its run manifests, not by file hash (pyproject.toml, ruff).
FROZEN_BY_COMMIT = ("scripts/w4/", "scripts/pod_w4.py", "tests/scripts/test_pod_w4.py")
NAMES = tuple(s.name for s in split.SPECS)
PLANS = tuple(s.name for s in split.SPECS if "num" in s.ids)
_NAME = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(NAMES) + r")(\.md)?(?![A-Za-z0-9_])")
_SECTION = re.compile(r"§\s?(\d+(?:\.\d+)*[a-z]?)")
_AMEND = re.compile(r"(?<![A-Za-z])Amendments? (\d+[a-z]?)\b")
_ANOM = re.compile(r"(?<![A-Za-z0-9-])((?:GPC|CST|MCH|MRB|MB|ST|KDG)-A\d+[a-z]?)(?![0-9])")
_SHORT = re.compile(r"(?<![A-Za-z0-9_-])(GPC|CST|ST)$")  # "GPC §19.24", "CST Amendment 50"
_HEX64 = re.compile(rb"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")
_READS = re.compile(r"""["'][^"'\n]*(?:%s)\.md["']""" % "|".join(NAMES))
_POSITIONAL = re.compile(r"\b(?:above|below)\b|this file|end of this", re.I)
HAND_MARK = "<!-- Below this line the report is hand-written and kept on regeneration. -->"


def kb(n: int) -> str:
    return f"{n / 1000:,.1f} KB"


def load(root: Path) -> dict[str, bytes]:
    """Tracked files' bytes by repo-relative path, without this tooling's own outputs."""
    out = {}
    for p in split.tracked_files(root):
        rel = p.relative_to(root).as_posix()
        if not rel.startswith(OWN):
            out[rel] = p.read_bytes()
    return out


def frozen_cover(files: dict[str, bytes]) -> tuple[dict[str, list[str]], list[str]]:
    """Files whose current sha256 appears in another tracked file, with the records that hold it,
    and the list of record files."""
    by_sha: dict[bytes, list[str]] = defaultdict(list)
    for rel, data in files.items():
        if data:
            by_sha[hashlib.sha256(data).hexdigest().encode()].append(rel)
    cover: dict[str, list[str]] = defaultdict(list)
    records = []
    for rel, data in files.items():
        hit = False
        for h in set(_HEX64.findall(data)):
            for target in by_sha.get(h, ()):
                if target != rel:
                    cover[target].append(rel)
                    hit = True
        if hit:
            records.append(rel)
    return dict(cover), sorted(records)


def category(rel: str, records: set[str]) -> str:
    if rel in {s.path for s in split.SPECS}:
        return "ledger"
    if rel in ("CLAUDE.md", "AGENTS.md"):
        return "CLAUDE.md"
    if rel.startswith((".claude/skills/", ".agents/skills/")):
        return "skills"
    if rel.startswith("tests/"):
        return "tests"
    if rel in records:
        return "records"
    if rel.endswith((".py", ".sh")):
        return "scripts"
    if rel.endswith((".md", ".tex", ".txt", ".rst")) or "." not in rel.rsplit("/", 1)[-1]:
        return "docs"
    return "data"


def _plan_named(text: str) -> str:
    """The one numbered plan a file names, or "" when it names none or several."""
    named = {m.group(1) for m in _NAME.finditer(text)} & set(PLANS)
    return next(iter(named)) if len(named) == 1 else ""


def _ledger_before(text: str, pos: int) -> str:
    """The ledger named within 48 characters before ``pos`` (wrapped lines included)."""
    back = text[max(0, pos - 48):pos]
    names = list(_NAME.finditer(back))
    if names and "§" not in back[names[-1].end():] and "\n\n" not in back[names[-1].end():]:
        return names[-1].group(1)
    short = _SHORT.search(back.rstrip(" `(\n"))
    return {"GPC": "GPC_PLAN", "CST": "CST_PLAN", "ST": "ST_PLAN"}[short.group(1)] if short else ""


def scan(files: dict[str, bytes], ids: dict[str, set[str]], cover: dict[str, list[str]],
         records: set[str]) -> list[dict]:
    """Every reference, one row per (file, ledger, kind, id), with a count and the first line."""
    rows: dict[tuple, dict] = {}
    own_path = {s.path: s.name for s in split.SPECS}

    def add(rel, text, pos, ledger, kind, ref, how):
        key = (rel, ledger, kind, ref, how)
        row = rows.get(key)
        if row is None:
            line = text.count("\n", 0, pos) + 1
            resolved = "" if kind == "name" else ("yes" if ref in ids[ledger] else "no")
            frozen = "hash" if rel in cover else ("commit" if rel.startswith(FROZEN_BY_COMMIT)
                                                  else "")
            rows[key] = row = {"file": rel, "ledger": ledger, "kind": kind, "id": ref, "how": how,
                               "count": 0, "line": line, "resolved": resolved, "frozen": frozen,
                               "category": category(rel, records), "reads": ""}
        row["count"] += 1
        return row

    for rel, data in files.items():
        if len(data) > 8_000_000 or b"\0" in data[:4096]:
            continue
        text = data.decode("utf-8", errors="ignore")
        if "§" not in text and not _NAME.search(text) and not _ANOM.search(text):
            continue
        me = own_path.get(rel, "")
        for m in _NAME.finditer(text):
            if m.group(1) != me:
                row = add(rel, text, m.start(), m.group(1), "name", "", "name")
                if rel.endswith((".py", ".sh")) and _READS.search(
                        text[text.rfind("\n", 0, m.start()) + 1:text.find("\n", m.end())]):
                    row["reads"] = row["reads"] or str(text.count("\n", 0, m.start()) + 1)
        home = me if me in PLANS else _plan_named(text)
        last_end, last_ledger, last_kind = -99, "", ""
        cites = sorted(
            [(m.start(), m.end(), "section", m.group(1)) for m in _SECTION.finditer(text)]
            + [(m.start(), m.end(), "amendment", f"Amendment {m.group(1)}")
               for m in _AMEND.finditer(text)])
        for start, end, kind, ref in cites:
            ledger, how = _ledger_before(text, start), "explicit"
            if not ledger and start - last_end <= 12 and last_ledger and kind == last_kind:
                ledger, how = last_ledger, "chained"
            if not ledger and home and ref in ids[home]:
                ledger, how = home, "internal" if home == me else "implicit"
            last_end, last_ledger, last_kind = end, ledger, kind
            if ledger in PLANS:
                add(rel, text, start, ledger, kind, ref, how)
        for m in _ANOM.finditer(text):
            if me != "ANOMALIES":
                add(rel, text, m.start(), "ANOMALIES", "anomaly-id", m.group(1), "explicit")
    return sorted(rows.values(), key=lambda r: (r["file"], r["ledger"], r["kind"], r["id"]))


def heading_counts(text: str) -> Counter:
    counts: Counter = Counter()
    fence = False
    for line in split.to_lines(text):
        if re.match(r"^\s*(`{3,}|~{3,})", line):
            fence = not fence
        m = None if fence else re.match(r"^(#{1,6}) ", line)
        if m:
            counts[len(m.group(1))] += 1
    return counts


def gather(root: Path) -> dict:
    """Everything both reports need: files, frozen cover, plans, references."""
    files = load(root)
    cover, records = frozen_cover(files)
    plans = split.plan_all(root)
    ids = {p.spec.name: {u.sid for u in p.units if u.sid} for p in plans}
    for p in plans:  # GPC_PLAN's amendments are numbered sections ("## 9. Amendment 1: GPC-2")
        ids[p.spec.name] |= {f"Amendment {m.group(1)}" for u in p.units if u.sid
                             for m in [re.match(r"\d+\.\s+Amendment (\d+)\b", u.title)] if m}
    for name in NAMES:
        ids.setdefault(name, set())
    refs = scan(files, ids, cover, set(records))
    return {"files": files, "cover": cover, "records": records, "plans": plans, "ids": ids,
            "refs": refs}


def _table(header: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out + [""]


def render_inventory(g: dict, root: Path) -> tuple[str, str]:
    """The inventory document and its TSV of references."""
    plans, refs, cover, records = g["plans"], g["refs"], g["cover"], g["records"]
    ext = [r for r in refs if r["how"] != "internal"]
    out = ["# Ledger compaction inventory", "",
           "Generated by `python scripts/ledger_inventory.py inventory`. Rerun it on main before",
           "the split is applied, since the ledgers will have grown. It changes no ledger.", "",
           "## 1. The seven ledgers", ""]
    rows = []
    for p in plans:
        h = heading_counts(p.source)
        rows.append([f"`{p.spec.path}`", f"{len(p.source.encode()):,}",
                     f"{len(split.to_lines(p.source)):,}", h[1], h[2], h[3], h[4] + h[5] + h[6],
                     len(p.units), f"`{p.sha256[:12]}`"])
    out += _table(["ledger", "bytes", "lines", "#", "##", "###", "####+", "units as cut",
                   "sha256"], rows)
    total = sum(len(p.source.encode()) for p in plans)
    out += [f"Together {total:,} bytes. Headings inside code fences are not counted. A unit is the",
            "piece that moves as one: a section down to the ledger's depth, a dated log bullet",
            "(the two state pages) or a bold-led paragraph block (SYNTHESIS's line sections).", ""]
    extra = []
    for rel in ("papers/MISSING_ARTIFACTS.md", "CLAUDE.md"):
        data = (root / rel).read_bytes()
        extra.append([f"`{rel}`", f"{len(data):,}", data.count(b"\n"),
                      f"`{hashlib.sha256(data).hexdigest()[:12]}`"])
    out += ["Read at boot and not split:", ""] + _table(["file", "bytes", "lines", "sha256"], extra)
    big = []
    for p in plans:
        for u in sorted(p.units, key=lambda u: -u.nbytes)[:3]:
            big.append([p.spec.name, u.sid or "", index.excerpt(u.title, 70).replace("|", "\\|"),
                        f"{u.nbytes:,}"])
    out += ["Largest units:", ""] + _table(["ledger", "id", "heading", "bytes"], big)

    out += ["## 2. Frozen records", "",
            f"Method: the sha256 of every tracked file ({len(g['files']):,}, this tooling's files",
            "left out) was searched for in every other tracked file. A file whose hash is found",
            f"is covered. {len(cover):,} files are covered, by {len(records)} record files.", ""]
    pinned = split.frozen_hits(root, [p.spec.path for p in plans], g["files"])
    out += ["**The seven ledgers.** "
            + ("None is covered: no tracked file holds a ledger's sha256, and none names a ledger "
               "beside a hash. All seven are eligible for the split."
               if not any(pinned.values()) else "Covered and excluded from the split:"), ""]
    out += [f"- `{k}` is pinned by {', '.join('`' + v + '`' for v in vals)}"
            for k, vals in pinned.items() if vals]
    out += ["`scripts/ledger_split.py apply` repeats this check when it runs and refuses to move",
            "a covered ledger.", ""]
    by_dir = Counter("/".join(f.split("/")[:2]) for f in records)
    out += ["Record files by directory:", ""] + _table(
        ["directory", "records"], [[f"`{d}`", n] for d, n in by_dir.most_common()])
    fz = sorted({r["file"] for r in ext if r["frozen"] == "hash"})
    fz_dir = Counter(f.rsplit("/", 1)[0] for f in fz)
    out += [f"**Referring files covered by a frozen record: {len(fz)}.** These cite a ledger and",
            "cannot be edited without breaking the record that pins them, so their citations are",
            "left as written and resolve through `papers/LEDGER_MAP.md`. By directory (each file",
            "is a row with `frozen = hash` in the TSV):", ""]
    out += _table(["directory", "files"], [[f"`{d}`", n] for d, n in fz_dir.most_common()])
    fc = sorted({r["file"] for r in ext if r["frozen"] == "commit"})
    out += ["Frozen by commit SHA in run manifests (pyproject.toml's lint exclusion), citing a "
            "ledger: " + (", ".join(f"`{f}`" for f in fc) or "none") + ".", ""]

    out += ["## 3. Inbound references", "",
            "A reference is a ledger's name, a section or amendment citation attributed to it, or",
            "an anomaly id. References a ledger makes to itself are counted in section 4 only.",
            "Files and hits by category of the referring file:", ""]
    cats = ["tests", "scripts", "records", "data", "CLAUDE.md", "skills", "docs", "ledger"]
    rows = []
    for name in NAMES:
        row = [name]
        for c in cats:
            sel = [r for r in ext if r["ledger"] == name and r["category"] == c]
            row.append(f"{len({r['file'] for r in sel})} / {sum(r['count'] for r in sel)}")
        rows.append(row)
    out += _table(["ledger (files / hits)"] + cats, rows)
    out += ["`records` are files that hold another tracked file's sha256. `ledger` is one of the",
            f"seven citing another. Every reference is in `{INVENTORY_TSV}`, one row per file,",
            "ledger, kind and attribution, with the ids cited, the hit count, the first line, the",
            "unresolved ids, and the referring file's frozen flag and category.", ""]

    out += ["### 3.1 Code that reads a ledger file", ""]
    reads = [r for r in ext if r["reads"]]
    out += [f"- `{r['file']}:{r['reads']}` opens `{r['ledger']}.md`"
            + (" (frozen)" if r["frozen"] else "") for r in reads] or ["None."]
    out += ["", "These are the only references that execute. Every other reference is text.", ""]

    def per_file(sel: list[dict]) -> list[list]:
        agg: dict[str, dict] = {}
        for r in sel:
            a = agg.setdefault(r["file"], {"ledgers": set(), "n": 0, "frozen": r["frozen"]})
            a["ledgers"].add(r["ledger"])
            a["n"] += r["count"]
        return [[f"`{f}`", ", ".join(sorted(a["ledgers"])), a["n"], a["frozen"] or "no"]
                for f, a in sorted(agg.items())]

    def by_directory(sel: list[dict]) -> list[list]:
        d: dict[str, list] = defaultdict(lambda: [set(), 0, set()])
        for r in sel:
            e = d[r["file"].rsplit("/", 1)[0] if "/" in r["file"] else "."]
            e[0].add(r["file"])
            e[1] += r["count"]
            if r["frozen"]:
                e[2].add(r["file"])
        return [[f"`{k}`", len(v[0]), v[1], len(v[2])] for k, v in sorted(d.items())]

    for title, cat, listing in (("3.2 Tests", "tests", "file"), ("3.3 Scripts", "scripts", "dir"),
                                ("3.4 Frozen records and hash lists", "records", "dir"),
                                ("3.5 Data files", "data", "dir")):
        sel = [r for r in ext if r["category"] == cat]
        out += [f"### {title}", ""]
        if listing == "file":
            out += _table(["file", "ledgers", "hits", "frozen"], per_file(sel))
        else:
            out += _table(["directory", "files", "hits", "frozen files"], by_directory(sel))
    out += ["### 3.6 CLAUDE.md and skills", ""]
    for r in [r for r in ext if r["category"] in ("CLAUDE.md", "skills") and r["kind"] == "name"]:
        text = g["files"][r["file"]].decode("utf-8", errors="ignore").split("\n")
        hits = [i + 1 for i, line in enumerate(text)
                if re.search(r"(?<![A-Za-z0-9_])" + r["ledger"] + r"(?![A-Za-z0-9_])", line)]
        out.append(f"- `{r['file']}` names {r['ledger']} on line"
                   f"{'s' if len(hits) > 1 else ''} {', '.join(map(str, hits))}")
    out += ["", "`AGENTS.md` is a symlink to `CLAUDE.md`, and `.agents/skills` to",
            "`.claude/skills`.", "", "### 3.7 Other documents", ""]
    out += _table(["file", "ledgers", "hits", "frozen"],
                  per_file([r for r in ext if r["category"] in ("docs", "ledger")]))

    out += ["## 4. Section citations", "",
            "A citation resolves when the cited id is a section id of the ledger it is attributed",
            "to. `explicit`: the ledger is named just before it. `chained`: it follows an",
            "attributed citation directly (`§19.115/§19.116`). `implicit`: the file names one",
            "plan and the id exists in it. `internal`: the ledger cites itself.", ""]
    rows = []
    for name in PLANS:
        sel = [r for r in refs if r["ledger"] == name and r["kind"] in ("section", "amendment")]
        how = Counter()
        for r in sel:
            how[r["how"]] += r["count"]
        outside = [r for r in sel if r["how"] != "internal"]
        unresolved = sorted({r["id"] for r in outside if r["resolved"] == "no"})
        rows.append([name, sum(r["count"] for r in outside), len({r["file"] for r in outside}),
                     len({r["id"] for r in outside}), how["explicit"], how["chained"],
                     how["implicit"], how["internal"], len(unresolved)])
    out += _table(["ledger", "hits from outside", "files", "distinct ids", "explicit", "chained",
                   "implicit", "internal", "unresolved ids"], rows)
    s19 = [r for r in refs if r["ledger"] == "GPC_PLAN" and r["id"].startswith("19.")]
    s19_out = [r for r in s19 if r["how"] != "internal"]
    out += [f"**The `§19.x` form.** {sum(r['count'] for r in s19_out):,} hits in "
            f"{len({r['file'] for r in s19_out})} files outside `GPC_PLAN.md`, "
            f"{sum(r['count'] for r in s19) - sum(r['count'] for r in s19_out):,} inside it, on "
            f"{len({r['id'] for r in s19})} distinct ids of the "
            f"{sum(1 for i in g['ids']['GPC_PLAN'] if i.startswith('19.'))} that exist. "
            f"{len({r['file'] for r in s19_out if r['frozen']})} of those files are frozen.", ""]
    for name in PLANS:
        bad = defaultdict(list)
        for r in refs:
            if r["ledger"] == name and r["resolved"] == "no" and r["how"] != "internal":
                bad[r["id"]].append(f"{r['file']}:{r['line']}")
        if bad:
            out += [f"Unresolved today in {name} (explicit or chained citations of an id with no "
                    "heading; they do not resolve before the split either):", ""]
            out += [f"- `{k}`: " + ", ".join(f"`{x}`" for x in v[:3])
                    + (f" and {len(v) - 3} more" if len(v) > 3 else "")
                    for k, v in sorted(bad.items())]
            out.append("")
    an = [r for r in refs if r["kind"] == "anomaly-id"]
    bad_an = sorted({r["id"] for r in an if r["resolved"] == "no"})
    out += [f"**Anomaly ids.** {sum(r['count'] for r in an):,} hits in "
            f"{len({r['file'] for r in an})} files outside `ANOMALIES.md`, on "
            f"{len({r['id'] for r in an})} distinct ids; "
            f"{len({r['file'] for r in an if r['frozen']})} of those files are frozen. "
            + (f"{len(bad_an)} cited ids have no entry: " + ", ".join(bad_an) + "."
               if bad_an else "Every cited id has an entry."), "",
            "Not attributed: a bare core id (`A8`) with no ledger named, and a bare `§N` in a",
            "file that names no plan or several. SYNTHESIS, GPC_STATE and CST_STATE carry no",
            "section ids, so they are cited by name or by heading text only.", ""]
    return "\n".join(out), render_tsv(ext)


def render_tsv(ext: list[dict]) -> str:
    """One row per (file, ledger, kind, how): the ids cited (each with its count when above one),
    the hits, the first line, the ids with no heading, and the referring file's flags."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in ext:
        groups[(r["file"], r["ledger"], r["kind"], r["how"])].append(r)
    cols = ["file", "ledger", "kind", "how", "hits", "first_line", "ids", "unresolved", "frozen",
            "category", "opens_at_line"]
    lines = ["\t".join(cols)]
    for (file, ledger, kind, how), rs in sorted(groups.items()):
        ids = ",".join(r["id"] + (f"x{r['count']}" if r["count"] > 1 else "")
                       for r in rs if r["id"])
        bad = ",".join(r["id"] for r in rs if r["resolved"] == "no")
        lines.append("\t".join(map(str, [
            file, ledger, kind, how, sum(r["count"] for r in rs), min(r["line"] for r in rs), ids,
            bad, rs[0]["frozen"], rs[0]["category"],
            next((r["reads"] for r in rs if r["reads"]), "")])))
    return "\n".join(lines) + "\n"


def variants() -> list[tuple[str, tuple]]:
    """The default rules and the single-setting alternatives the gate may choose between."""
    base = {s.name: s for s in split.SPECS}

    def with_(name: str, **kw) -> tuple:
        return tuple(dataclasses.replace(s, **kw) if s.name == name else s for s in split.SPECS)

    syn = base["SYNTHESIS"]
    return [
        ("default", split.SPECS),
        ("SYNTHESIS keeps the two newest dated groups of the active line",
         with_("SYNTHESIS", tail=2)),
        ("SYNTHESIS archives the active line's block that opens \"**Positive voice, before any\"",
         with_("SYNTHESIS", drop=(r"^\*\*Positive voice, before any",))),
        ("SYNTHESIS does not keep \"What is settled vs open\"",
         with_("SYNTHESIS", keep=tuple(k for k in syn.keep if "settled" not in k))),
        ("SYNTHESIS keeps only the title and the active line", with_("SYNTHESIS", keep=())),
    ]


def render_dry_run(g: dict, root: Path) -> str:
    """The dry-run report: sizes, the boot read, what breaks and its fix."""
    plans, refs = g["plans"], g["refs"]
    s = split.summary(plans, root)
    out = ["# Ledger compaction dry run", "",
           "Generated by `python scripts/ledger_inventory.py dry-run`. Nothing is split on this",
           "branch: the numbers below are what `python scripts/ledger_split.py apply` would write",
           "from the ledgers as they are here. Rerun on main before applying.", "",
           "## 1. Resulting sizes", ""]
    rows = []
    for name, e in s["ledgers"].items():
        rows.append([name, f"{e['source_bytes']:,}", f"{e['current_bytes']:,}",
                     f"{e['current_lines']:,}",
                     f"{100 * e['current_bytes'] / e['source_bytes']:.0f}%",
                     len(e["parts"]), f"{max(e['parts'].values(), default=0):,}"])
    out += _table(["ledger", "bytes now", "current file", "lines", "share kept", "archive parts",
                   "largest part"], rows)
    out += ["Generated files: " + ", ".join(f"`{f}` {n:,} bytes" for f, n in s["generated"].items())
            + ".", "", "What stays in each current file:", ""]
    stays = {
        "SYNTHESIS": "the title block, the sections named in `keep` (the three-tier thesis and "
                     "\"What is settled vs open\"), and for the active line its heading, its "
                     "undated lead blocks and its newest dated block with the undated blocks "
                     "that follow it",
        "ANOMALIES": "the header and the active line's entries whose status of record does not "
                     "close them",
        "GPC_PLAN": "the title block, §1, §11.1 (the section that replaced §1), and the last 8 "
                    "sections with their section heading",
        "GPC_STATE": "every section, and the last 12 bullets of the implementation log",
        "CST_STATE": "every section, and the last 12 bullets of the implementation log",
        "ST_PLAN": "the title block and the close-out summary (the line is closed)",
        "CST_PLAN": "the title block and the last 3 amendments with their section heading",
    }
    out += [f"- **{name}**: {text}." for name, text in stays.items()] + [""]
    parts = []
    for name, e in s["ledgers"].items():
        for f, n in e["parts"].items():
            parts.append([f"`{f}`", f"{n:,}"])
    out += ["Archive parts:", ""] + _table(["file", "bytes"], parts)

    out += ["## 2. The session boot read", "",
            f"Target under {s['boot_target']:,} bytes. Before the split the three boot files are "
            f"{s['boot_bytes_before']:,} bytes. After it they are **{s['boot_bytes']:,}**"
            + (" (under the target by " if s["boot_bytes"] < s["boot_target"] else " (over by ")
            + f"{abs(s['boot_target'] - s['boot_bytes']):,}).", ""]
    out += _table(["file", "before", "after"],
                  [[f"`{f}`", f"{b['before']:,}", f"{b['after']:,}"]
                   for f, b in s["boot_read"].items()])
    gen = split.generated(plans)[split.OPEN_MD]
    row_bytes = [len(line.encode()) + 1 for line in gen.split("\n") if line.startswith("- **")]
    gap = s["boot_target"] - s["boot_bytes"]
    out += [(f"The default rules leave {gap:,} bytes of headroom. " if gap > 0 else
             f"The default rules miss the target by {-gap:,} bytes. ")
            + f"A new open anomaly adds about {sum(row_bytes) // len(row_bytes)} bytes to the "
            "index, and the active line's newest block in SYNTHESIS grows with each update "
            "written into it, so a setting that only just clears the target will not hold. The "
            "table below prices the settings that buy room. Which SYNTHESIS sections a session "
            "must read at boot is the author's call.", "",
            "`OPEN_ANOMALIES.md` replaces the whole of `ANOMALIES.md` in the boot read, so its",
            "\"before\" is the ledger. `CLAUDE.md` loads on its own and is not counted. Boot step",
            "1 also reads \"the most recent RESULTS or amendment delta\", which is outside the",
            "three files: after the split `GPC_STATE.md` is "
            f"{s['ledgers']['GPC_STATE']['current_bytes']:,} bytes and `GPC_PLAN.md` "
            f"{s['ledgers']['GPC_PLAN']['current_bytes']:,}.", "",
            "The same read under one changed setting each:", ""]
    rows = []
    for label, specs in variants():
        v = split.summary(split.plan_all(root, specs=specs), root)
        rows.append([label, f"{v['ledgers']['SYNTHESIS']['current_bytes']:,}",
                     f"{v['boot_bytes']:,}", "yes" if v["boot_bytes"] < v["boot_target"] else "no"])
    out += _table(["rules", "SYNTHESIS.md", "boot read", "under target"], rows)
    keep, split.ANOMALIES_KEEP = split.ANOMALIES_KEEP, "open"
    try:
        wide = split.plan_ledger(next(x for x in split.SPECS if x.name == "ANOMALIES"), root)
    finally:
        split.ANOMALIES_KEEP = keep
    wide_bytes = len(wide.outputs[wide.spec.path].encode("utf-8"))
    out += [f"`ANOMALIES_KEEP = \"{keep}\"` leaves `ANOMALIES.md` at "
            f"{s['ledgers']['ANOMALIES']['current_bytes']:,} bytes. With `\"open\"` every entry "
            f"that is not closed stays, whatever its line, and the file is {wide_bytes:,} bytes. "
            "The boot read is the same either way, because the index lists every entry that is not "
            "closed and names its file.", ""]

    out += ["## 3. Checks run on this dry run", "",
            "- Every ledger: the outputs' line counts add up to the source's, every output file is",
            "  used up exactly by the units assigned to it, and the units in manifest order",
            "  reproduce the source sha256 (`check_plan`, and independently in the test).",
            "- Every ledger: the current file cuts into the same units that were sent to it, so a",
            "  second run rebuilds the same source and changes nothing.", ""]
    anomalies = next(p for p in plans if p.spec.name == "ANOMALIES")
    recs = [index.anomaly_record(u.lines) for u in anomalies.units if u.level == 2]
    recs = [r for r in recs if r["id"]]
    cls = Counter(r["class"] for r in recs)
    hedged = [r["id"] for r in recs if r["class"] == "closed"
              and re.search(r"\b(open|unresolved|pending)\b", r["status"], re.I)]
    mixed = [r["id"] for r in recs if r["mixed"]]
    other = [r["id"] for r in recs if r["class"] == "other"]
    listed = [r for r in recs if r["class"] in ("open", "other")]
    unpriced = [r["id"] for r in listed if not r["cost"].startswith(("zero-GPU", "priced"))]
    out += ["## 4. Statuses the rule read, for the author's eye", "",
            f"{len(recs)} entries: {cls['closed']} closed, {cls['open']} open, {cls['other']} with "
            f"another status, {cls['parked']} parked, {cls['none']} with no status field.", "",
            f"- Closed by the rule, and the status of record also says open, unresolved or "
            f"pending ({len(hedged)}): " + (", ".join(hedged) or "none") + ".",
            f"- Open by the rule, and the status also says resolved ({len(mixed)}): "
            + (", ".join(mixed) or "none") + ".",
            f"- A status the rule does not class, listed in the index as written ({len(other)}): "
            + (", ".join(other) or "none") + ".", "",
            "The first list is the one that can hide an open anomaly in an archive part. An entry",
            "edited in its part is read again on the next apply and moves back if it reopens.", "",
            f"Of the {len(listed)} entries listed with fields, {len(unpriced)} state no price or "
            "duration in the Discriminator field and do not say zero-GPU, by pattern: "
            + ", ".join(unpriced) + ". `anomaly-triage` asks that every open entry carry a priced "
            "discriminator. The pattern can miss a price written in words.", ""]

    ext = [r for r in refs if r["how"] != "internal"]
    reads = [r for r in ext if r["reads"]]
    cites = [r for r in ext if r["kind"] != "name"]
    frozen_files = {r["file"] for r in ext if r["frozen"]}
    moved_ids = {p.spec.name: {u.sid for u in p.units if u.sid and u.dest != p.spec.path}
                 for p in plans}
    to_moved = [r for r in cites if r["id"] in moved_ids.get(r["ledger"], ())]
    positional = {p.spec.name: sum(bool(_POSITIONAL.search(line)) for u in p.units
                                   if u.dest != p.spec.path for line in u.lines) for p in plans}
    out += ["## 5. References that would break, and the fix for each", "",
            f"The inventory has {sum(r['count'] for r in ext):,} references in "
            f"{len({r['file'] for r in ext}):,} files. {sum(r['count'] for r in to_moved):,} of "
            "them cite a section or an anomaly that moves to an archive part. A citation is text, "
            "so none of these fails, and each resolves through `papers/LEDGER_MAP.md` by ledger "
            f"and id. {len(frozen_files)} referring files are frozen and are not edited.", "",
            "### Breaks", ""]
    tests = [r for r in reads if r["file"].startswith("tests/")]
    for n, r in enumerate(tests, start=1):
        out += [f"{n}. `{r['file']}:{r['reads']}` reads `papers/{r['ledger']}.md` and looks for "
                "registered text in a section that moves, so it fails after the split. **Fix:** "
                f"read the ledger through `ledger_split.ledger_text(\"{r['ledger']}\")`, which "
                "returns the same text before and after. The test file is not covered by a "
                "frozen record. The change is `papers/COMPACTION_TEST_FIXES.diff` and belongs in "
                "the split's commit, or CI goes red."]
    n = len(tests)
    out += [f"{n + 1}. `CLAUDE.md`, boot step 1, names `SYNTHESIS.md` and `ANOMALIES.md` as the "
            "boot read. Followed as written after the split, a session reads the two current "
            "files and never the index, so it misses the open entries of every line but the "
            "active one. **Fix:** `papers/COMPACTION_CLAUDE_MD.diff`.",
            f"{n + 2}. `.claude/skills/anomaly-triage/SKILL.md`, the gate review pass (\"Re-read "
            "every `open` entry\"): the open entries of other lines are in archive parts. "
            "**Fix:** one sentence pointing the pass at `papers/OPEN_ANOMALIES.md` and the files "
            "it names. Proposed here, not applied, because the skill is an existing file.", "",
            "### Keeps working (checked)", ""]
    for r in [r for r in reads if not r["file"].startswith("tests/")]:
        out += [f"- `{r['file']}:{r['reads']}` appends a line to `papers/{r['ledger']}.md`. The "
                "line lands in the current file, and the next apply places it at the end of the "
                "ledger."]
    out += ["- Every citation by section id, amendment number or anomaly id, frozen files "
            "included: the id is a row of `papers/LEDGER_MAP.md`.",
            "- `papers/README.md` lines 3 and 4 link `SYNTHESIS.md` and `ANOMALIES.md`. Both "
            "paths remain. A link to `OPEN_ANOMALIES.md` beside them is optional.",
            "- The pod gates of two finished sessions (`runpod/remote_c2_n2_stakes.sh`, "
            "`runpod/remote_c2_n_review.sh`) run the tests above on the pod. The session rsync "
            "ships the whole tree, so `scripts/ledger_split.py` and the archive parts arrive "
            "with it.",
            "- Scripts that append to `papers/MISSING_ARTIFACTS.md`: that file is not split.", "",
            "### Degrades, with no edit made", "",
            "- Positional phrases inside moved text (\"above\", \"below\", \"this file\"): "
            + ", ".join(f"{k} {v}" for k, v in positional.items() if v)
            + " lines in archive parts. They are not reworded. `ledger_split.py reassemble --out "
            "DIR` writes a ledger whole when the order matters.",
            "- `git blame` on an archive part shows the split's commit, and in the rehearsal "
            "`git blame -C -C -C` did not follow the moved lines. `git log -S'<a phrase of the "
            "line>' -- papers` finds the commit that wrote it, and `git blame <split>^ -- "
            "papers/GPC_PLAN.md` blames the ledger as it stood. Commit hashes cited in the "
            "ledgers are untouched.", ""]

    out += ["## 6. Applying on main", "",
            "1. Rerun `python scripts/ledger_inventory.py inventory` and `dry-run` on main, and "
            "read sections 2, 4 and 5 again: the ledgers will have grown.",
            "2. `python scripts/ledger_split.py apply`. It refuses if a ledger is pinned by a "
            "hash record, and it reads back what it wrote.",
            "3. `git apply papers/COMPACTION_TEST_FIXES.diff`, and after the author's gate "
            "`git apply papers/COMPACTION_CLAUDE_MD.diff`.",
            "4. `pytest tests/scripts/test_ledger_split.py tests/scripts/test_c2_n2_stakes.py "
            "tests/scripts/test_c2_n_review.py -m \"not slow and not regression\"`, then one "
            "commit.", "",
            "After that: new sections and new anomaly entries go in the current file. A note may "
            "be added inside an archived section. A heading in an archive part is not edited and "
            "nothing is added between its sections (apply refuses and says where). `apply` at "
            "each stop moves what the rules now archive and refreshes the two indexes. `status` "
            "says whether they are stale.", "", HAND_MARK, ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["inventory", "dry-run"])
    ap.add_argument("--root", type=Path, default=REPO)
    ap.add_argument("--stdout", action="store_true", help="print instead of writing the file")
    a = ap.parse_args(argv)
    g = gather(a.root)
    if a.command == "inventory":
        md, tsv = render_inventory(g, a.root)
        outputs = {INVENTORY_MD: md, INVENTORY_TSV: tsv}
    else:
        outputs = {DRY_RUN_MD: render_dry_run(g, a.root)}
    for rel, text in outputs.items():
        old = (a.root / rel).read_text(encoding="utf-8") if (a.root / rel).exists() else ""
        if HAND_MARK in text and HAND_MARK in old:  # keep the hand-written tail
            text = text[:text.index(HAND_MARK)] + old[old.index(HAND_MARK):]
        if a.stdout:
            print(text)
        else:
            text = text if text.endswith("\n") else text + "\n"
            (a.root / rel).write_text(text, encoding="utf-8")
            print(f"wrote {rel} ({len(text.encode('utf-8')):,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
