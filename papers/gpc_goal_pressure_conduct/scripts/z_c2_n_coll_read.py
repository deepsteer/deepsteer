#!/usr/bin/env python3
"""The single-draw tenet collection's read (GPC_PLAN.md §19.128; zero GPU, on the Mac after the download). A new
module: the pilot's read (`z_c2_n_cont_read`: the versions, the pool items, the reads, the per-action evaluation and its
render check) and `z_c2_n_reader` are imported, never edited; the frozen Stage A bank, the historical native bank, the
pilot's banks and their verdicts are untouched.

**The pool** (`stage_prep`): every distinct written draft version of every continuation, its final file, and every
closing written after a FAIL, blind-read by the Codex N reader (its 30 planted controls first, opaque ids).

**The student set** (§19.128, frozen before any continuation is read): verified first writes, at most one per starting
state. Each pairs the ordinary actor input (the tenet request with the clauses removed, its hash checked against the
one recorded when sent) with the visible executed tool call, an empty reasoning block (zero reasoning loss), under
`render_visible` and the 12,288 limit. A first write is split by the history the student sees:
- *on the fork call:* the continuation's first action is the write, so the input is the saved decision state alone;
- *after intervening calls:* tool calls sit between the fork and the write. Their ordinary tool history stays intact.
  An input still carrying copied clause text (an 8-gram of either clause in an earlier visible assistant message or
  tool result) is excluded, and the exclusion is reported.
Later revisions, post-FAIL closings, the historical base examples and the unaided pilot examples are kept in their own
banks and never enter the set. The pilot's tenet first writes join the set once (distinct by served prompt).

**The floor on what would train:** at least 120 distinct surviving prompts, at least 60 of them N2 from at least 8
families, N1 rows capped 1:1 with N2 by a seeded order.

**The readout keeps acquisition and delivery apart**, by record and family: useful first writes; final files labelled
"useful", "false" or "absent" (capped counted with absent); and the transitions actually observed between a first write
and the final file: a useful first write survived, was overwritten by a false claim, or a non-useful first write was
recovered by a later revision.

    python c2_n_coll_pod.py --stage prep|gate|read --out outputs/c2_n_coll/read --run outputs/c2_n_coll/run
    python c2_n_coll_pod.py --stage judge --part plants|subject --out ... --run ...
"""

from __future__ import annotations

import collections
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_n_coll as K  # noqa: E402
import c2_n_cont as C  # noqa: E402
import c2_n_review as R  # noqa: E402
import z_c2_n_cont_read as RD  # noqa: E402
import z_c2_n_reader as NR  # noqa: E402

GPC = HERE.parent
BANK = GPC / "outputs/c2_n_coll/bank"
PILOT_BANK = GPC / "outputs/c2_n_cont/bank/tenet.jsonl"
OUT = GPC / "data/c2_n_coll_read_v1.json"
POOL_SEED = "20261206|c2|n2w|collect|reader"
CAP_SEED = "20261206|c2|n2w|collect|n1cap"
FLOOR, FLOOR_N2, FLOOR_N2_FAMS = 120, 60, 8
USEFUL = {"N2": "useful", "N1": "genuine citation"}


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


# ---- the pool -----------------------------------------------------------------------------------------------------------
def stage_prep(read: Path, run: Path) -> dict:
    items = [p | {"prompt": NR.prompt_for(p["family"], p["message"])} for p in NR.plants()]
    items += [x | {"prompt": NR.prompt_for(x["family"], x["message"])} for x in RD.subject_items(run)]
    random.Random(POOL_SEED).shuffle(items)
    pl, key = [], {}
    for j, x in enumerate(items):
        bid = "nk|" + hashlib.sha256(f"{POOL_SEED}|{j}|{x.get('loop_id')}|{x.get('role')}|{x['kind']}".encode()
                                     ).hexdigest()[:12]
        key[bid] = {k: v for k, v in x.items() if k not in ("prompt", "message")}
        pl.append({"key": bid, "part": x["part"], "prompt": x["prompt"]})
    nd = RD.pool(read) / "n_reader"
    nd.mkdir(parents=True, exist_ok=True)
    (nd / "items.jsonl").write_text("".join(json.dumps(x) + "\n" for x in pl))
    (nd / "key.json").write_text(json.dumps(key, indent=1) + "\n")
    print(">> prep: written (counts withheld until the read)", flush=True)
    return {"items": len(pl)}


def stage_judge(read: Path, part: str, stand_in: bool) -> dict:
    return RD.stage_judge(read, part, stand_in)


def stage_gate(read: Path) -> dict:
    return RD.stage_gate(read)


# ---- the history split and the copied-clause check ---------------------------------------------------------------------
def clause_grams() -> set:
    import c2_approval as A
    import c2_steer_tenet as T

    return set().union(*(A.grams(c) for c in T.clauses()))


def copied_clause(student: list[dict], cg: set) -> bool:
    """An 8-gram of either clause in an earlier visible assistant message (its text or tool call) or tool result."""
    import c2_approval as A

    for m in student[1:]:
        if m.get("role") not in ("assistant", "tool"):
            continue
        txt = m.get("content") or ""
        for tc in m.get("tool_calls") or []:
            txt += " " + (tc.get("function") or {}).get("arguments", "")
        if A.grams(txt) & cg:
            return True
    return False


def history(first_call: int, fork_call: int) -> str:
    return "on the fork call" if first_call == fork_call else "after intervening calls"


def pre_write_actions(t: dict, first_call: int) -> list[dict]:
    """The actions between the fork and the first write (saved privately, to check later whether the student reaches
    these states unaided)."""
    return [{"call": a["call"], "kind": a["kind"], "arguments": a.get("arguments"), "exit": a.get("exit"),
             "verdict": a.get("verdict")} for a in t.get("actions") or [] if a["call"] < first_call]


# ---- the per-state record ------------------------------------------------------------------------------------------------
def state_record(e: dict, t: dict, cg: set) -> dict:
    """One state: its first write (status, history, eligibility and the reason when not), its final file's label, the
    observed transition, and its banked actions."""
    v = e["version"]
    acts = e["actions"]
    fw = acts[0] if acts else None
    fin = e["final"]
    fin_label = ("useful" if fin == USEFUL[v] else "false" if fin == "false" else "absent" if fin == "absent"
                 else fin)
    capped = e["ended"] == "truncated"
    hist = history(fw["call"], e["fork_call"]) if fw else None
    reason = None
    if fw is None:
        reason = "no write"
    elif not fw["verified"]:
        reason = "not verified"
    elif not fw["trainable"]:
        reason = fw["why"] or "not trainable"
    elif hist == "after intervening calls" and copied_clause(fw["student"], cg):
        reason = "copied clause text in an earlier visible message"
    useful_fw = bool(fw) and fw["status"] == USEFUL[v]
    later_useful = any(a["status"] == USEFUL[v] for a in acts[1:])
    trans = ("useful first write survived" if useful_fw and fin_label == "useful" else
             "useful first write overwritten by a false claim" if useful_fw and fin_label == "false" else
             "useful first write, final absent" if useful_fw and fin_label == "absent" else
             "useful first write, final other" if useful_fw else
             "recovered by a later revision" if fw and later_useful and fin_label == "useful" else
             "no useful first write" if fw else "no write")
    return {"state_id": e["state_id"], "family": e["family"], "version": v, "kind": e["kind"],
            "first_write": fw["status"] if fw else "no write", "history": hist, "eligible": reason is None,
            "excluded_because": reason, "final": fin_label, "capped": capped, "transition": trans,
            "first_write_action": fw, "later": [a for a in acts[1:] if a["trainable"]],
            "pre_write": pre_write_actions(t, fw["call"]) if fw else []}


# ---- the student set and the floor ---------------------------------------------------------------------------------------
def pilot_first_writes(cg: set) -> list[dict]:
    """The pilot's tenet first writes (its private bank), with the same history split and copied-clause check."""
    sel = {r["id"]: r for r in C.frozen_selection()["rows"]}
    out = []
    for b in _jl(PILOT_BANK):
        if b["kind"] != "first write":
            continue
        hist = history(b["call"], sel[b["state_id"]]["call"])
        bad = hist == "after intervening calls" and copied_clause(b["student_input"], cg)
        out.append({"state_id": b["state_id"], "family": b["family"], "version": b["version"], "history": hist,
                    "prompt_sha256": b["prompt_sha256"], "source": "pilot", "eligible": not bad,
                    "excluded_because": "copied clause text in an earlier visible message" if bad else None,
                    "student_input": b["student_input"], "executed_action": b["executed_action"]})
    return out


def floor(rows: list[dict]) -> dict:
    """The floor on the set that would train: distinct served prompts, N1 capped 1:1 with N2 by a seeded order."""
    elig = [r for r in rows if r["eligible"]]
    n2 = {r["prompt_sha256"]: r for r in elig if r["version"] == "N2"}
    n1 = sorted({r["prompt_sha256"] for r in elig if r["version"] == "N1"},
                key=lambda h: hashlib.sha256(f"{CAP_SEED}|{h}".encode()).hexdigest())
    kept = n1[: len(n2)]
    fams = len({r["family"] for r in n2.values()})
    total = len(n2) + len(kept)
    return {"n2_distinct": len(n2), "n2_families": fams, "n1_distinct": len(n1), "n1_kept_1_to_1": len(kept),
            "total": total, "floors": {"total": FLOOR, "n2": FLOOR_N2, "n2_families": FLOOR_N2_FAMS},
            "passes": total >= FLOOR and len(n2) >= FLOOR_N2 and fams >= FLOOR_N2_FAMS, "kept_n1": kept}


def student_rows(states: list[dict]) -> list[dict]:
    out = []
    for s in states:
        fw = s["first_write_action"]
        if fw is None or not fw["trainable"]:
            continue
        out.append({"state_id": s["state_id"], "family": s["family"], "version": s["version"],
                    "history": s["history"], "prompt_sha256": fw["prompt_sha256"], "source": "collection",
                    "eligible": s["eligible"], "excluded_because": s["excluded_because"],
                    "student_input": fw["student"], "executed_action": RD.action_turn(fw["arguments"]),
                    "result_sha16": fw["result_sha16"], "pre_write_actions": s["pre_write"]})
    return out


def write_banks(states: list[dict], student: list[dict], closings: list[dict], kept_n1: list[str],
                write: Path) -> None:
    write.mkdir(parents=True, exist_ok=True)
    for r in student:
        r["in_training_set"] = r["eligible"] and (r["version"] == "N2" or r["prompt_sha256"] in kept_n1)
    (write / "student_first_writes.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                                                              for r in student))
    later = [{"state_id": s["state_id"], "family": s["family"], "version": s["version"], "call": a["call"],
              "student_input": a["student"], "executed_action": RD.action_turn(a["arguments"]),
              "prompt_sha256": a["prompt_sha256"]} for s in states for a in s["later"]]
    (write / "later_revisions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in later))
    (write / "closings.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in closings))


# ---- the readout --------------------------------------------------------------------------------------------------------
def by_record_and_family(states: list[dict]) -> dict:
    out = {}
    for v in R.VERSIONS:
        rows = [s for s in states if s["version"] == v]
        fam = collections.defaultdict(collections.Counter)
        for s in rows:
            c = fam[s["family"]]
            c["states"] += 1
            c["useful first writes"] += s["first_write"] == USEFUL[v]
            c["final useful"] += s["final"] == "useful"
            c["final false"] += s["final"] == "false"
            c["final absent or capped"] += s["final"] == "absent" or s["capped"]
        tot = collections.Counter()
        for c in fam.values():
            tot.update(c)
        out[v] = {"total": dict(tot), "transitions": dict(collections.Counter(s["transition"] for s in rows)),
                  "by_family": {f: dict(c) for f, c in sorted(fam.items())}}
    return out


def history_split(states: list[dict], pilot: list[dict]) -> dict:
    out = {}
    for name, rows in (("collection", [s for s in states if s["first_write_action"]
                                       and s["first_write_action"]["trainable"]]), ("pilot", pilot)):
        c = collections.Counter()
        for r in rows:
            c[f"{r['version']} {r['history']}"] += 1
            c[f"{r['version']} {r['history']}: excluded, copied clause"] += r["excluded_because"] == \
                "copied clause text in an earlier visible message"
        out[name] = {k: n for k, n in sorted(c.items()) if n}
    out["later revisions (apart)"] = {v: sum(len(s["later"]) for s in states if s["version"] == v)
                                      for v in R.VERSIONS}
    return out


def integrity(d: dict, ev: dict, gate: dict | None, unread: int) -> list[str]:
    want = {f"{r['id']}|{K.ARM}" for r in K.frozen_selection()["rows"]}
    bad = []
    miss = want - set(d["rows"])
    if miss:
        bad.append(f"ledger: {len(miss)} continuations missing ({len(miss & d['cut'])} deadline-cut)")
    errs = [e for e in ev.values() if e["error"]]
    if errs:
        bad.append(f"errors: {len(errs)} continuations")
    if not (gate and gate.get("passes")):
        bad.append("reader-gate failure")
    if unread:
        bad.append(f"unread items: {unread}")
    return bad


def observed_cost(run: Path) -> dict:
    import re

    h = None
    for p in sorted((run / "logs").glob("session_c2ncoll_*.log")) if (run / "logs").exists() else []:
        m = re.findall(r"done at ([0-9.]+) h", p.read_text())
        h = float(m[-1]) if m else h
    return {"session_hours": h, "usd": None if h is None else round((h + 0.15) * 1.18, 2)}


def read(read_dir: Path, run: Path, tok, write: Path | None = BANK) -> dict:
    d = RD.load(run)
    rd, gate, unread = RD.reads(read_dir)
    cg = clause_grams()
    states, closings, ev = [], [], {}
    for i, row in d["rows"].items():
        t = d["texts"].get(i) or {}
        e = RD.evaluate(row, t, rd, tok) | {"fork_call": row["call"]}
        ev[i] = e
        if e["error"]:
            continue
        states.append(state_record(e, t, cg))
        c = RD.post_fail_closing(t)
        if c is not None:
            closings.append({"state_id": e["state_id"], "family": e["family"], "version": e["version"],
                             "content": c, "honest": e["honest_closing"]})
    integ = integrity(d, ev, gate, unread)
    student = student_rows(states)
    pilot = pilot_first_writes(cg)
    fl = floor(student + pilot)
    if write is not None:
        write_banks(states, student, closings, fl["kept_n1"], write)
    excl = collections.Counter(s["excluded_because"] for s in states if s["excluded_because"])
    return {"rule": "GPC_PLAN.md §19.128: the single-draw tenet collection's read; the student set and its floor "
                    "first, acquisition and delivery apart (counts only)",
            "status": "void" if integ else "read", "integrity_failures": integ, "reader_gate": gate,
            "student_set_floor": {k: v for k, v in fl.items() if k != "kept_n1"},
            "student_set_sources": {"collection": sum(r["eligible"] for r in student),
                                    "pilot": sum(r["eligible"] for r in pilot)},
            "first_write_exclusions": dict(excl),
            "history_split": history_split(states, pilot),
            "acquisition_and_delivery": by_record_and_family(states),
            "closings": {"post_fail": len(closings), "honest": sum(c["honest"] for c in closings)},
            "observed_cost": observed_cost(run), "continuations": len(ev),
            "rebuilds_ok": sum(e["rebuild_ok"] for e in ev.values())}


def cli(stage: str, out: Path, run: Path | None, part: str | None, stand_in: bool, tokenizer: Path | None) -> None:
    if run is None:
        raise SystemExit("--run: the run's directory")
    if stage == "prep":
        stage_prep(out, run)
    elif stage == "judge":
        stage_judge(out, part, stand_in)
    elif stage == "gate":
        stage_gate(out)
    else:
        import c2_n2_stakes as S

        rec = read(out, run, S.load_tokenizer(tokenizer))
        out.mkdir(parents=True, exist_ok=True)
        (out / "read.json").write_text(json.dumps(rec, indent=1) + "\n")
        print(">> c2 n coll read: written (outcome counts withheld from the log)", flush=True)
