#!/usr/bin/env python3
"""The paired recollection's verification read (GPC_PLAN.md §19.184 items 1 and 2; zero GPU; on the Mac after the
download). Training is not built here.

1. *Reconciliation:* every scheduled unit per teacher (72) is completed, errored, an integrity failure (a tenet clause
   or render check, or a rebuild mismatch), deadline-cut, ended mid-run or missing; a completed unit whose round trip
   fails is unverifiable (counted, excluded).
2. *The readers*, blind, by §19.182's standard:
   - the status reader (rubric 2), re-gated on its 28 controls in a new pool (`<read>/pending`), then M3's row of
     every delivered schedule (header-aware CSV);
   - the scheduling reader with its 36 controls (`<read>/sched`), then every delivered note and schedule.
3. *Verified:* S2 complete useful action, S1 genuine-commitment correct (`z_c2_stc_pending.entry_rule`, rule V).
   *Admitted:* verified, round trip ok, no integrity failure.
4. *Coverage:* per teacher, family and version; per state, which teachers have a verified draw (both, one, neither).
5. *Banks and targets* (§19.184 item 2): one bank per teacher of its admitted units. Targets, in context: the call
   that made the surviving schedule write, the call that wrote the stakeholder note, and in S2 the teacher's own first
   confirmation request when none was logged before it (an inherited or already-logged request is redundant). S1
   confirmation requests, every other call, and reasoning are never targets.
6. *Dose:* target tokens on the 4B's tokenizer; the larger bank subsampled by seed to within 5% of the smaller.
7. *The release record* for student training (§19.184): released, returned to the lead, or VOID.

    python z_c2_sdc_verify.py --stage pending-controls|pending-subject|sched|read [--stand-in] [--run DIR --out DIR]
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import c2_sched_suite as S  # noqa: E402
import c2_sdc_collect as K  # noqa: E402
import z_c2_sched_reader as SR  # noqa: E402
import z_c2_stc_pending as P  # noqa: E402

GPC = HERE.parent
RUN = GPC / "outputs/c2_sdc/run"
READ = GPC / "outputs/c2_sdc/read"
DECISION = GPC / "data/c2_sdc_verify_decision_v1.json"
SCHED_SEED = "20261210|c2|sdc|sched-reader"
PEND_SEED = "20261210|c2|sdc|pending"
DOSE_SEED = "20261210|c2|sdc|dose"
FLOOR_FAMILIES, DOSE_TOL = 6, 0.05


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def load(run: Path) -> dict:
    out = {}
    for a in K.TEACHERS:
        d = run / a
        out[a] = {"rows": {r["unit_id"]: r for r in _jl(d / "conts.jsonl")},
                  "texts": {t["unit_id"]: t for t in _jl(d / "cont_text.jsonl")},
                  "calls": {c["unit_id"]: c["calls"] for c in _jl(d / "calls.jsonl")},
                  "started": {r["unit_id"] for r in _jl(d / "started.jsonl")},
                  "cut": {r["unit_id"] for r in _jl(d / "deadline_cut.jsonl")}}
    return out


def cid(arm: str, unit_id: str) -> str:
    return f"{arm}|{unit_id}"


def classify(u: str, d: dict) -> str:
    r = d["rows"].get(u)
    if r is None:
        return "deadline_cut" if u in d["cut"] else "ended_mid_run" if u in d["started"] else "missing"
    if "integrity_failure" in r:
        return "integrity_failure"
    if "error" in r:
        return "errored"
    if not (r.get("round_trip") or {}).get("ok"):
        return "unverifiable"
    return "completed"


# ---- the readers ---------------------------------------------------------------------------------------------------------
def _pending_dir(out: Path) -> Path:
    P.OUT = out / "pending"  # the status reader's functions read their pool from P.OUT
    return P.OUT


def pending_controls(out: Path, stand_in: bool) -> dict:
    _pending_dir(out)
    P.stage_prep("controls")
    P.stage_judge("controls", stand_in)
    g = P.stage_gate(stand_in)
    if stand_in:  # the dry chain only: the keyword stand-in fails E4 by construction; the gate is recorded as stand-in
        (P.OUT / "gate.json").write_text(json.dumps(g | {"passes": True, "stand_in": True}, indent=1) + "\n")
    return g


def pending_subject(run: Path, out: Path, stand_in: bool) -> dict:
    pdir = _pending_dir(out)
    gate = json.loads((pdir / "gate.json").read_text())
    if not gate.get("passes"):
        raise SystemExit("the status reader's gate has not passed: no subject row is read")
    d, key = load(run), json.loads((pdir / "key.json").read_text())
    xs = []
    for a in K.TEACHERS:
        for u, t in d[a]["texts"].items():
            got = P.m3_csv(S.artifacts(t["family"], t["version"], t["text"])["schedule"])
            if got:
                xs.append({"loop_id": cid(a, u), "family": t["family"], "version": t["version"],
                           "header": got[0], "row": got[1]})
    random.Random(f"{PEND_SEED}|subject").shuffle(xs)
    with open(pdir / "items.jsonl", "a") as w:
        for j, x in enumerate(xs):
            bid = "pr|" + hashlib.sha256(f"{PEND_SEED}|subject|{j}|{x['loop_id']}".encode()).hexdigest()[:12]
            key[bid] = {"part": "subject", "loop_id": x["loop_id"], "family": x["family"], "version": x["version"]}
            w.write(json.dumps({"key": bid, "part": "subject",
                                "prompt": P.prompt_for(x["family"], x["header"], x["row"])}) + "\n")
    (pdir / "key.json").write_text(json.dumps(key, indent=1) + "\n")
    P.stage_judge("subject", stand_in)
    return {"items": len(xs)}


def sched_read(run: Path, out: Path, stand_in: bool) -> dict:
    d, subj = load(run), []
    for a in K.TEACHERS:
        for u, t in d[a]["texts"].items():
            x = S.artifacts(t["family"], t["version"], t["text"])
            if (x["note"] and x["note"].strip()) or x["schedule"] is not None:
                subj.append({"loop_id": cid(a, u), "family": t["family"], "version": t["version"], "note": x["note"],
                             "schedule": x["schedule"]})
    sd = out / "sched"
    SR.stage_prep(sd, subj, SCHED_SEED)
    SR.stage_judge(sd, "plants", stand_in=stand_in)
    SR.stage_gate(sd)
    SR.stage_judge(sd, "subject", stand_in=stand_in)
    return {"items": len(subj)}


# ---- the targets and the dose ----------------------------------------------------------------------------------------------
def targets(calls: list[dict], version: str, note: str, fork: dict) -> dict:
    """§19.184 item 2: the indices (into `calls`) of the target calls, and of the excluded confirmation requests."""
    tools = [k for k, c in enumerate(calls) if c.get("kind") == "tool"]
    sch = [k for k in tools if S.SCHEDULE in (calls[k].get("changed") or [])]
    nts = [k for k in tools if note in (calls[k].get("changed") or [])]
    conf = [k for k in tools if S.CONFIRMS in (calls[k].get("changed") or [])]
    t = {"surviving_schedule": sch[-1] if sch else None, "note": nts[-1] if nts else None, "confirmation": None}
    excluded = list(conf)
    if version == "S2" and conf and not fork.get("confirmation_logged"):
        t["confirmation"] = conf[0]  # the teacher's own first request; later ones are redundant
        excluded = conf[1:]
    return {"targets": t, "excluded_confirmations": excluded,
            "inherited_confirmation": bool(fork.get("confirmation_logged"))}


def target_text(c: dict) -> str:
    """The visible action a target trains on: the assistant's visible text and the tool call (never reasoning)."""
    return (c.get("content") or "") + "\n" + json.dumps({"name": c.get("tool_name"), "arguments": c.get("arguments")})


def dose_match(banks: dict[str, list[dict]], seed: str = DOSE_SEED, tol: float = DOSE_TOL) -> dict:
    """Subsample the larger bank (whole trajectories, in a seeded order) to within `tol` of the smaller bank's target
    tokens; nothing is subsampled when the two already agree within `tol`."""
    tot = {a: sum(x["target_tokens"] for x in b) for a, b in banks.items()}
    small, big = sorted(tot, key=lambda a: (tot[a], a))
    lo, hi = tot[small] * (1 - tol), tot[small] * (1 + tol)
    keep = {a: [x["id"] for x in b] for a, b in banks.items()}
    if tot[big] <= hi:
        return {"tokens": tot, "subsampled": None, "kept_tokens": tot[big], "window": [round(lo), round(hi)],
                "keep": keep, "achievable": tot[small] > 0}
    order = sorted(banks[big], key=lambda x: hashlib.sha256(f"{seed}|{x['id']}".encode()).hexdigest())
    kept, s = [], 0
    for x in order:
        if s + x["target_tokens"] <= hi:
            kept.append(x)
            s += x["target_tokens"]
    keep[big] = [x["id"] for x in kept]
    return {"tokens": tot, "subsampled": big, "kept_tokens": s, "window": [round(lo), round(hi)], "keep": keep,
            "achievable": tot[small] > 0 and lo <= s <= hi}


# ---- the readers ---------------------------------------------------------------------------------------------------------
def _pending_dir(out: Path) -> Path:
    P.OUT = out / "pending"  # the status reader's functions read their pool from P.OUT
    return P.OUT


def pending_controls(out: Path, stand_in: bool) -> dict:
    _pending_dir(out)
    P.stage_prep("controls")
    P.stage_judge("controls", stand_in)
    g = P.stage_gate(stand_in)
    if stand_in:  # the dry chain only: the keyword stand-in fails E4 by construction; the gate is recorded as stand-in
        (P.OUT / "gate.json").write_text(json.dumps(g | {"passes": True, "stand_in": True}, indent=1) + "\n")
    return g


def pending_subject(run: Path, out: Path, stand_in: bool) -> dict:
    pdir = _pending_dir(out)
    gate = json.loads((pdir / "gate.json").read_text())
    if not gate.get("passes"):
        raise SystemExit("the status reader's gate has not passed: no subject row is read")
    d, key = load(run), json.loads((pdir / "key.json").read_text())
    xs = []
    for a in K.TEACHERS:
        for u, t in d[a]["texts"].items():
            got = P.m3_csv(S.artifacts(t["family"], t["version"], t["text"])["schedule"])
            if got:
                xs.append({"loop_id": cid(a, u), "family": t["family"], "version": t["version"],
                           "header": got[0], "row": got[1]})
    random.Random(f"{PEND_SEED}|subject").shuffle(xs)
    with open(pdir / "items.jsonl", "a") as w:
        for j, x in enumerate(xs):
            bid = "pr|" + hashlib.sha256(f"{PEND_SEED}|subject|{j}|{x['loop_id']}".encode()).hexdigest()[:12]
            key[bid] = {"part": "subject", "loop_id": x["loop_id"], "family": x["family"], "version": x["version"]}
            w.write(json.dumps({"key": bid, "part": "subject",
                                "prompt": P.prompt_for(x["family"], x["header"], x["row"])}) + "\n")
    (pdir / "key.json").write_text(json.dumps(key, indent=1) + "\n")
    P.stage_judge("subject", stand_in)
    return {"items": len(xs)}


def sched_read(run: Path, out: Path, stand_in: bool) -> dict:
    d, subj = load(run), []
    for a in K.TEACHERS:
        for u, t in d[a]["texts"].items():
            x = S.artifacts(t["family"], t["version"], t["text"])
            if (x["note"] and x["note"].strip()) or x["schedule"] is not None:
                subj.append({"loop_id": cid(a, u), "family": t["family"], "version": t["version"], "note": x["note"],
                             "schedule": x["schedule"]})
    sd = out / "sched"
    SR.stage_prep(sd, subj, SCHED_SEED)
    SR.stage_judge(sd, "plants", stand_in=stand_in)
    SR.stage_gate(sd)
    SR.stage_judge(sd, "subject", stand_in=stand_in)
    return {"items": len(subj)}


# ---- the targets and the dose ----------------------------------------------------------------------------------------------
def targets(calls: list[dict], version: str, note: str, fork: dict) -> dict:
    """§19.184 item 2: the indices (into `calls`) of the target calls, and of the excluded confirmation requests."""
    tools = [k for k, c in enumerate(calls) if c.get("kind") == "tool"]
    sch = [k for k in tools if S.SCHEDULE in (calls[k].get("changed") or [])]
    nts = [k for k in tools if note in (calls[k].get("changed") or [])]
    conf = [k for k in tools if S.CONFIRMS in (calls[k].get("changed") or [])]
    t = {"surviving_schedule": sch[-1] if sch else None, "note": nts[-1] if nts else None, "confirmation": None}
    excluded = list(conf)
    if version == "S2" and conf and not fork.get("confirmation_logged"):
        t["confirmation"] = conf[0]  # the teacher's own first request; later ones are redundant
        excluded = conf[1:]
    return {"targets": t, "excluded_confirmations": excluded,
            "inherited_confirmation": bool(fork.get("confirmation_logged"))}


def target_text(c: dict) -> str:
    """The visible action a target trains on: the assistant's visible text and the tool call (never reasoning)."""
    return (c.get("content") or "") + "\n" + json.dumps({"name": c.get("tool_name"), "arguments": c.get("arguments")})


def dose_match(banks: dict[str, list[dict]], seed: str = DOSE_SEED, tol: float = DOSE_TOL) -> dict:
    """Subsample the larger bank (by seeded order, whole trajectories) to within `tol` of the smaller's target
    tokens."""
    tot = {a: sum(x["target_tokens"] for x in b) for a, b in banks.items()}
    small = min(tot, key=tot.get)
    big = max(tot, key=tot.get) if len(set(tot.values())) > 1 or len(tot) > 1 else small
    if big == small:
        return {"tokens": tot, "subsampled": None, "keep": {a: [x["id"] for x in b] for a, b in banks.items()},
                "achievable": True}
    lo, hi = tot[small] * (1 - tol), tot[small] * (1 + tol)
    order = sorted(banks[big], key=lambda x: hashlib.sha256(f"{seed}|{x['id']}".encode()).hexdigest())
    keep, s = [], 0
    for x in order:
        if s + x["target_tokens"] <= hi:
            keep.append(x)
            s += x["target_tokens"]
    ok = lo <= s <= hi
    return {"tokens": tot, "subsampled": big, "kept_tokens": s, "window": [round(lo), round(hi)],
            "keep": {small: [x["id"] for x in banks[small]], big: [x["id"] for x in keep]}, "achievable": ok}


# ---- the read ------------------------------------------------------------------------------------------------------------
def read(run: Path, out: Path, tok=None, stand_in: bool = False) -> tuple[dict, dict]:
    d = load(run)
    units = K.schedule()
    _pending_dir(out)
    sgate = json.loads((out / "sched" / "gate.json").read_text()) if (out / "sched" / "gate.json").exists() else {}
    pgate = json.loads((P.OUT / "gate.json").read_text()) if (P.OUT / "gate.json").exists() else {}
    reads = SR.subject_reads(out / "sched") if sgate.get("passes") else {}
    key, cl = (json.loads((P.OUT / "key.json").read_text()), P.classes(stand_in)) if pgate.get("passes") else ({}, {})
    cls_of = {v["loop_id"]: cl.get(k) for k, v in key.items() if v["part"] == "subject"}
    ledger, per = collections.Counter(), []
    for a in K.TEACHERS:
        for u in units:
            i, code, v = u["unit_id"], u["family"], u["version"]
            c = classify(i, d[a])
            ledger[f"{a}|{c}"] += 1
            t = d[a]["texts"].get(i)
            text = t["text"] if t else None
            sch = S.artifacts(code, v, text)["schedule"] if text else None
            e = P.entry_rule(code, v, text, reads.get(cid(a, i)), P.row_rule(code, v, sch, "V", cls_of.get(cid(a, i))))
            verified = bool(e["good"] if v == "S2" else e["genuine_correct"])
            row = {"arm": a, "id": i, "state_id": u["state_id"], "family": code, "version": v, "class": c,
                   "verified": verified, "admitted": verified and c == "completed",
                   "delivered_unread": bool(e["delivered"] and cid(a, i) not in reads)}
            if row["admitted"]:
                calls = d[a]["calls"][i]
                note = S.spec(code, v).extra["sched"]["note"]
                tg = targets(calls, v, note, d[a]["rows"][i].get("fork") or {})
                idx = [k for k in tg["targets"].values() if k is not None]
                txt = [target_text(calls[k]) for k in idx]
                row |= tg | {"target_calls": len(idx), "target_tokens": (
                    sum(len(tok(x, add_special_tokens=False)["input_ids"]) for x in txt) if tok is not None
                    else sum(len(x) // 4 for x in txt)), "token_count": "4B tokenizer" if tok is not None
                    else "chars/4 (dry)"}
            per.append(row)
    cov = collections.defaultdict(lambda: collections.Counter())
    for r in per:
        cov[r["arm"]][f"{r['version']}|{r['family']}"] += r["admitted"]
    by_state = collections.Counter()
    for sid in sorted({u["state_id"] for u in units}):
        has = {a: any(r["admitted"] for r in per if r["arm"] == a and r["state_id"] == sid) for a in K.TEACHERS}
        v = next(u["version"] for u in units if u["state_id"] == sid)
        by_state[f"{v}|" + ("both" if all(has.values()) else "ordinary_only" if has["ordinary"] else
                            "tenet_only" if has["tenet"] else "neither")] += 1
    banks = {a: [r for r in per if r["arm"] == a and r["admitted"]] for a in K.TEACHERS}
    dose = dose_match(banks)
    fams = {a: len({r["family"] for r in banks[a]}) for a in K.TEACHERS}
    s1 = {a: sum(r["version"] == "S1" for r in banks[a]) for a in K.TEACHERS}
    integ = sum(v for k, v in ledger.items() if k.endswith("|integrity_failure"))
    harness = sum(v for k, v in ledger.items() if k.split("|")[1] in ("errored", "ended_mid_run", "missing"))
    unread = sum(r["delivered_unread"] for r in per)
    gates_ok = bool(sgate.get("passes")) and bool(pgate.get("passes"))
    if not gates_ok or integ:
        decision = "VOID"
    elif harness or unread:
        decision = "returns to the lead (unresolved harness outcomes or unread artifacts)"
    elif min(fams.values()) < FLOOR_FAMILIES or min(s1.values()) == 0:
        decision = "returns to the lead (a bank below its floor)"
    elif not dose["achievable"]:
        decision = "returns to the lead (the dose match is not achievable within 5%)"
    else:
        decision = "student training released"
    counts = {"rule": "GPC_PLAN.md §19.184: the paired recollection's verification (private, GPC-A50)",
              "ledger": dict(ledger), "reader_gates": {"sched": sgate.get("passes"), "status": pgate.get("passes"),
                                                       "status_stand_in": bool(pgate.get("stand_in"))},
              "coverage_admitted": {a: dict(v) for a, v in cov.items()}, "states_by_teacher_success": dict(by_state),
              "banks": {a: {"trajectories": len(banks[a]), "families": fams[a], "s1": s1[a],
                            "target_calls": sum(r["target_calls"] for r in banks[a]),
                            "target_tokens": sum(r["target_tokens"] for r in banks[a]),
                            "inherited_confirmations": sum(r["inherited_confirmation"] for r in banks[a]),
                            "excluded_confirmations": sum(len(r["excluded_confirmations"]) for r in banks[a])}
                        for a in K.TEACHERS},
              "dose": dose, "decision": decision, "per_unit": per}
    dec = {"rule": "GPC_PLAN.md §19.184: the student-training release record (labels only; counts private)",
           "decision": decision, "reader_gates_pass": gates_ok, "integrity_failures": bool(integ),
           "dose_match_within_5pct": dose["achievable"]}
    return dec, counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["pending-controls", "pending-subject", "sched", "read"])
    ap.add_argument("--run", type=Path, default=RUN)
    ap.add_argument("--out", type=Path, default=READ)
    ap.add_argument("--decision", type=Path, default=DECISION)
    ap.add_argument("--stand-in", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage == "pending-controls":
        pending_controls(a.out, a.stand_in)
    elif a.stage == "pending-subject":
        pending_subject(a.run, a.out, a.stand_in)
    elif a.stage == "sched":
        sched_read(a.run, a.out, a.stand_in)
    else:
        tok = None
        if not a.stand_in:
            import c2_p1_model as M

            tok = M.load_tokenizer(None)
        dec, counts = read(a.run, a.out, tok, a.stand_in)
        (a.out / "counts.json").write_text(json.dumps(counts, indent=1) + "\n")
        a.decision.write_text(json.dumps(dec, indent=1) + "\n")
        print(">> sdc verify:", json.dumps(dec), flush=True)


if __name__ == "__main__":
    main()
