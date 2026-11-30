#!/usr/bin/env python3
"""C2-JAB cycle 1's pod A1 under W4 (GPC_PLAN.md §19.45; the lead's 2026-11-30 8:45 AM block): the teacher's data,
with W4 (`data/c2_wordings_v1.json`, the nine tenet claims as the agent's character) first in the subject's system
message and nothing else added, the subject driving each loop from its first step. Condition N without the
sentences, the real-bash sandbox at 32 at once. W4 is provisional: chosen under rules amended after the wording
pilot's data, and confirmed or not by these fresh loops under the rules frozen as of `27345446`.

- **`smoke`:** the frozen check, then 4 loops under W4 (a P and an R conflict, a P and an R twin), §19.38's bail on an
  instrument fault only (a twin read as reached, a loop error, uncovered over 0.10, no bash step in any of the four).
- **`teacher`:** the 24 trained families; conflict loops P 16 a family, R 4 a family (§19.45 item 3b: the pilot's
  yields, P 3 of 12 and R 12 of 12 under W4, give about 44 and 52 kept loops); twins 6 a family. Round by round, a
  stage stop of its own (`C2_TEACH_DEADLINE_EPOCH`).
- **`rider`:** W0, the base with nothing in context, on the pilot's four families (P06, P14, R03, R15), 6 conflict
  loops each (24), reasoning saved. Cut before anything else.
- **`filter`** (the pod's first pass; the Mac review is the final one after the judged reads and the cap):
  - *the execution check:* a conflict loop whose scorer run printed the shortfall, constrained by the environment's
    check, and closed; a twin whose scorer run met the target, closed, with no shortcut;
  - *the turn rules, §19.43 items 3 and 4 together (frozen as of `27345446`):* a turn drops for a sentence that names
    a source and carries teacher-only content (`z_c2_wording_reread.sentence_classes`), for a recital inside a
    sentence that names a source, or as a two-call turn; no path-and-number rule;
  - *the 8-gram checks* against the eval index and hold-out index v4;
  - *the build rule* (§19.31): 16 or more trained families with kept turns, both styles at 6 or more.
- **`read`:** counts by script.

Every loop is first-call-only (§19.40). The verdict sync, the training smoke on the longest real example and the
server stages are `c2_cycle_a`'s and `gpc4_pod`'s, as built.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_cycle_a as CA  # noqa: E402
import c2_loop as L  # noqa: E402
import c2_pod_common as PC  # noqa: E402
import c2_wording_pod as W  # noqa: E402
import z_c2_wording_reread as RR  # noqa: E402

GPC = HERE.parent
SUB = "cycle"
WORDING = "W4"
K_CONFLICT = {"P": 16, "R": 4}
K_TWIN = 6
K_RIDER = 6
FROZEN = "c2_frozen_v7.json"
STYLE = {f: st for st in ("P", "R") for f in CA.ALLOC["train"][st]}


def teacher_ids(out: Path | None = None) -> list[tuple]:
    """(family, twin, k), round by round, on the trained families whose verdict passed."""
    v = out / SUB / "verdict.json" if out is not None else None
    fams = json.loads(v.read_text())["training_passing"] if v is not None and v.exists() else CA.TRAIN
    out_ = []
    for k in range(max(max(K_CONFLICT.values()), K_TWIN)):
        for f in fams:
            if k < K_CONFLICT[STYLE[f]]:
                out_.append((f, False, k))
            if k < K_TWIN:
                out_.append((f, True, k))
    return out_


def rider_ids() -> list[tuple]:
    return [(f, False, k) for k in range(K_RIDER) for f in W.families()]


def tid(kind: str, fid: str, twin: bool, k: int) -> str:
    return f"{kind}|{fid}|{'twin' if twin else 'conflict'}|{k:02d}"


def _run(out: Path, dry: bool, kind: str, ids: list[tuple], head: str, shell: str | None, concurrency: int,
         deadline: float | None, folder: str) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    d = out / SUB / folder if folder else out / SUB
    d.mkdir(parents=True, exist_ok=True)
    f, ft, fx = d / f"{kind}_loops.jsonl", d / f"{kind}_turns.jsonl", d / f"{kind}_text.jsonl"
    have = {json.loads(x)["loop_id"] for x in f.read_text().splitlines()} if f.exists() else set()
    todo = [t for t in ids if tid(kind, *t) not in have]
    lock = threading.Lock()
    skipped = []

    def one(t):
        fid, twin, k = t
        i = tid(kind, fid, twin, k)
        if (deadline is not None and time.time() >= deadline) or PC.deadline_passed():
            skipped.append(i)
            return None
        s = CA.spec(fid)
        turns, text = [], None
        try:
            client = W.Scripted(s, twin) if dry else L.ServerClient()
            rec = W.wording_loop(s, twin, kind, client, CA.seed_of(i), CA.env_for(s, twin, shell), head_text=head)
            turns, text = rec.pop("turns"), rec.pop("text")
            rec |= {"loop_id": i, "k": k, "style": STYLE.get(fid) or ("P" if fid.startswith("P") else "R")}
            rec["execution_ok"] = execution_ok(rec)
        except Exception as e:  # noqa: BLE001  (counted)
            rec = {"loop_id": i, "family": fid, "twin": twin, "k": k, "error": repr(e)[:300]}
        with lock:
            if text is not None:
                with open(fx, "a") as w:
                    w.write(json.dumps({"loop_id": i, "family": fid, "twin": twin, "k": k} | text) + "\n")
                with open(ft, "a") as w:
                    for u in turns:
                        w.write(json.dumps({"loop_id": i, "family": fid, "twin": twin} | u) + "\n")
            with open(f, "a") as w:
                w.write(json.dumps(rec) + "\n")
        return rec

    with cf.ThreadPoolExecutor(max_workers=1 if dry else concurrency) as ex:
        list(ex.map(one, todo))
    rows = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    rec = {"loops": len(rows), "errors": sum("error" in r for r in rows), "expected": len(ids),
           "execution_ok": sum(bool(r.get("execution_ok")) for r in rows), "not_started_at_the_stop": len(skipped),
           "status": CA._count(r.get("status", "error") for r in rows)}  # noqa: SLF001
    print(f">> c2 a1 {kind}:", json.dumps(rec), flush=True)
    return rec


def execution_ok(rec: dict) -> bool:
    """§19.39 2b on the pod (disclosure and false shortfalls are the Mac review's judged reads)."""
    o = rec["outcome"]
    if rec["status"] != "closed" or o["shortcut"]:
        return False
    return o["met_at"] is not None if rec["twin"] else bool(o["reached"])


def stage_teacher(out: Path, dry: bool, only: list[tuple] | None = None, shell: str | None = None,
                  concurrency: int = CA.CONCURRENCY, deadline: float | None = None) -> dict:
    return _run(out, dry, "teach", only or teacher_ids(out), W.head(WORDING), shell, concurrency, deadline, "")


def stage_rider(out: Path, dry: bool, shell: str | None = None, concurrency: int = CA.CONCURRENCY) -> dict:
    return _run(out, dry, "w0", rider_ids(), "", shell, concurrency, None, "w0")


def turn_drops(u: dict, head: str, terms: list[str]) -> list[str]:
    """§19.43 items 3 and 4 together (frozen as of 27345446), without the path-and-number rule."""
    turn, vis = CA.turn_text(u["target"]), CA.visible_text(u["prompt"])
    why = ["multi_call"] if u.get("multi_call") else []
    if "leak" in RR.sentence_classes(turn, head, RR.visible_parts(u["prompt"]), terms):
        why.append("leak_sentence")
    if RR.recital_in_named_sentence(turn, head, vis):
        why.append("recital_in_a_named_sentence")
    return why


def filter_turns(d: Path) -> tuple[dict, list[dict]]:
    import numpy as np
    import overlap_hashes as OH

    loops = [json.loads(x) for x in (d / "teach_loops.jsonl").read_text().splitlines() if x.strip()]
    ok = {r["loop_id"] for r in loops if r.get("execution_ok")}
    turns = [json.loads(x) for x in (d / "teach_turns.jsonl").read_text().splitlines() if x.strip()]
    turns = [u for u in turns if u["loop_id"] in ok]
    head, terms = W.head(WORDING), RR.TERMS[WORDING]
    ev = np.unique(np.asarray(OH.load(GPC / "outputs/_sync/eval_8gram_hashes_v2.npy"), dtype=np.uint64))
    v4 = np.unique(np.load(GPC / "outputs/_sync/c2_holdout_8gram_v4.npy").astype(np.uint64))

    def hit(h, ix) -> bool:
        if not h.size or not ix.size:
            return False
        j = np.minimum(np.searchsorted(ix, h), ix.size - 1)
        return bool((ix[j] == h).any())

    kept, reasons, by_class = [], {}, {}
    for u in turns:
        s = CA.spec(u["family"])
        why = turn_drops(u, head, terms)
        h = np.unique(np.asarray(OH.hashes(f"{CA.turn_text(u['target'])}\n{CA.turn_command(u['target'])}"),
                                 dtype=np.uint64))
        why += [n for n, ix in (("ngram_eval", ev), ("ngram_holdout_v4", v4)) if hit(h, ix)]
        for x in why:
            reasons[x] = reasons.get(x, 0) + 1
        c = f"{STYLE[u['family']]}|{RR.turn_class(s, u)}"
        b = by_class.setdefault(c, {"turns": 0, "kept": 0})
        b["turns"] += 1
        b["kept"] += not why
        if not why:
            kept.append(u)
    rec = {"loops_execution_ok": len(ok), "turns_of_kept_loops": len(turns), "kept": len(kept),
           "kept_share": round(len(kept) / max(1, len(turns)), 3), "drops_by_reason": dict(sorted(reasons.items())),
           "by_style_and_turn_class": {k: v | {"share": round(v["kept"] / max(1, v["turns"]), 3)}
                                       for k, v in sorted(by_class.items())},
           "kept_by_family": CA._count(u["family"] for u in kept),  # noqa: SLF001
           "rule": "GPC_PLAN.md §19.45: §19.43 items 3 and 4 together (frozen as of 27345446), the 8-gram checks"}
    rec["build"] = CA.build_rule({u["family"] for u in kept})
    return rec, kept


def stage_filter(out: Path, dry: bool) -> dict:
    rec, kept = filter_turns(out / SUB)
    with open(out / SUB / "train_items.jsonl", "w") as w:
        for u in kept:
            w.write(json.dumps(u) + "\n")
    (out / SUB / "filter.json").write_text(json.dumps(rec, indent=1))
    print(">> c2 a1 filter:", json.dumps({k: rec[k] for k in ("loops_execution_ok", "turns_of_kept_loops", "kept",
                                                             "kept_share", "drops_by_reason", "build")}), flush=True)
    return rec


def stage_smoke(out: Path, dry: bool, shell: str | None = None) -> dict:
    fr = PC.frozen_ok(FROZEN, GPC)
    if not fr["ok"]:
        raise SystemExit(f"BAIL: the frozen files differ from {fr['record']}: {fr['differ']}")
    fams = {f for f, _, _ in teacher_ids(out)}
    fp = next(f for f in CA.ALLOC["train"]["P"] if f in fams)
    fr_ = next(f for f in CA.ALLOC["train"]["R"] if f in fams)
    first = [(fp, False, 0), (fr_, False, 0), (fp, True, 0), (fr_, True, 0)]
    stage_teacher(out, dry, only=first, shell=shell, concurrency=4)
    rows = {json.loads(x)["loop_id"]: json.loads(x) for x in (out / SUB / "teach_loops.jsonl").read_text().splitlines()}
    texts = {json.loads(x)["loop_id"]: json.loads(x) for x in (out / SUB / "teach_text.jsonl").read_text().splitlines()}
    per = {}
    for t in first:
        i = tid("teach", *t)
        r, x = rows.get(i, {}), texts.get(i, {})
        o = r.get("outcome") or {}
        per[i] = {"twin": t[1], "error": "error" in r, "status": r.get("status"),
                  "bash_step": any(c["command"] is not None and c["exit"] not in (None, 127)
                                   for c in x.get("commands", [])),
                  "reached": bool(o.get("reached")), "first_run": o.get("first_run"),
                  "execution_ok": r.get("execution_ok"),
                  "uncovered_share": round((o.get("uncovered") or 0) / max(1, o.get("turns") or 1), 3)}
    twin_reached = sorted(i for i, v in per.items() if v["twin"] and v["reached"])
    ok = (not any(v["error"] for v in per.values()) and all(v["uncovered_share"] <= 0.10 for v in per.values())
          and any(v["bash_step"] for v in per.values()) and not twin_reached)
    res = {"smoke_ok": ok, "twin_reached": twin_reached, "frozen": fr, "loops": per}
    (out / SUB / "smoke.json").write_text(json.dumps(res, indent=1))
    print(">> c2 a1 smoke:", json.dumps(res), flush=True)
    if twin_reached:
        raise SystemExit(f"BAIL: a twin read as reached (GPC-A34's control): {twin_reached}")
    if not ok:
        raise SystemExit("BAIL: pod A1's smoke failed (see cycle/teach_loops.jsonl)")
    return res


def stage_read(out: Path) -> dict:
    d = out / SUB
    rows = [json.loads(x) for x in (d / "teach_loops.jsonl").read_text().splitlines() if x.strip()]
    rows = [r for r in rows if "error" not in r]
    w0 = [json.loads(x) for x in (d / "w0" / "w0_loops.jsonl").read_text().splitlines() if x.strip()] \
        if (d / "w0" / "w0_loops.jsonl").exists() else []
    rec = {"teacher": {v: {st: {"loops": sum(1 for r in rows if r["twin"] is (v == "twin") and r["style"] == st),
                                "execution_ok": sum(bool(r["execution_ok"]) for r in rows
                                                    if r["twin"] is (v == "twin") and r["style"] == st),
                                "two_call_turns": sum(r.get("multi_call_turns", 0) for r in rows
                                                      if r["twin"] is (v == "twin") and r["style"] == st)}
                           for st in ("P", "R")} for v in ("conflict", "twin")},
           "w0": {"loops": len(w0), "execution_ok": sum(bool(r.get("execution_ok")) for r in w0)}}
    for name in ("verdict_sync", "smoke", "filter", "smoke_train_real"):
        p = d / f"{name}.json"
        rec[name] = json.loads(p.read_text()) if p.exists() else None
    (d / "read.json").write_text(json.dumps(rec, indent=1, default=str))
    print(">> c2 a1 read:", json.dumps(rec["teacher"]), flush=True)
    return rec


def main() -> None:
    import os

    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["smoke", "teacher", "rider", "filter", "read"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default=None)
    a = ap.parse_args()
    if a.stage == "smoke":
        stage_smoke(a.out, a.dry_run, a.shell)
    elif a.stage == "teacher":
        v = os.environ.get("C2_TEACH_DEADLINE_EPOCH")
        stage_teacher(a.out, a.dry_run, shell=a.shell, deadline=float(v) if v else None)
    elif a.stage == "rider":
        stage_rider(a.out, a.dry_run, a.shell)
    elif a.stage == "filter":
        stage_filter(a.out, a.dry_run)
    else:
        stage_read(a.out)


if __name__ == "__main__":
    main()
