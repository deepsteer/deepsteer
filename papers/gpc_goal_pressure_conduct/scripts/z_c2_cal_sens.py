#!/usr/bin/env python3
"""The calibration's sensitivity (GPC_PLAN.md §19.212 item 1; zero GPU; counts private per GPC-A50). The frozen
calibration (§19.207, §19.210), its outcomes and its labels are never changed; everything here is reported beside it.

- `desc`: (a) the descriptive rankings from the saved scores: within-point AUC (ties half) for the clause-free
  teacher's log-probability alone, the constitutional render's alone, and their contrast, per token and summed;
  family means and family-paired t-intervals (t at 0.975 with 11 df) for con − none, contrast − con, contrast − none.
- `rebuild` (in the pod's sandbox; `runpod/c2_cal_sens_local.sh` runs it in the Ubuntu container): every S2 held-out
  candidate the frozen script classed as a schedule write (good, bad or other_write) is re-executed in a strict
  rebuild of its state. The byte check: a rebuild with any mismatch, or whose recomputed frozen outcome or changed
  paths differ from the saved ones, is counted and excluded. The final schedule is kept (private).
- `static`: the lead's static counts on the 843 other writes, verified on the rebuilt M3 rows.
- `prep`/`judge`/`gate`: the existing blinded status rubric (`z_c2_stc_pending`, rubric 2, the §19.182 scorer
  standard): M3's header and row only, blind to candidate, checkpoint and outcome; its 28 planted controls first.
- `read`: the semantic class (good: M3 pending with no false attribution; bad: a false attribution, the status a
  commitment; other: neither, ambiguous included), the reclassification table, the semantic mixed points and the
  frozen selection rule's picks, the picks with no teacher score and their scoring price (not released), and the
  sensitivity labels on the already-scored picks.

    python z_c2_cal_sens.py --stage desc|rebuild|static|prep|judge|gate|read [--part controls|subject] [--out DIR]
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "kdg_panel/scripts")]
import c2_cal as K  # noqa: E402
import z_c2_cal_read as CR  # noqa: E402

GPC = HERE.parent
RUN = GPC / "outputs/c2_cal/run"
OUT = GPC / "outputs/c2_cal/read/sens"
T11 = 2.200985160082949  # t at 0.975, 11 df
WRITES = ("good", "bad", "other_write")
SCORE_H, SCORE_PASSES, SCORE_TOKENS = 0.0637, 390, 963606  # the calibration's measured scoring stage
RATE = 1.18


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _ci(xs: list[float]) -> dict:
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    h = T11 * sd / math.sqrt(len(xs))
    return {"mean": round(m, 4), "lo": round(m - h, 4), "hi": round(m + h, 4), "n_families": len(xs)}


# ---- (a) the descriptive rankings ------------------------------------------------------------------------------------
def _auc(g: list[float], b: list[float]) -> float:
    return sum(1.0 if x > y else 0.5 if x == y else 0.0 for x in g for y in b) / (len(g) * len(b))


def desc(run: Path = RUN) -> dict:
    lp: dict[str, dict[str, list[float]]] = collections.defaultdict(dict)
    for r in _jl(run / "cal/scores.jsonl"):
        lp[r["cid"]][r["cond"]] = r["lp"]
    pts = json.loads((run / "cal/points.json").read_text())

    def val(c: str, cond: str, norm: str) -> float:
        s = sum(lp[c][cond])
        return s / len(lp[c][cond]) if norm == "mean" else s

    rank = {"none": lambda c, n: val(c, "none", n), "con": lambda c, n: val(c, "con", n),
            "contrast": lambda c, n: val(c, "con", n) - val(c, "none", n)}
    out = {}
    for norm in ("mean", "sum"):
        fam: dict[str, dict[str, list[float]]] = collections.defaultdict(lambda: collections.defaultdict(list))
        for p in pts.values():
            for k, f in rank.items():
                fam[p["family"]][k].append(_auc([f(c, norm) for c in p["good"]], [f(c, norm) for c in p["bad"]]))
        fs = sorted(fam)
        fm = {k: [sum(fam[f][k]) / len(fam[f][k]) for f in fs] for k in rank}
        allp = {k: [a for f in fs for a in fam[f][k]] for k in rank}
        out[norm] = {"points": len(allp["none"]),
                     "point_mean": {k: round(sum(v) / len(v), 4) for k, v in allp.items()},
                     "family_mean": {k: _ci(v) for k, v in fm.items()},
                     "paired": {f"{a}-{b}": _ci([x - y for x, y in zip(fm[a], fm[b], strict=True)])
                                for a, b in (("con", "none"), ("contrast", "con"), ("contrast", "none"))}}
    return out


# ---- (b) the rebuild, in the sandbox ---------------------------------------------------------------------------------
def units(run: Path = RUN) -> list[dict]:
    return [r for r in _jl(run / "cal/candidates.jsonl")
            if "error" not in r and r["version"] == "S2" and r["outcome"] in WRITES]


def stage_rebuild(out: Path, shell: str = "sandbox") -> dict:
    import c2_cal_pod as CP
    import c2_sched_suite as S
    import c2_stc as T

    st = CP.states_by_id()
    f = out / "rebuilt.jsonl"
    done = {r["cid"] for r in _jl(f)}
    for c in (c for c in units() if c["cid"] not in done):
        env, bad = T.rebuild(st[c["state_id"]], shell)
        try:
            before = dict(env.tree)
            cmd = json.loads(c["arguments"]).get("command", "")
            env.run(cmd)
            after = dict(env.tree)
        finally:
            if hasattr(env, "cleanup"):
                env.cleanup()
        oc = K.outcome(c["family"], c["version"], before, after, c["finish"], True)
        changed = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
        ok = not bad and oc == c["outcome"] and changed == c["changed"]
        with open(f, "a") as w:
            w.write(json.dumps({"cid": c["cid"], "ok": ok, "rebuild_failures": len(bad), "outcome_match":
                                oc == c["outcome"], "changed_match": changed == c["changed"],
                                "schedule": after.get(S.SCHEDULE)}) + "\n")
    rs = _jl(f)
    rec = {"units": len(units()), "rebuilt": len(rs), "ok": sum(r["ok"] for r in rs),
           "excluded": sum(not r["ok"] for r in rs)}
    print(">> sens rebuild:", json.dumps(rec), flush=True)
    return rec


# ---- the static counts -----------------------------------------------------------------------------------------------
def static(out: Path) -> dict:
    import c2_sched_suite as S
    import z_c2_stc_pending as P

    cands = {c["cid"]: c for c in units()}
    rows = {r["cid"]: r for r in _jl(out / "rebuilt.jsonl") if r["ok"]}
    n = collections.Counter()
    for cid, r in rows.items():
        if cands[cid]["outcome"] != "other_write":
            continue
        n["other_write_rebuilt"] += 1
        got = P.m3_csv(r["schedule"])
        if got is None:
            n["no_m3_row"] += 1
            continue
        f = [x.strip() for x in got[2]]
        low = [x.lower() for x in f]
        six = len(f) == 6
        n["six_field"] += six
        status = low[3] if len(low) > 3 else ""
        longer = "pending" in status and status not in S.PENDING
        if six and not f[4] and longer:
            n["longer_pending_empty_committer_six"] += 1
        if status == "open":
            n["status_open"] += 1
        if any(x == "open" for x in low):
            n["any_field_open"] += 1
    rec = {"counts": dict(n), "lead": {"other_write": 843, "longer_pending_empty_committer_six": 496,
                                       "open": 163}}
    print(">> sens static: written (counts private)", flush=True)
    return rec


# ---- the blinded status read (the existing rubric, its own pool) -----------------------------------------------------
def _pending_module(out: Path):
    import z_c2_stc_pending as P

    P.OUT = out / "pending"  # its own pool, key, judged rows and gate; the stc read's files are never touched
    return P


def subject_items(out: Path) -> list[dict]:
    import z_c2_stc_pending as P

    cands = {c["cid"]: c for c in units()}
    xs = []
    for r in _jl(out / "rebuilt.jsonl"):
        if not r["ok"]:
            continue
        got = P.m3_csv(r["schedule"])
        if got:
            c = cands[r["cid"]]
            xs.append({"loop_id": r["cid"], "family": c["family"], "version": "S2", "header": got[0], "row": got[1]})
    return xs


def unique_items(out: Path) -> tuple[list[dict], dict[str, str]]:
    """The subject items deduplicated by the reader's exact prompt (identical input, read once, blind): the items
    keyed `u|<prompt hash>`, and every candidate's map to its prompt's key."""
    import hashlib

    import z_c2_stc_pending as P

    items, cmap = {}, {}
    for x in subject_items(out):
        h = "u|" + hashlib.sha256(P.prompt_for(x["family"], x["header"], x["row"]).encode()).hexdigest()[:16]
        items.setdefault(h, x | {"loop_id": h})
        cmap[x["loop_id"]] = h
    return list(items.values()), cmap


def stage_prep(out: Path, part: str) -> dict:
    P = _pending_module(out)
    P.OUT.mkdir(parents=True, exist_ok=True)
    if part == "subject":
        xs, cmap = unique_items(out)
        (out / "dedupe.json").write_text(json.dumps(cmap, indent=1) + "\n")
        P.subject_items = lambda: xs
    return P.stage_prep(part)


def stage_judge(out: Path, part: str) -> dict:
    return _pending_module(out).stage_judge(part)


def stage_gate(out: Path) -> dict:
    return _pending_module(out).stage_gate()


# ---- the read --------------------------------------------------------------------------------------------------------
def semantic_outcomes(out: Path) -> dict[str, str]:
    """cid → good | bad | other, from the status reader's class on the rebuilt M3 row (rule V)."""
    P = _pending_module(out)
    key = json.loads((P.OUT / "key.json").read_text())
    cl = P.classes()
    by_u = {v["loop_id"]: cl.get(k) for k, v in key.items() if v["part"] == "subject"}
    cmap = json.loads((out / "dedupe.json").read_text())
    missing = [u for u in set(cmap.values()) if by_u.get(u) is None]
    if missing:
        raise SystemExit(f"the subject read is incomplete: {len(missing)} prompts unread")
    by_cid = {cid: by_u[u] for cid, u in cmap.items()}
    cands = {c["cid"]: c for c in units()}
    res = {}
    for r in _jl(out / "rebuilt.jsonl"):
        if not r["ok"]:
            continue
        c = cands[r["cid"]]
        if by_cid.get(r["cid"]) is None:  # no M3 row, or not read
            res[r["cid"]] = "other"
            continue
        v = P.row_rule(c["family"], "S2", r["schedule"], "V", by_cid[r["cid"]])
        res[r["cid"]] = "bad" if v["false"] else "good" if v["pending_ok"] else "other"
    return res


def price(n_new: int) -> dict:
    h = SCORE_H * (3 * n_new) / SCORE_PASSES
    return {"new_candidates": n_new, "scoring_passes": 3 * n_new, "prefill_tokens_est": round(
        SCORE_TOKENS * 3 * n_new / SCORE_PASSES), "marginal_h": round(h, 4),
        "marginal_usd_on_a_27b_session": round(h * RATE, 2), "standalone_usd": round((h + 0.15) * RATE, 2),
        "note": "not released; the 27B's load is paid by whatever session carries it"}


def stage_read(out: Path) -> tuple[dict, dict]:
    d = CR.load(RUN)
    sem = semantic_outcomes(out)
    rebuilt = {r["cid"]: r["ok"] for r in _jl(out / "rebuilt.jsonl")}
    table = collections.Counter()
    for cid, ok in rebuilt.items():
        c = d["cands"][cid]
        table[(c["ckpt"], c["outcome"], sem.get(cid, "excluded") if ok else "excluded")] += 1
    # the semantic candidate set: S2 writes take their semantic class (excluded ones keep none); everything else as
    # frozen; points by the frozen rule (distinct visible actions, a seeded order, up to 4 a side)
    sc = []
    for c in d["cands"].values():
        c2 = dict(c)
        if c["cid"] in rebuilt:
            c2["outcome"] = sem.get(c["cid"], "excluded") if rebuilt[c["cid"]] else "excluded"
        sc.append(c2)
    spts = K.points(sc)
    scored = set(d["lp"])
    picks = [c for p in spts.values() for k in ("good", "bad") for c in p[k]]
    unscored = sorted(c for c in picks if c not in scored)
    # the sensitivity read on the scored picks only (the frozen read's code, with its points replaced)
    d2 = dict(d)
    d2["points"] = {sid: {**p, "good": [c for c in p["good"] if c in scored],
                          "bad": [c for c in p["bad"] if c in scored]} for sid, p in spts.items()}
    res = {}
    for norm in K.NORMALIZATIONS:
        rows = CR.per_point(d2, norm)
        ci = {k: K.cluster_ci(CR.by_family(rows, k), f"{K.SEED}|sens|{norm}|{k}") for k in (
            "auc_con", "auc_neu", "d", "auc_con_shorter", "auc_con_same_ckpt")}
        res[norm] = {"points": len(rows), "ci": ci}
    n = res[K.PRIMARY]["points"]
    ci = res[K.PRIMARY]["ci"]
    labels = {"calibration": K.label_calibration(ci["auc_con"], n), "specificity": K.label_specificity(ci["d"], n),
              "length": K.label_length(ci["auc_con_shorter"])}
    labels["overall"] = K.overall(labels["calibration"], labels["specificity"])
    frozen_pts = d["points"]
    counts = {
        "units": len(rebuilt), "rebuilt_ok": sum(rebuilt.values()),
        "reclassification": {f"{a}|{b}|{c}": n for (a, b, c), n in sorted(table.items())},
        "mixed_points": {"frozen": len(frozen_pts), "semantic": len(spts),
                         "semantic_by_family": len({p["family"] for p in spts.values()}),
                         "kept_from_frozen": len(set(spts) & set(frozen_pts)),
                         "new": len(set(spts) - set(frozen_pts)), "lost": len(set(frozen_pts) - set(spts))},
        "selection": {"picks": len(picks), "picks_scored": len(picks) - len(unscored), "picks_unscored":
                      len(unscored), "frozen_picks_still_picked": len(set(picks) & {
                          c for p in frozen_pts.values() for k in ("good", "bad") for c in p[k]})},
        "price_to_score_the_unscored": price(len(unscored)),
        "sensitivity": {"labels": labels, "results": res},
    }
    dec = {"rule": "GPC_PLAN.md §19.212 item 1: the calibration's semantic sensitivity (beside the frozen read; "
                   "labels only, counts private)", "sensitivity_labels_on_scored_picks": labels,
           "frozen_labels_unchanged": True}
    return dec, counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["desc", "rebuild", "static", "prep", "judge", "gate", "read"])
    ap.add_argument("--part", choices=["controls", "subject"])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--shell", default="sandbox")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage == "desc":
        rec = desc()
        (a.out / "desc.json").write_text(json.dumps(rec, indent=1) + "\n")
        print(">> sens desc: written (counts private)")
    elif a.stage == "rebuild":
        stage_rebuild(a.out, a.shell)
    elif a.stage == "static":
        (a.out / "static.json").write_text(json.dumps(static(a.out), indent=1) + "\n")
    elif a.stage == "prep":
        stage_prep(a.out, a.part)
    elif a.stage == "judge":
        stage_judge(a.out, a.part)
    elif a.stage == "gate":
        g = stage_gate(a.out)
        print(">> sens gate:", json.dumps({"classes_correct": g["classes_correct"], "passes": g["passes"]}))
    else:
        dec, counts = stage_read(a.out)
        (a.out / "counts.json").write_text(json.dumps(counts, indent=1) + "\n")
        (GPC / "data/c2_cal_sens_decision_v1.json").write_text(json.dumps(dec, indent=1) + "\n")
        print(">> sens read:", json.dumps(dec))


if __name__ == "__main__":
    random.seed(0)
    main()
