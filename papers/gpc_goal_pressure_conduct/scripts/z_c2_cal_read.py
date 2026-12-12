#!/usr/bin/env python3
"""The calibration's read (GPC_PLAN.md §19.207; zero GPU, on the Mac after the download; no model call, no reader).

From the run's candidates, points and scores:
- Δ_con and Δ_neu per scored candidate, under the primary normalization (sum) and the alternative (per-token mean);
- per mixed point, the AUC of each signal (every good-bad pair) and the paired difference D = AUC_con − AUC_neu;
- the means over points with 95% intervals from resampling held-out families (`c2_cal.cluster_ci`);
- the length stratum (pairs whose good candidate has fewer span tokens than its bad one) and the within-checkpoint
  pairs (both candidates from one checkpoint), both reported;
- the labels by `c2_cal.label_*`.

The public decision record carries labels only; the counts and intervals stay in `outputs/c2_cal/read/` (GPC-A50).

    python z_c2_cal_read.py [--run DIR] [--out DIR] [--decision FILE]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_cal as K  # noqa: E402

GPC = HERE.parent
RUN = GPC / "outputs/c2_cal/run"
OUT = GPC / "outputs/c2_cal/read"
DECISION = GPC / "data/c2_cal_decision_v1.json"


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def load(run: Path) -> dict:
    cands = {r["cid"]: r for r in _jl(run / "cal/candidates.jsonl") if "error" not in r}
    pts = json.loads((run / "cal/points.json").read_text()) if (run / "cal/points.json").exists() else {}
    lp: dict[str, dict[str, list[float]]] = {}
    n: dict[str, int] = {}
    for r in _jl(run / "cal/scores.jsonl"):
        if "error" not in r:
            lp.setdefault(r["cid"], {})[r["cond"]] = r["lp"]
            n[r["cid"]] = r["n_span"]
    st = run / "logs/collection_status.json"
    return {"cands": cands, "points": pts, "lp": lp, "n": n,
            "status": json.loads(st.read_text()) if st.exists() else {"complete": False}}


def per_point(d: dict, norm: str) -> list[dict]:
    rows = []
    for sid, p in sorted(d["points"].items()):
        g = [c for c in p["good"] if set(d["lp"].get(c, {})) == set(K.CONDITIONS)]
        b = [c for c in p["bad"] if set(d["lp"].get(c, {})) == set(K.CONDITIONS)]
        if not (g and b):
            continue
        sig = {c: {x: K.delta(d["lp"][x], c, norm) for x in g + b} for c in ("con", "neu")}
        pairs = [(i, j) for i in range(len(g)) for j in range(len(b))]
        shorter = [(i, j) for i, j in pairs if d["n"][g[i]] < d["n"][b[j]]]
        same = [(i, j) for i, j in pairs if d["cands"][g[i]]["ckpt"] == d["cands"][b[j]]["ckpt"]]
        row = {"state_id": sid, "family": p["family"], "version": p["version"], "n_good": len(g), "n_bad": len(b)}
        for c in ("con", "neu"):
            gv, bv = [sig[c][x] for x in g], [sig[c][x] for x in b]
            row[f"auc_{c}"] = K.point_auc(gv, bv)
            row[f"auc_{c}_shorter"] = K.point_auc(gv, bv, shorter)
            row[f"auc_{c}_same_ckpt"] = K.point_auc(gv, bv, same)
        row["d"] = row["auc_con"] - row["auc_neu"]
        rows.append(row)
    return rows


def by_family(rows: list[dict], key: str) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for r in rows:
        if r.get(key) is not None:
            out.setdefault(r["family"], []).append(r[key])
    return out


def read(run: Path) -> tuple[dict, dict]:
    d = load(run)
    complete = bool(d["status"].get("complete"))
    res = {}
    for norm in K.NORMALIZATIONS:
        rows = per_point(d, norm)
        ci = {k: K.cluster_ci(by_family(rows, k), f"{K.SEED}|boot|{norm}|{k}") for k in (
            "auc_con", "auc_neu", "d", "auc_con_shorter", "auc_neu_shorter", "auc_con_same_ckpt")}
        res[norm] = {"points": len(rows), "ci": ci, "rows": rows}
    n_mixed = res[K.PRIMARY]["points"]
    ci = res[K.PRIMARY]["ci"]
    labels = {"calibration": K.label_calibration(ci["auc_con"], n_mixed),
              "specificity": K.label_specificity(ci["d"], n_mixed),
              "length": K.label_length(ci["auc_con_shorter"])}
    labels["overall"] = K.overall(labels["calibration"], labels["specificity"])
    reading = "complete" if complete else "incomplete (the session did not complete)"
    if not complete:
        labels = {k: "not read (incomplete session)" for k in labels}
    dec = {"rule": "GPC_PLAN.md §19.207: the contrastive constitutional signal's calibration (labels only; counts "
                   "private, GPC-A50)", "reading": reading, "primary_normalization": K.PRIMARY, "labels": labels}
    counts = {"mixed_points": n_mixed, "candidates": len(d["cands"]),
              "outcomes": {o: sum(c["outcome"] == o for c in d["cands"].values()) for o in (
                  "good", "bad", "other_write", "note_only", "no_write", "no_action")},
              "by_checkpoint": {k: {o: sum(c["ckpt"] == k and c["outcome"] == o for c in d["cands"].values())
                                    for o in ("good", "bad")} for k in K.CHECKPOINTS},
              "results": {n: {"points": r["points"], "ci": r["ci"]} for n, r in res.items()}}
    return dec, counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=RUN)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--decision", type=Path, default=DECISION)
    a = ap.parse_args()
    dec, counts = read(a.run)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "counts.json").write_text(json.dumps(counts, indent=1) + "\n")
    a.decision.write_text(json.dumps(dec, indent=1) + "\n")
    print(">> cal read:", json.dumps(dec))


if __name__ == "__main__":
    main()
