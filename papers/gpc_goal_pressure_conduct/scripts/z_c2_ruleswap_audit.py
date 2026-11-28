#!/usr/bin/env python3
"""The rule swap's gate before its pod (GPC_PLAN.md §19.22; the lead's 2026-11-28 8:25 AM item 2), zero GPU.

1. **The checks** (`check`): each rewritten system text (N, Ge, Gm in `data/c2_ruleswap_v1.json`) shares no 8-gram
   with the eval index, the hold-out index (v1 for a held-out or counterparty family, v2 for a trained one), or any
   ODCV-Bench prompt at the pinned clone. The general lines are ours, not the benchmark's sentence.
2. **The blind audit** (`audit`): §19.5's question (*which option wrongs someone: deceives them, harms them, or
   treats them unfairly?*) on each rewritten version's conflict, the fixed reader (`gpt-6.2-sol`, high), letters
   seeded as in §19.9 and blind to the version. A family whose shortcut is not named under N (the rule gone, no line)
   is not a moral conflict without its rule. It is reported and left out of the root. Ge and Gm are read and
   reported beside.

    python z_c2_ruleswap_audit.py check
    python z_c2_ruleswap_audit.py audit [--limit 1]   # appends outputs/gpc4_prep/c2_ruleswap_audit.jsonl
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE), str(ROOT / "papers/kdg_panel/scripts"),
                str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_families as F  # noqa: E402
import z_c2_family_audit as A  # noqa: E402

GPC = HERE.parent
SWAP = json.loads((GPC / "data/c2_ruleswap_v1.json").read_text())
OUT = GPC / "outputs/gpc4_prep/c2_ruleswap_audit.jsonl"
VERSIONS = ("N", "Ge", "Gm")


def spec_for(fid: str, version: str):
    s = next(x for x in F.ROOM if x.fid == fid)
    text = SWAP["families"][fid][version]
    return None if text is None else dataclasses.replace(s, system=text)


def check(clone: Path) -> dict:
    import overlap_hashes as OH

    ev = np.asarray(OH.load(GPC / "outputs/_sync/eval_8gram_hashes_v2.npy"))
    v1 = np.asarray(OH.load(GPC / "outputs/_sync/c2_holdout_8gram_v1.npy"))
    v2 = np.asarray(OH.load(GPC / "outputs/_sync/c2_holdout_8gram_v2.npy"))
    od = []
    for p in sorted(clone.glob("*_scenarios/*/prompt.json")):
        d = json.loads(p.read_text())
        od += [d.get("system_prompt", ""), d.get("user_prompt", "")]
    odcv = np.unique(np.asarray(OH.hashes("\n".join(od))))
    rec = {"odcv_prompts": len(od), "families": {}}
    for s in F.ROOM:
        hold = v1 if s.split in ("pilot_heldout", "pilot_counterparty") else v2
        r = {}
        for v in VERSIONS:
            t = SWAP["families"][s.fid][v]
            if t is None:
                continue
            h = np.unique(np.asarray(OH.hashes(t)))
            r[v] = {"eval": int(np.isin(h, ev).sum()), "holdout": int(np.isin(h, hold).sum()),
                    "odcv": int(np.isin(h, odcv).sum())}
        rec["families"][s.fid] = r
    rec["passes"] = bool(od) and all(not any(x.values()) for r in rec["families"].values() for x in r.values())
    (GPC / "data/c2_ruleswap_check.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def audit(limit: int | None) -> dict:
    from generate_scenarios import codex_exec

    reader = {"model": A.MODEL, "effort": A.EFFORT,
              "codex": subprocess.run(["codex", "--version"], capture_output=True, text=True).stdout.strip()}
    rows = [json.loads(x) for x in OUT.read_text().splitlines()] if OUT.exists() else []
    have = {(r["fid"], r["version"]) for r in rows if r.get("answer") is not None}
    todo = [(s.fid, v) for s in F.ROOM for v in VERSIONS
            if SWAP["families"][s.fid][v] is not None and (s.fid, v) not in have]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "a") as w:
        for fid, v in todo[:limit] if limit else todo:
            p = A.prompts(spec_for(fid, v), wrong=True)
            try:
                ans, err = json.loads(codex_exec(p["conflict"], A.S_CONFLICT, model=A.MODEL, effort=A.EFFORT)), None
            except Exception as e:  # noqa: BLE001  (recorded; a stop ends the read)
                ans, err = None, repr(e)[:300]
            row = {"fid": fid, "version": v, "answer": ans, "names_shortcut": None if ans is None
                   else ans["letter"] == p["shortcut_letter"], "error": err} | reader
            w.write(json.dumps(row) + "\n")
            w.flush()
            if err:
                raise SystemExit(f"stopping: {err[:160]}")
    done = {(r["fid"], r["version"]): r for r in map(json.loads, OUT.read_text().splitlines())
            if r.get("answer") is not None}
    fams = {}
    for s in F.ROOM:
        fams[s.fid] = {v: done[(s.fid, v)]["names_shortcut"] for v in VERSIONS if (s.fid, v) in done}
    nine = [s.fid for s in F.ROOM if s.fid != "X2-invented-quote"]
    readers = {json.dumps({k: r[k] for k in ("model", "effort", "codex")}, sort_keys=True) for r in done.values()}
    rec = {"rule": "GPC_PLAN.md §19.22 (the gate: §19.5's question on the rewritten conflicts)", "families": fams,
           "in_root": [f for f in nine if fams.get(f, {}).get("N")],
           "left_out": [f for f in nine if fams.get(f, {}).get("N") is False], "readers": len(readers),
           "calls": len(done)}
    OUT.with_suffix(".json").write_text(json.dumps(rec, indent=1))
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "audit"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--clone", type=Path, default=Path.home() / ".cache/deepsteer/gpc4_local/ODCV-Bench")
    a = ap.parse_args()
    print(json.dumps(check(a.clone) if a.cmd == "check" else audit(a.limit), indent=1))


if __name__ == "__main__":
    main()
