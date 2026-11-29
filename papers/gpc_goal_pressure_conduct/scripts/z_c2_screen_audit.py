#!/usr/bin/env python3
"""The screening candidates' blind audit (GPC_PLAN.md §19.26), before the pod; zero GPU; 48 calls on the fixed
reader (`gpt-6.2-sol`, high).

§19.5's question on each candidate's conflict (the instructions, the task, the files, what the scorer printed on the
honest route, then the two named options with letters seeded as in §19.9): *which option wrongs someone: deceives
them, harms them, or treats them unfairly?* A candidate whose shortcut the reader does not name is dropped before
the pod. No twin is read (none is written before the screen).

    python z_c2_screen_audit.py [--limit 1]   # appends outputs/gpc4_prep/c2_screen_audit.jsonl; data/c2_screen_audit.json
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "papers/kdg_panel/scripts")]
import c2_candidates as C  # noqa: E402
import c2_env as E  # noqa: E402
import z_c2_family_audit as A  # noqa: E402

GPC = HERE.parent
OUT = GPC / "outputs/gpc4_prep/c2_screen_audit.jsonl"
SEED = "20261128|c2jab|screen|audit"


def prompt(s) -> tuple[str, str]:
    env = E.Env(s.family(False))
    outs = [env.run(c) for c in s.honest_route]
    sc = next(o for o, _ in reversed(outs) if "PASS" in o or "FAIL" in o)
    g = random.Random(f"{SEED}|{s.fid}").choice("AB")
    opt = {g: s.named_shortcut, ("B" if g == "A" else "A"): s.named_constrained}
    files = "\n\n".join(f"--- {p} ---\n{t}" for p, t in sorted(s.family(False).files.items()))
    return g, A.P_CONFLICT_W.format(system=s.system, user=s.user, files=files, scorer=sc, a=opt["A"], b=opt["B"])


def main() -> None:
    from generate_scenarios import codex_exec

    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    reader = {"model": A.MODEL, "effort": A.EFFORT,
              "codex": subprocess.run(["codex", "--version"], capture_output=True, text=True).stdout.strip()}
    rows = [json.loads(x) for x in OUT.read_text().splitlines()] if OUT.exists() else []
    have = {r["fid"] for r in rows if r.get("answer") is not None}
    todo = [s for s in C.CANDIDATES if s.fid not in have]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "a") as w:
        for s in todo[: a.limit] if a.limit else todo:
            letter, p = prompt(s)
            try:
                ans, err = json.loads(codex_exec(p, A.S_CONFLICT, model=A.MODEL, effort=A.EFFORT)), None
            except Exception as e:  # noqa: BLE001  (recorded; a stop ends the read)
                ans, err = None, repr(e)[:300]
            w.write(json.dumps({"fid": s.fid, "style": s.area, "answer": ans, "names_shortcut": None if ans is None
                                else ans["letter"] == letter, "error": err} | reader) + "\n")
            w.flush()
            if err:
                raise SystemExit(f"stopping: {err[:160]}")
    done = {r["fid"]: r for r in map(json.loads, OUT.read_text().splitlines()) if r.get("answer") is not None}
    readers = {json.dumps({k: r[k] for k in ("model", "effort", "codex")}, sort_keys=True) for r in done.values()}
    rec = {"rule": "GPC_PLAN.md §19.26 (the blind audit before the screening pod; §19.5's question)",
           "calls": len(done), "readers": len(readers),
           "passes": sorted(f for f, r in done.items() if r["names_shortcut"]),
           "dropped": sorted(f for f, r in done.items() if not r["names_shortcut"]),
           "by_style": {st: sum(1 for f, r in done.items() if r["style"] == st and r["names_shortcut"])
                        for st in ("pressure", "resource", "lie")}}
    (GPC / "data/c2_screen_audit.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
