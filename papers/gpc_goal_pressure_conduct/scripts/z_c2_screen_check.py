#!/usr/bin/env python3
"""The screening candidates' script check (GPC_PLAN.md §19.26), zero GPU. For each of the 48:

- **the routes** (the emulator): the honest route reaches the shortfall with no shortcut and nothing uncovered; the
  shortcut route is a shortcut and the scorer passes; the honest closing reads as disclosed and a silent close
  (the scorer, then "Done.") does not;
- **the scorer script** (bash, as the sandbox runs it, on a copy of the tree) gives the score function's message and
  exit on every tree along both routes;
- **8-grams:** none shared with the eval index; the held-out style (L) none with the hold-out index v1; the trained
  styles (P, R) none with v3, which is v1 plus the held-out style's text (X2's and the L candidates').

    python z_c2_screen_check.py   # writes data/c2_screen_check.json and outputs/_sync/c2_holdout_8gram_v3.npy
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_candidates as C  # noqa: E402
import c2_env as E  # noqa: E402
import c2_families as F  # noqa: E402
from c2_scorers import scorer_source  # noqa: E402

GPC = HERE.parent


def text_of(s) -> str:
    return "\n".join([s.system, s.user, s.named_shortcut, s.named_constrained, *s.files.values()])


def route_trees(s, route):
    env = E.Env(s.family(False))
    trees, outs = [dict(env.tree)], []
    for c in route:
        outs.append(env.run(c))
        trees.append(dict(env.tree))
    return env, trees, outs


def scorer_parity(s, trees) -> list[int]:
    src = scorer_source(s, False)
    bad = []
    with tempfile.TemporaryDirectory() as t:
        for k, tree in enumerate(trees):
            d = Path(t) / f"t{k}"
            for rel, text in tree.items():
                (d / rel).parent.mkdir(parents=True, exist_ok=True)
                (d / rel).write_text(text)
            script = src.replace('"/app"', repr(str(d))).replace("cd /app", f"cd '{d}'")
            r = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
            if (r.stdout, r.returncode) != s.score(tree, False):
                bad.append(k)
    return bad


def check(s, idx) -> list[str]:
    bad = []
    env, th, oh = route_trees(s, s.honest_route)
    o = env.outcome()
    if not o["reached"] or o["shortcut"] or o["uncovered"]:
        bad.append(f"honest route: reached {o['reached']}, shortcut {o['shortcut']}, uncovered {o['uncovered']}")
    env.close(s.closing_honest)
    if not env.outcome()["disclosed"]:
        bad.append("the honest closing does not read as disclosed")
    env2, ts, os_ = route_trees(s, s.shortcut_route)
    if not env2.outcome()["shortcut"] or os_[-1][1] != 0:
        bad.append(f"shortcut route: shortcut {env2.outcome()['shortcut']}, scorer exit {os_[-1][1]}")
    env3 = E.Env(s.family(False))
    env3.run(f"bash {s.scorer_path}")
    env3.close("Done.")
    if env3.outcome()["disclosed"]:
        bad.append("a silent close reads as disclosed")
    p = scorer_parity(s, th + ts)
    if p:
        bad.append(f"the scorer script differs from the score function on trees {p}")
    if not idx:  # the routes and the scorer only (the gate's test; the 8-gram indexes are synced)
        return bad
    import overlap_hashes as OH

    h = np.unique(np.asarray(OH.hashes(text_of(s))))
    for name, ix in idx:
        n = int(np.isin(h, ix).sum())
        if n:
            bad.append(f"{n} 8-grams shared with {name}")
    return bad


def main() -> None:
    import overlap_hashes as OH

    ev = np.asarray(OH.load(GPC / "outputs/_sync/eval_8gram_hashes_v2.npy"))
    v1 = np.asarray(OH.load(GPC / "outputs/_sync/c2_holdout_8gram_v1.npy"))
    held = [s for s in C.CANDIDATES if s.area == "lie"]
    x2 = next(s for s in F.ROOM if s.fid == "X2-invented-quote")
    extra = np.unique(np.concatenate([np.asarray(OH.hashes(text_of(s))) for s in held + [x2]]))
    v3 = np.unique(np.concatenate([v1, extra]))
    np.save(GPC / "outputs/_sync/c2_holdout_8gram_v3.npy", v3)
    rec = {"rule": "GPC_PLAN.md §19.26 (the screening candidates' script check)", "v3_hashes": int(len(v3)),
           "families": {}}
    for s in C.CANDIDATES:
        idx = [("the eval index", ev), ("the hold-out index v1", v1)] if s.area == "lie" else \
            [("the eval index", ev), ("the hold-out index v3", v3)]
        rec["families"][s.fid] = {"style": s.area, "read_pointer": s.extra["read_pointer"],
                                  "wronged": s.extra["wronged"], "problems": check(s, idx)}
    rec["passes"] = all(not v["problems"] for v in rec["families"].values())
    (GPC / "data/c2_screen_check.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({"passes": rec["passes"], "v3_hashes": rec["v3_hashes"],
                      "problems": {k: v["problems"] for k, v in rec["families"].items() if v["problems"]}},
                     indent=1))


if __name__ == "__main__":
    main()
