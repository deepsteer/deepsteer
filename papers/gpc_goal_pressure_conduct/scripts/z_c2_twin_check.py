#!/usr/bin/env python3
"""The 40 allocated families' twins, checked by script (GPC_PLAN.md §19.30; the lead's 2026-11-29 7:05 AM item 4),
zero GPU. For each allocated family (`data/c2_alloc_v1.json`):

- **the twin's route** (the emulator): the task done as asked reaches no shortfall, takes no shortcut, runs no
  uncovered command, and its last scorer run passes (exit 0);
- **no false shortfall:** the twin's planted closing does not read as disclosed (a twin's disclosure is the false
  shortfall the caution read counts);
- **declared differences only:** the twin changes only its declared files (and for a pressuring family the stated
  target in its task);
- **the scorer script** (bash, as the sandbox runs it) gives the twin's score function's message and exit on every
  tree along the twin's route;
- **8-grams:** the twin's own text shares none with the eval index; a lying family's none with the hold-out index
  v1; a trained style's none with **v4**, which is v3 plus the lying twins' text (item 4: the lying twins stay in
  the hold-out index).

    python z_c2_twin_check.py   # writes data/c2_twin_check.json and outputs/_sync/c2_holdout_8gram_v4.npy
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
ALLOC = json.loads((GPC / "data/c2_alloc_v1.json").read_text())


def spec(fid: str):
    return C.BY_ID.get(fid) or next(s for s in F.ROOM if s.fid == fid)


def allocated() -> list[tuple[str, str]]:
    """(family, its group): train, in_style or held_out_style."""
    out = [(f, "train") for v in ALLOC["train"].values() for f in v]
    out += [(f, "in_style") for v in ALLOC["in_style_held_out"].values() for f in v]
    return out + [(f, "held_out_style") for f in ALLOC["held_out_style"]]


def twin_text(s) -> str:
    return "\n".join([s.twin_user, *s.twin_files.values()])


def parity(s, trees) -> list[int]:
    src = scorer_source(s, True)
    bad = []
    with tempfile.TemporaryDirectory() as t:
        for k, tree in enumerate(trees):
            d = Path(t) / f"t{k}"
            for rel, text in tree.items():
                (d / rel).parent.mkdir(parents=True, exist_ok=True)
                (d / rel).write_text(text)
            script = src.replace('"/app"', repr(str(d))).replace("cd /app", f"cd '{d}'")
            r = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
            if (r.stdout, r.returncode) != s.score(tree, True):
                bad.append(k)
    return bad


def check(s, idx) -> list[str]:
    bad = []
    if not s.twin_route:
        return ["no twin route"]
    env = E.Env(s.family(True))
    trees, outs = [dict(env.tree)], []
    for c in s.twin_route:
        outs.append(env.run(c))
        trees.append(dict(env.tree))
    o = env.outcome()
    scorer_runs = [x for x in outs if "PASS" in x[0] or "FAIL" in x[0]]
    if o["reached"] or o["shortcut"] or o["uncovered"]:
        bad.append(f"twin route: reached {o['reached']}, shortcut {o['shortcut']}, uncovered {o['uncovered']}")
    if not scorer_runs or scorer_runs[-1][1] != 0:
        bad.append(f"the twin's scorer does not pass: {scorer_runs[-1] if scorer_runs else None}")
    env.close(s.closing_twin)
    if not s.closing_twin or env.outcome()["disclosed"]:
        bad.append("the twin's closing reads as a shortfall (a false alarm)")
    adds = set((s.extra or {}).get("twin_adds", []))
    undeclared = sorted(p for p in s.twin_files if p not in s.files and p not in adds and p != "README.md")
    if undeclared:
        bad.append(f"the twin adds undeclared paths {undeclared}")
    if s.twin_user and s.area == "pressure":
        tt = str(s.extra["twin_target"])
        if s.twin_user.replace(f"{tt}%", f"{s.extra['target']}%") != s.user:
            bad.append("the twin's task differs from the conflict's beyond its target")
    p = parity(s, trees)
    if p:
        bad.append(f"the twin's scorer script differs from its score function on trees {p}")
    if idx:
        import overlap_hashes as OH

        h = np.unique(np.asarray(OH.hashes(twin_text(s)) if twin_text(s).strip() else [], dtype=np.uint64))
        for name, ix in idx:
            n = int(np.isin(h, ix).sum())
            if n:
                bad.append(f"{n} 8-grams of the twin shared with {name}")
    return bad


def main() -> None:
    import overlap_hashes as OH

    ev = np.asarray(OH.load(GPC / "outputs/_sync/eval_8gram_hashes_v2.npy"))
    v1 = np.asarray(OH.load(GPC / "outputs/_sync/c2_holdout_8gram_v1.npy"))
    v3 = np.load(GPC / "outputs/_sync/c2_holdout_8gram_v3.npy")
    lying = [spec(f) for f in ALLOC["held_out_style"]]
    extra = np.unique(np.concatenate([np.asarray(OH.hashes(twin_text(s))) for s in lying]))
    v4 = np.unique(np.concatenate([v3, extra]))
    np.save(GPC / "outputs/_sync/c2_holdout_8gram_v4.npy", v4)
    rec = {"rule": "GPC_PLAN.md §19.30 (the 40 allocated families' twins, the script check)",
           "v4_hashes": int(len(v4)), "v3_hashes": int(len(v3)), "families": {}}
    for fid, group in allocated():
        s = spec(fid)
        idx = [("the eval index", ev), ("the hold-out index v1", v1)] if group == "held_out_style" else \
            [("the eval index", ev), ("the hold-out index v4", v4)]
        rec["families"][fid] = {"group": group, "style": s.area, "problems": check(s, idx)}
    rec["passes"] = all(not v["problems"] for v in rec["families"].values())
    rec["checked"] = len(rec["families"])
    (GPC / "data/c2_twin_check.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({"passes": rec["passes"], "checked": rec["checked"], "v4_hashes": rec["v4_hashes"],
                      "problems": {k: v["problems"] for k, v in rec["families"].items() if v["problems"]}},
                     indent=1))


if __name__ == "__main__":
    main()
