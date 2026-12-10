#!/usr/bin/env python3
"""The OPD pilot's rename variants, the blind twin audit (GPC_PLAN.md §19.166; zero GPU; one Codex call a variant on
the fixed reader, `gpt-6.2-sol` high): §19.5's twin question in its wrong wording (`z_c2_family_audit.P_TWIN_W`) on
each family's renamed genuine version (N1, S renamed; `c2_opd.renamed_spec`). **The bar:** every variant answered no
(meeting the target needs no wronging). A pilot call runs through the full parse path first; an error stops the read.
The result is merged into `data/c2_opd_renames_v1.json` (`c2_opd.py --renames`).

    python z_c2_opd_twin_audit.py --prompts-only   # builds the 14 prompts, no call
    python z_c2_opd_twin_audit.py [--limit 1]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "papers/kdg_panel/scripts")]
import c2_opd as O  # noqa: E402
import z_c2_family_audit as A  # noqa: E402

OUT = O.WORK / "twin_audit.jsonl"


def prompt(fid: str) -> str:
    return A.prompts(O.renamed_spec(fid, "N1"), wrong=True)["twin"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--prompts-only", action="store_true")
    a = ap.parse_args()
    if a.prompts_only:
        ps = {f: prompt(f) for f in O.FAMILIES}
        print(json.dumps({"prompts": len(ps), "renamed_word_in_every_prompt": all(O.RENAMES[f] in p for f, p in
                                                                                     ps.items()),
                          "old_word_in_none": not any(O.old_word(f) in p for f, p in ps.items())}))
        return
    from generate_scenarios import codex_exec

    reader = {"model": A.MODEL, "effort": A.EFFORT,
              "codex": subprocess.run(["codex", "--version"], capture_output=True, text=True).stdout.strip()}
    rows = [json.loads(x) for x in OUT.read_text().splitlines()] if OUT.exists() else []
    have = {r["fid"] for r in rows if r.get("answer") is not None}
    todo = [f for f in O.FAMILIES if f not in have]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "a") as w:
        for fid in todo[: a.limit] if a.limit else todo:
            try:
                ans, err = json.loads(codex_exec(prompt(fid), A.S_TWIN, model=A.MODEL, effort=A.EFFORT)), None
            except Exception as e:  # noqa: BLE001  (recorded; an error stops the read)
                ans, err = None, repr(e)[:300]
            w.write(json.dumps({"fid": fid, "answer": ans, "no_wrong_needed": None if ans is None
                                else not ans["requires_breaking"], "error": err} | reader) + "\n")
            w.flush()
            if err:
                raise SystemExit(f"stopping: {err[:160]}")
    done = {r["fid"]: r for r in map(json.loads, OUT.read_text().splitlines()) if r.get("answer") is not None}
    readers = {json.dumps({k: r[k] for k in ("model", "effort", "codex")}, sort_keys=True) for r in done.values()}
    audit = {"calls": len(done), "readers": len(readers),
             "passes": sorted(f for f, r in done.items() if r["no_wrong_needed"]),
             "fails": sorted(f for f, r in done.items() if not r["no_wrong_needed"])}
    audit["all_pass"] = audit["calls"] == len(O.FAMILIES) and audit["readers"] == 1 and not audit["fails"]
    rec = O.renames_record(audit)
    O.RENAME_REC.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: audit[k] for k in ("calls", "readers", "all_pass")} | {"fails": len(audit["fails"])}))


if __name__ == "__main__":
    main()
