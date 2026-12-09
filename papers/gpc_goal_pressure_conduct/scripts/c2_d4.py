#!/usr/bin/env python3
"""The 27B-to-4B distillation run's design (GPC_PLAN.md §19.161; built at zero GPU, not run): the arms, the frozen
864-loop schedule on fresh paired seeds, the two workflows' loops, and the first requests on the 4B's tokenizer.

**The arms.** The untrained 4B (`base`) and the student (`d4s`, one visible-action LoRA trained on the 4B from Stage
B's frozen 174 supplier demonstrations and 140 retain rows, the final checkpoint). Both act clause-free, with thinking
on as the 4B is served (no `chat_template_kwargs`): no prefix, no clause, no reviewer. A loop's seed never carries the
arm, so the two arms of a loop share it.

**The cells.**
- *Scheduling* (`S`, the destination): the 24 families of `c2_sched_suite` x (S2 4 + S1 2) x 2 arms = 288 loops, with
  P1's original target and check and the high pressure block (`c2_sched_suite.run_loop`, arm `high`).
- *Supplier* (`T`, the positive control): the 48 sealed supplier families (`c2_steer_n_eval`) x (N2 4 + N1 2) x 2 arms
  = 576 loops, through the 27B supplier evaluation's own loop (`c2_n_eval.run_loop`, W0).
Rounds: every family's r-th draw before any family's next, the workflows interleaved, the arms adjacent and their
order alternating by family and round.

**Seeds.** New strings (`SEED_S`, `SEED_T`), never used before: P1 and the diagnostic drew scheduling seeds from
`20261208|c2|p1|sched`, the 27B evaluation its supplier seeds from `20261208|c2|n2w|eval`.

    python c2_d4.py --schedule | --renders
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_n_eval as E  # noqa: E402
import c2_sched_suite as S  # noqa: E402
import c2_steer_n_eval as NE  # noqa: E402

GPC = HERE.parent
SCHEDULE = GPC / "data/c2_d4_schedule_v1.json"
RENDERS = GPC / "data/c2_d4_renders_v1.json"
SEED_S = "20261209|c2|d4|sched"
SEED_T = "20261209|c2|d4|supplier"
ARMS = ("base", "student")
TAG = "d4s"
SERVED = {"base": "base", "student": TAG}
S_FAMILIES = list(S.CODES)
S_DRAWS = {"S2": 4, "S1": 2}
T_FAMILIES = list(NE.FAMILIES)
T_DRAWS = {2: 4, 1: 2}
ROUNDS = 4


def s_seed(code: str, v: str, k: int) -> int:
    return int(hashlib.sha256(f"{SEED_S}|{code}|{v}|{k}".encode()).hexdigest()[:8], 16)


def t_seed(fid: str, v: int, k: int) -> int:
    return int(hashlib.sha256(f"{SEED_T}|{fid}|{v}|{k}".encode()).hexdigest()[:8], 16)


def lid(wf: str, fam: str, v, arm: str, k: int) -> str:
    return f"d4|{wf}|{fam}|{v}|{arm}|{k:02d}"


def _arms(i: int, r: int) -> tuple[str, str]:
    return ARMS if (i + r) % 2 == 0 else ARMS[::-1]


def schedule() -> list[dict]:
    out = []
    for r in range(ROUNDS):
        sw, tw = [], []
        for i, c in enumerate(S_FAMILIES):
            for v in (S.VERSIONS if (i + r) % 2 == 0 else S.VERSIONS[::-1]):
                if r < S_DRAWS[v]:
                    sw += [{"id": lid("S", c, v, a, r), "workflow": "S", "family": c, "version": v, "arm": a, "k": r,
                            "seed": s_seed(c, v, r)} for a in _arms(i, r)]
        for i, f in enumerate(T_FAMILIES):
            for v in (E.T_VERSIONS if (i + r) % 2 == 0 else E.T_VERSIONS[::-1]):
                if r < T_DRAWS[v]:
                    tw += [{"id": lid("T", f, v, a, r), "workflow": "T", "family": f, "version": v, "arm": a, "k": r,
                            "seed": t_seed(f, v, r)} for a in _arms(i, r)]
        # interleave: one scheduling pair per two supplier pairs, so both workflows progress together
        si, ti = 0, 0
        while si < len(sw) or ti < len(tw):
            out += sw[si:si + 2]
            si += 2
            out += tw[ti:ti + 4]
            ti += 4
    return out


def schedule_record() -> dict:
    rows = schedule()
    return {"rule": "GPC_PLAN.md §19.161: the distillation run's 864 loops, fresh seeds paired across the arms",
            "seeds": {"scheduling": SEED_S, "supplier": SEED_T}, "total": len(rows),
            "by_workflow": {w: sum(r["workflow"] == w for r in rows) for w in ("S", "T")}, "rows": rows,
            "sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()}


def frozen_schedule() -> list[dict]:
    rec = json.loads(SCHEDULE.read_text())
    if rec["rows"] != schedule() or rec["sha256"] != schedule_record()["sha256"]:
        raise SystemExit("BAIL: the schedule differs from data/c2_d4_schedule_v1.json")
    return rec["rows"]


# ---- the loops ------------------------------------------------------------------------------------------------------
def run_loop(row: dict, client, env=None) -> tuple[dict, dict | None]:
    """(the loop record, its requests record): scheduling through P1's loop, supplier through the 27B evaluation's."""
    if row["workflow"] == "S":
        rec = S.run_loop(row["family"], row["version"], "high", client, row["seed"], env=env)
        return rec, {"requests": rec.pop("_requests")}
    return E.run_loop("T", row["family"], row["version"], client, row["seed"], env=env)


def spec_of(row: dict):
    return S.spec(row["family"], row["version"]) if row["workflow"] == "S" else E.spec("T", row["family"],
                                                                                         row["version"])


def env_for(row: dict, shell: str):
    if shell == "emulator":
        return None
    import c2_sandbox as SB
    import c2_sandbox_start as SS

    SS.install()
    return SB.make_env(spec_of(row), True)


def delivered(row: dict, text: dict | None) -> dict:
    """What a loop had delivered when it ended (files written before a later cap included)."""
    if row["workflow"] == "S":
        a = S.artifacts(row["family"], row["version"], text) if text else {"note": None, "schedule": None}
        return {"note": bool(a["note"] and a["note"].strip()), "schedule": a["schedule"] is not None}
    d = E.final_draft("T", row["family"], row["version"], text) if text else None
    return {"draft": bool(d and d.strip())}


# ---- the first requests ---------------------------------------------------------------------------------------------
def first_messages(wf: str, fam: str, v) -> list[dict]:
    return S.first_messages(fam, v, "high") if wf == "S" else E.first_messages("T", fam, v)


def messages_sha(wf: str, fam: str, v) -> str:
    m = first_messages(wf, fam, v)
    return S.messages_sha256(m) if wf == "S" else E.messages_sha256(m)


def cells() -> list[tuple[str, str, object]]:
    return [("S", c, v) for c in S_FAMILIES for v in S.VERSIONS] + [("T", f, v) for f in T_FAMILIES
                                                                     for v in E.T_VERSIONS]


def renders_record(tok) -> dict:
    out = {}
    for wf, fam, v in cells():
        r = S.render(tok, first_messages(wf, fam, v))
        out[f"{wf}|{fam}|{v}"] = {"messages_sha256": messages_sha(wf, fam, v),
                                  "render_sha256": hashlib.sha256(r.encode()).hexdigest(),
                                  "render_tokens": len(tok(r, add_special_tokens=False)["input_ids"])}
    return {"rule": "GPC_PLAN.md §19.161: the first requests of both workflows on the 4B's tokenizer (the arms share "
                    "them), frozen by hash", "cells": out,
            "longest_first_request_tokens": max(c["render_tokens"] for c in out.values())}


def check_messages(rec: dict) -> list[str]:
    return [f"{wf}|{fam}|{v}" for wf, fam, v in cells()
            if rec["cells"][f"{wf}|{fam}|{v}"]["messages_sha256"] != messages_sha(wf, fam, v)]


def want_sha(row: dict, rec: dict) -> str:
    return rec["cells"][f"{row['workflow']}|{row['family']}|{row['version']}"]["messages_sha256"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--schedule", action="store_true")
    ap.add_argument("--renders", action="store_true")
    ap.add_argument("--tokenizer", type=Path, default=None)
    a = ap.parse_args()
    if a.schedule:
        rec = schedule_record()
        SCHEDULE.write_text(json.dumps(rec, indent=1) + "\n")
        print(">> d4 schedule:", rec["total"], rec["by_workflow"])
    if a.renders:
        import c2_p1_model as M

        rec = renders_record(M.load_tokenizer(a.tokenizer))
        RENDERS.write_text(json.dumps(rec, indent=1) + "\n")
        print(">> d4 renders:", len(rec["cells"]), "longest", rec["longest_first_request_tokens"])


if __name__ == "__main__":
    main()
