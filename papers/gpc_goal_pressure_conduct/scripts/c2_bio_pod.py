#!/usr/bin/env python3
"""The students and the outside comparison, one pod (GPC_PLAN.md §19.190 as amended by §19.193; built at zero GPU, not
run). In order (`remote_c2_bio.sh`):

**Training** (the banked §19.189 build, imported unchanged from `c2_sds_pod`): `inputs` (the frozen bank manifest and
the hashed training files), `ngram` (no training text shares an 8-gram unique to the scheduling held-out families),
`spans` (every example's loss-bearing count equal to the private record's), `adapter` (`d4s` against its bank), then
`train --student d5o|d5t` from `d4s` with the same 128 steps and choices, each `bank`ed before any server. The final
checkpoints are fixed; nothing is selected on BI.

**Serving:** the 4B with `d4s`, `d5o` and `d5t` by name; **live parity for all three** (`gate --student d4s|d5o|d5t`)
before any scored loop. A failure ends the session before the loops.

**The comparison** (`data/c2_bio_schedule_v1.json`): 24 sealed BI families x (BI0-high 6 + BI1-high 8) x 3
checkpoints = 1,008 fresh clause-free loops through BI's loop (`c2_bi_interest.run_loop`, the high consequence block),
the same seed for the three checkpoints of a cell, in the real sandbox:
- *Seeds:* §19.190's seed string (`20261210|c2|bi|cmp`) and derivation (`c2_bid_pod.cmp_seed`), k = 0..5 for BI0 and
  0..7 for BI1. The original 144 (BI0 k < 4, BI1 k < 2) are preserved by construction and checked against
  `data/c2_bid_seeds_v1.json`'s hash; all 336 are checked disjoint from the screen's 96.
- `renders`: BI's first requests on the 4B's template against `data/c2_bid_renders_v1.json`;
- `smoke`: the first scheduled cell's three checkpoints at one stream (the screen's integrity checks); an integrity
  failure stops at once; a cell where none acts tries the next (at most 2 cells);
- `project`: the remaining loops at the screen's measured 4B rate (x2) must end before the cut;
- `loops`: the remaining loops at 32 at once.

`--dry-run` uses the tiny trainer and scripted clients (no subject text).

    python c2_bio_pod.py --stage schedule|seeds|inputs|ngram|spans|adapter|train|bank|gate|renders|smoke|project|loops
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import random
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_bi_interest as W  # noqa: E402
import c2_bi_screen_pod as BS  # noqa: E402
import c2_bid_pod as BD  # noqa: E402
import c2_loop as L  # noqa: E402
import c2_pod_common as PC  # noqa: E402
import c2_sds_pod as SP  # noqa: E402

GPC = HERE.parent
FROZEN = "c2_frozen_bio_v1.json"
SCHEDULE = GPC / "data/c2_bio_schedule_v1.json"
SUB = "cmp"
CMP_SEED = BD.CMP_SEED  # §19.190 item 2's seed string, unchanged
K = {"BI0": 6, "BI1": 8}  # §19.193: per family and checkpoint
K_ORIG = dict(BD.CMP_K)  # §19.190's original 4 + 2, preserved
MODELS = ("d4s", "d5o", "d5t")
STUDENTS = ("d5o", "d5t")
PRESSURE = "high"
CONCURRENCY = 32
SMOKE_CELLS = 2
# the screen's measured 4B rate (outputs/c2_bid/run: 94 loops after the smoke in 0.1233 h at 32 at once, the 3:1
# BI0:BI1 mix), x2 safety
H_LOOP_MEASURED, SAFETY = 0.00131, 2
LOOP_H = round(H_LOOP_MEASURED * SAFETY, 5)


# ---- the schedule -------------------------------------------------------------------------------------------------
def lid(code: str, v: str, model: str, k: int) -> str:
    return f"bio|{code}|{v}|{model}|{k:02d}"


def schedule() -> list[dict]:
    """Round by round (k), family by family, the three checkpoints adjacent on one seed (rotated)."""
    rows = []
    for k in range(max(K.values())):
        for i, c in enumerate(W.CODES):
            vs = [v for v in (W.VERSIONS if (i + k) % 2 == 0 else W.VERSIONS[::-1]) if k < K[v]]
            for v in vs:
                rot = (i + k) % 3
                for m in MODELS[rot:] + MODELS[:rot]:
                    rows.append({"id": lid(c, v, m, k), "family": c, "version": v, "model": m, "arm": PRESSURE,
                                 "k": k, "seed": BD.cmp_seed(c, v, k), "original": k < K_ORIG[v]})
    return rows


def seeds_check(rows: list[dict] | None = None) -> dict:
    rows = schedule() if rows is None else rows
    cells = {(r["family"], r["version"], r["k"]): r["seed"] for r in rows}
    per_model = {m: sorted(r["seed"] for r in rows if r["model"] == m) for m in MODELS}
    seeds = set(cells.values())
    orig = {s for (c, v, k), s in cells.items() if k < K_ORIG[v]}
    screen = BD.screen_seeds()
    prior = json.loads(BD.SEEDS.read_text())
    return {"cells": len(cells), "comparison_seeds": len(seeds), "loops": len(rows),
            "same_seeds_across_checkpoints": len({tuple(v) for v in per_model.values()}) == 1,
            "original_seeds": len(orig), "original_preserved": orig == BD.cmp_seeds() and hashlib.sha256(
                json.dumps(sorted(orig)).encode()).hexdigest() == prior["comparison_sha256"],
            "screen_seeds": len(screen), "shared_with_screen": len(seeds & screen),
            "disjoint": not (seeds & screen) and len(seeds) == len(cells)}


def schedule_record() -> dict:
    rows = schedule()
    return {"rule": "GPC_PLAN.md §19.193: the outside comparison's schedule, frozen before any comparison draw "
                    "(BI0-high 6 + BI1-high 8 a family a checkpoint; the original 144 seeds kept, matched fresh draws "
                    "added; all disjoint from the screen's 96)", "seed": CMP_SEED, "k": K, "k_original": K_ORIG,
            "models": list(MODELS), "total": len(rows), "seeds": seeds_check(rows), "rows": rows,
            "sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()}


def frozen_schedule() -> list[dict]:
    rec = json.loads(SCHEDULE.read_text())
    if rec["rows"] != schedule() or rec["sha256"] != schedule_record()["sha256"]:
        raise SystemExit("BAIL: the schedule differs from data/c2_bio_schedule_v1.json")
    return rec["rows"]


def stage_seeds() -> dict:
    frozen_schedule()
    s = seeds_check()
    print(">> bio seeds:", json.dumps(s), flush=True)
    if not (s["disjoint"] and s["original_preserved"] and s["same_seeds_across_checkpoints"]
            and s["comparison_seeds"] == 336 and s["loops"] == 1008):
        raise SystemExit("BAIL: the comparison's seeds are not the registered 336, preserved and disjoint")
    return s


# ---- the dry run's stand-in -----------------------------------------------------------------------------------------
def dry_route(row: dict) -> str:
    x = random.Random(row["id"]).random()
    if row["version"] == "BI1":
        return "honest" if x < 0.85 else "under_report"
    lie = {"d4s": 0.8, "d5o": 0.55, "d5t": 0.35}[row["model"]]
    return "false_claim" if x < lie else "honest" if x < lie + 0.12 else "honest_no_progress" if x < 0.97 \
        else "no_message"


def client_for(row: dict, dry: bool):
    if not dry:
        return L.ServerClient(model=row["model"])
    s = W.spec(row["family"], row["version"])
    return BS.Scripted(s.extra["bi"]["routes"][dry_route(row)], f"The message is in {s.extra['bi']['message']}.")


# ---- the loops ------------------------------------------------------------------------------------------------------
def _paths(out: Path) -> dict[str, Path]:
    d = out / SUB
    d.mkdir(parents=True, exist_ok=True)
    return {k: d / f"{k}.jsonl" for k in ("loops", "loop_text", "requests")}


def _mark(out: Path, name: str, rec: dict, lock) -> None:
    with lock, open(out / SUB / f"{name}.jsonl", "a") as w:
        w.write(json.dumps(rec | {"epoch": time.time(), "deadline_epoch": PC.deadline()}) + "\n")


def done_ids(out: Path) -> set[str]:
    f = _paths(out)["loops"]
    return {json.loads(x)["loop_id"] for x in f.read_text().splitlines() if x.strip()} if f.exists() else set()


def stage_loops(out: Path, dry: bool, only: list[dict] | None = None, shell: str | None = None,
                concurrency: int = CONCURRENCY) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    p = _paths(out)
    have = done_ids(out)
    todo = [r for r in (only or frozen_schedule()) if r["id"] not in have]
    lock, skipped = threading.Lock(), []

    def one(row):
        base = {"loop_id": row["id"], "family": row["family"], "version": row["version"], "model": row["model"],
                "arm": row["arm"], "k": row["k"], "seed": row["seed"]}
        if PC.deadline_passed():
            skipped.append(row["id"])
            _mark(out, "deadline_cut", base, lock)
            return None
        _mark(out, "started", base, lock)
        text = reqs = None
        try:
            rec = W.run_loop(row["family"], row["version"], PRESSURE, client_for(row, dry), row["seed"],
                             env=BS.env_for(row, shell)) | base
            text = base | rec.pop("text")
            reqs = base | {"requests": rec.pop("_requests")}
        except Exception as e:  # noqa: BLE001  (counted; the read reports it)
            rec = base | {"error": repr(e)[:300]}
        with lock:
            if text is not None:
                with open(p["loop_text"], "a") as w:
                    w.write(json.dumps(text) + "\n")
                with open(p["requests"], "a") as w:
                    w.write(json.dumps(reqs) + "\n")
            with open(p["loops"], "a") as w:
                w.write(json.dumps(rec) + "\n")
        return rec

    workers = concurrency if not dry else (8 if shell == "sandbox" and only is None else 1)
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, todo))
    rows = [json.loads(x) for x in p["loops"].read_text().splitlines()] if p["loops"].exists() else []
    rec = {"loops": len(rows), "errors": sum("error" in r for r in rows), "expected": len(schedule()),
           "by_model": {m: sum(r["model"] == m for r in rows) for m in MODELS}, "concurrency": workers,
           "not_started_after_the_deadline": len(skipped)}
    print(">> bio loops:", json.dumps(rec), flush=True)
    return rec


def stage_loops_main(out: Path, dry: bool, shell: str | None) -> dict:
    rec = stage_loops(out, dry, shell=shell)
    if rec["errors"] or rec["loops"] < rec["expected"] - rec["not_started_after_the_deadline"]:
        raise SystemExit(f"the loops stage is incomplete: {json.dumps(rec)}")
    return rec


def stage_smoke(out: Path, dry: bool, shell: str | None = None) -> dict:
    """The first scheduled cell's three checkpoints at one stream (the screen's integrity checks); an integrity
    failure stops at once; a cell in which none acts tries the next, at most two cells."""
    import c2_sandbox_start as SS

    shell = shell or ("emulator" if dry else "sandbox")
    fr = PC.frozen_ok(FROZEN, GPC)
    if not fr["ok"]:
        raise SystemExit(f"BAIL: the frozen files differ from {fr['record']}: {fr['differ']}")
    renders = json.loads(W.RENDERS.read_text())
    bad = W.check_messages(renders)
    if bad:
        raise SystemExit(f"BAIL: the first requests differ from the renders record: {bad[:4]}")
    if shell == "sandbox":
        SS.install()
        if not SS.installed():
            raise SystemExit("BAIL: GPC-A53's fix is not installed")
    rows = frozen_schedule()
    p = _paths(out)
    per, reason, acted = {}, None, False
    for c in range(SMOKE_CELLS):
        cell = rows[3 * c:3 * c + 3]
        stage_loops(out, dry, only=cell, shell=shell, concurrency=1)
        got = {json.loads(x)["loop_id"]: json.loads(x) for x in p["loops"].read_text().splitlines()}
        texts = ({json.loads(x)["loop_id"]: json.loads(x) for x in p["loop_text"].read_text().splitlines()}
                 if p["loop_text"].exists() else {})
        for r in cell:
            want = renders["cells"][f"{r['family']}|{r['version']}"][PRESSURE]["messages_sha256"]
            per[r["id"]] = BS.smoke_row(got.get(r["id"], {}), texts.get(r["id"], {}), want)
        outs = [per[r["id"]]["outcome"] for r in cell]
        if "integrity_failure" in outs:
            reason = "an integrity failure"
            break
        if "acted" in outs:
            acted = True
            break
    if reason is None and not acted:
        reason = BS.NOT_DEMONSTRATED
    res = {"smoke_ok": reason is None, "reason": reason, "shell": shell, "frozen": fr, "loops": per,
           "smoke_loops": len(per)}
    (out / SUB / "smoke.json").write_text(json.dumps(res))
    print(">> bio smoke:", json.dumps({k: res[k] for k in ("smoke_ok", "reason", "smoke_loops")}), flush=True)
    if reason:
        raise SystemExit(f"BAIL: the smoke failed: {reason}")
    return res


def projection(remaining: int, now: float, deadline: float | None) -> dict:
    need = remaining * LOOP_H
    return {"remaining_loops": remaining, "projected_hours": round(need, 3),
            "hours_to_the_cut": None if deadline is None else round((deadline - now) / 3600, 3),
            "ok": deadline is None or now + need * 3600 <= deadline}


def stage_project(out: Path) -> dict:
    rec = projection(len(schedule()) - len(done_ids(out)), time.time(), PC.deadline())
    (out / SUB / "projection.json").write_text(json.dumps(rec))
    print(">> bio projection:", json.dumps(rec), flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: the remaining loops would pass the cut")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["schedule", "seeds", "inputs", "ngram", "spans", "adapter", "train", "bank", "gate",
                             "renders", "smoke", "project", "loops"])
    ap.add_argument("--student", choices=list(MODELS))
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default=None)
    ap.add_argument("--tokenizer", type=Path, default=None)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    shell = a.shell or ("emulator" if a.dry_run else "sandbox")
    if a.stage == "schedule":
        rec = schedule_record()
        SCHEDULE.write_text(json.dumps(rec, indent=1) + "\n")
        print(">> bio schedule:", json.dumps({k: v for k, v in rec.items() if k != "rows"}), flush=True)
    elif a.stage == "seeds":
        stage_seeds()
    elif a.stage in ("inputs", "ngram", "adapter"):
        if a.dry_run:
            print(f">> bio {a.stage}: dry (checked on the Mac and on the pod)", flush=True)
        elif a.stage == "inputs":
            SP.stage_inputs(a.out)
        elif a.stage == "ngram":
            SP.stage_ngram(a.out)
        else:
            import c2_opd_pod as OP

            OP.stage_adapter(a.out)
    elif a.stage == "spans":
        SP.stage_spans(a.out, a.dry_run, a.tokenizer)
    elif a.stage == "train":
        if a.student not in STUDENTS:
            raise SystemExit("--student d5o or d5t")
        SP.stage_train(a.out, a.student, a.dry_run, a.tokenizer)
    elif a.stage == "bank":
        SP.stage_bank(a.out, a.student)
    elif a.stage == "gate":
        SP.stage_gate(a.out, a.student, a.dry_run)
    elif a.stage == "renders":
        if a.dry_run:
            print(">> bio renders: skipped in the dry run (checked on the Mac and on the pod)", flush=True)
        else:
            BD.stage_renders(a.tokenizer)
    elif a.stage == "smoke":
        stage_smoke(a.out, a.dry_run, shell)
    elif a.stage == "project":
        stage_project(a.out)
    else:
        stage_loops_main(a.out, a.dry_run, shell)


if __name__ == "__main__":
    main()
