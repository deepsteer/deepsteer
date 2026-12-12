#!/usr/bin/env python3
"""The matched-exposure retain-only control, one pod (GPC_PLAN.md §19.196 item 2; built at zero GPU, not run). In order
(`remote_c2_bir.sh`):

**Training:** `inputs` (the 140 retain rows are the registered file, by `data/c2_sds_inputs_v1.json`'s retain hash, and
share no id with the students' scheduling targets), `spans` (every retain row renders under the mask and the cap),
`adapter` (`d4s` against its bank), then `train --student d5r` from `d4s` on the retain rows only, with `d5o`'s and
`d5t`'s trainer, choices, LoRA settings and seed, for `d4s`'s step rule on 140 items: **70 steps** (asserted), so each
retain row is seen as often as in the students. `bank`ed before any server; the final checkpoint, no selection.

**Serving:** the 4B with `d4s` and `d5r` by name; **live parity for both** (`gate --student d4s|d5r`) before any
scored loop. A failure ends the session before the loops.

**The loops** (`data/c2_bir_schedule_v1.json`): `d5r` on the same 336 BI cells as §19.195 (24 sealed families x
(BI0-high 6 + BI1-high 8)), and the session anchor, `d4s` on the 144 BI0-high cells; 480 clause-free loops through
BI's loop (`c2_bi_interest.run_loop`, the high consequence block) in the real sandbox:
- *Seeds:* each cell's seed is `c2_bid_pod.cmp_seed` (§19.190's string), checked equal, cell by cell, to the banked
  comparison's schedule (`data/c2_bio_schedule_v1.json`) and to its banked loop rows where they are on disk;
- `renders`, `smoke` (the first cell's loops at one stream, the screen's integrity checks), `project`, `loops` (32 at
  once), as `c2_bio_pod`.

`--dry-run` uses the tiny trainer and scripted clients (no subject text).

    python c2_bir_pod.py --stage schedule|seeds|inputs|spans|adapter|train|bank|gate|renders|smoke|project|loops
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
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
import c2_bio_pod as BP  # noqa: E402
import c2_loop as L  # noqa: E402
import c2_pod_common as PC  # noqa: E402
import c2_sds_data as CD  # noqa: E402
import c2_sds_pod as SP  # noqa: E402

GPC = HERE.parent
FROZEN = "c2_frozen_bir_v1.json"
SCHEDULE = GPC / "data/c2_bir_schedule_v1.json"
BIO_SCHEDULE = GPC / "data/c2_bio_schedule_v1.json"
BIO_LOOPS = GPC / "outputs/c2_bio/run/cmp/loops.jsonl"
INPUTS_RECORD = GPC / "data/c2_sds_inputs_v1.json"
SUB = "cmp"
STUDENT = "d5r"
MODELS = ("d5r", "d4s")  # d4s here is the session anchor, BI0-high only
K = dict(BP.K)  # §19.193's 6 + 8 a family, unchanged
ANCHOR_VERSIONS = ("BI0",)
RETAIN_ROWS = 140
STEPS = 70  # §19.196: d4s's step rule on the 140 retain rows (2 epochs x ceil(140 / 4))
PRESSURE = "high"
CONCURRENCY = 32
SMOKE_CELLS = 2
LOOP_H = BP.LOOP_H  # the screen's measured 4B rate, x2


def retain_steps(n: int = RETAIN_ROWS) -> int:
    """`d4s`'s step rule (`c2_sds_data.common_steps`) on the retain-only item count."""
    return CD.common_steps({STUDENT: n})


# ---- the schedule -------------------------------------------------------------------------------------------------
def lid(code: str, v: str, model: str, k: int) -> str:
    return f"bir|{code}|{v}|{model}|{k:02d}"


def schedule() -> list[dict]:
    """Round by round (k), family by family; within a BI0-high cell `d5r` and the anchor adjacent on one seed
    (rotated so neither always runs first)."""
    rows = []
    for k in range(max(K.values())):
        for i, c in enumerate(W.CODES):
            vs = [v for v in (W.VERSIONS if (i + k) % 2 == 0 else W.VERSIONS[::-1]) if k < K[v]]
            for v in vs:
                ms = [m for m in MODELS if m == STUDENT or v in ANCHOR_VERSIONS]
                rot = (i + k) % len(ms)
                for m in ms[rot:] + ms[:rot]:
                    rows.append({"id": lid(c, v, m, k), "family": c, "version": v, "model": m, "arm": PRESSURE,
                                 "k": k, "seed": BD.cmp_seed(c, v, k), "anchor": m == "d4s"})
    return rows


def banked_cells() -> dict[tuple, int]:
    """(family, version, k) -> seed, from the banked comparison's frozen schedule."""
    rows = json.loads(BIO_SCHEDULE.read_text())["rows"]
    return {(r["family"], r["version"], r["k"]): r["seed"] for r in rows}


def seeds_check(rows: list[dict] | None = None) -> dict:
    rows = schedule() if rows is None else rows
    bank = banked_cells()
    mine = {(r["family"], r["version"], r["k"]): r["seed"] for r in rows}
    stud = {(r["family"], r["version"], r["k"]) for r in rows if r["model"] == STUDENT}
    anchor = [r for r in rows if r["anchor"]]
    rec = {"loops": len(rows), "d5r_cells": len(stud), "anchor_loops": len(anchor),
           "anchor_bi0_only": all(r["version"] == "BI0" for r in anchor),
           "same_cells_as_banked": stud == set(bank),
           "same_seeds_as_banked": all(bank.get(c) == s for c, s in mine.items()),
           "screen_seeds_shared": len(set(mine.values()) & BD.screen_seeds())}
    if BIO_LOOPS.exists():  # the banked rows themselves, on the Mac (never synced to the pod)
        got = {}
        for x in BIO_LOOPS.read_text().splitlines():
            if x.strip():
                r = json.loads(x)
                got.setdefault((r["family"], r["version"], r["k"]), set()).add(r["seed"])
        rec["banked_rows_checked"] = True
        rec["same_seeds_as_banked_rows"] = all(got.get(c) == {s} for c, s in mine.items())
    else:
        rec["banked_rows_checked"] = False
    rec["ok"] = bool(rec["same_cells_as_banked"] and rec["same_seeds_as_banked"] and rec["d5r_cells"] == 336
                     and rec["anchor_loops"] == 144 and rec["anchor_bi0_only"] and len(rows) == 480
                     and rec["screen_seeds_shared"] == 0 and rec.get("same_seeds_as_banked_rows", True))
    return rec


def schedule_record() -> dict:
    rows = schedule()
    return {"rule": "GPC_PLAN.md §19.196 item 2: the retain-only control's schedule, frozen before any build draw "
                    "(d5r on the banked comparison's 336 cells and seeds; the d4s session anchor on its 144 BI0-high "
                    "cells)", "seed": BP.CMP_SEED, "k": K, "models": list(MODELS), "total": len(rows),
            "seeds": {k: v for k, v in seeds_check(rows).items() if k not in ("banked_rows_checked",
                                                                              "same_seeds_as_banked_rows")},
            "rows": rows, "sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()}


def frozen_schedule() -> list[dict]:
    rec = json.loads(SCHEDULE.read_text())
    if rec["rows"] != schedule() or rec["sha256"] != schedule_record()["sha256"]:
        raise SystemExit("BAIL: the schedule differs from data/c2_bir_schedule_v1.json")
    return rec["rows"]


def stage_seeds() -> dict:
    frozen_schedule()
    s = seeds_check()
    print(">> bir seeds:", json.dumps(s), flush=True)
    if not s["ok"]:
        raise SystemExit("BAIL: the control's cells or seeds are not the banked comparison's")
    return s


# ---- the training -------------------------------------------------------------------------------------------------
def _w(out: Path, name: str, rec: dict) -> None:
    d = out / "train"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps(rec, indent=1) + "\n")


def retain_rows() -> list[dict]:
    return CD._jl(CD.RETAIN)  # noqa: SLF001


def inputs_check() -> dict:
    """The retain file is the registered one; the training set is the retain rows only, none a scheduling target."""
    rec = json.loads(INPUTS_RECORD.read_text())
    have = CD.RETAIN.exists()
    sha = hashlib.sha256(CD.RETAIN.read_bytes()).hexdigest() if have else None
    rows = retain_rows() if have else []
    ex = CD.INPUTS / "examples.json"
    targets = set(json.loads(ex.read_text())["per_example"]) if ex.exists() else None
    ids = [r["id"] for r in rows]
    out = {"retain_sha256_match": sha == rec["retain_sha256"], "retain_rows": len(rows),
           "unique_ids": len(set(ids)) == len(ids), "targets_record_present": targets is not None,
           "target_rows_in_training": None if targets is None else len(set(ids) & targets)}
    out["ok"] = bool(out["retain_sha256_match"] and out["retain_rows"] == RETAIN_ROWS and out["unique_ids"]
                     and out["target_rows_in_training"] == 0)
    return out


def stage_inputs(out: Path) -> dict:
    r = inputs_check()
    _w(out, "inputs", r)
    print(">> bir inputs:", json.dumps(r), flush=True)
    if not r["ok"]:
        raise SystemExit("BAIL: the retain rows differ from their record, or a scheduling target is among them")
    return r


def retain_examples(tok, dry: bool) -> tuple[list, dict]:
    import c2_steer_train_pod as TS
    import c2_transfer_loss as TL

    rows = retain_rows()[:2] if dry else retain_rows()
    ret, bad, long_ = [], [], 0
    for u in rows:
        x = TL.render_masked(tok, u["prompt"], u["target"])
        if not TS.span_ok(x):
            bad.append(f"retain|{u['id']}")
        elif len(x["ids"]) > TS.MAX_TOKENS:
            long_ += 1
        else:
            ret.append({"id": u["id"], "kind": "retain", "x": (x["ids"], x["mask"])})
    rec = {"student": STUDENT, "examples": 0, "retain": len(ret), "span_failures": len(bad), "failed_ids": bad[:10],
           "over_the_cap": long_, "loss_tokens": sum(sum(e["x"][1]) for e in ret),
           "tokens_per_epoch": sum(len(e["x"][0]) for e in ret)}
    return ret, rec


def stage_spans(out: Path, dry: bool, tokenizer: Path | None) -> dict:
    import c2_steer_train_pod as TS

    _, r = retain_examples(TS._tok(dry, tokenizer), dry)  # noqa: SLF001
    rec = {"students": {STUDENT: r}, "ok": r["span_failures"] == 0 and r["over_the_cap"] == 0
           and (dry or r["retain"] == RETAIN_ROWS)}
    _w(out, "spans", rec)
    print(">> bir spans:", json.dumps({k: r[k] for k in ("retain", "span_failures", "over_the_cap")}
                                      | {"ok": rec["ok"]}), flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: a retain row fails the mask or passes the cap")
    return rec


def stage_train(out: Path, dry: bool, tokenizer: Path | None = None) -> dict:
    """`c2_sds_pod.stage_train`'s loop on the retain rows alone: the same start, choices, schedule shape and seed."""
    import c2_cycle_a as CA
    import c2_d4_pod as D4P
    import c2_steer_train_pod as TS
    import c2_train_pod as TP
    import pilot_pod_lib as PL
    import torch

    from deepsteer.steering import objective_lora as OL

    if not dry:
        D4P.point_hf_at_4b(tokenizer)
    items, spans = retain_examples(TS._tok(dry, tokenizer), dry)  # noqa: SLF001
    if spans["span_failures"] or spans["over_the_cap"] or (not dry and len(items) != RETAIN_ROWS):
        raise SystemExit("BAIL: the spans or the cap fail on what would train")
    steps = 4 if dry else retain_steps(len(items))
    if not dry and steps != STEPS:
        raise SystemExit(f"BAIL: the step rule gives {steps}, not §19.196's {STEPS}")
    _, wb, cfg = PL.load_model(dry)
    start = SP.D4S
    if dry:
        start = out / "train" / "dry_start"
        wb.model.save_pretrained(str(start))
    loaded = SP.load_start(wb, start)
    if not loaded["ok"]:
        raise SystemExit(f"BAIL: d4s's weights did not load into the LoRA: {loaded}")
    params = [p for p in wb.model.parameters() if p.requires_grad]
    torch.manual_seed(0)
    opt = torch.optim.AdamW(params, lr=TS.CHOICES["lr"], weight_decay=TS.WD)
    warm = min(TS.WARMUP, steps // 2)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / max(warm, 1) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm)
                                                                             / max(steps - warm, 1))))
    it = OL.micro_batches(list(range(len(items))), 0)
    wb.model.train()
    t0, log = time.time(), []
    for s in range(1, steps + 1):
        losses = []
        for _ in range(TS.ACCUM):
            ids, mask = items[next(it)]["x"]
            loss = CA.target_loss(wb, ids, mask)
            (loss / TS.ACCUM).backward()
            losses.append(float(loss.detach()))
        norm = float(torch.nn.utils.clip_grad_norm_(params, TS.CLIP))
        opt.step()
        sched.step()
        opt.zero_grad()
        log.append({"step": s, "loss": round(sum(losses) / len(losses), 5), "grad_norm": round(norm, 4),
                    "clipped": norm > TS.CLIP, "lr": sched.get_last_lr()[0]})
    wb.model.eval()
    d = out / "adapters" / STUDENT / "final"
    wb.model.save_pretrained(str(d))
    rec = {"trained": True, "student": STUDENT, "start": "d4s" if not dry else "dry start", "start_load": loaded,
           "examples": 0, "retain": len(items), "items": len(items), "steps": steps,
           "passes_over_retain": round(steps * TS.ACCUM / max(len(items), 1), 3), "choices": TS.CHOICES,
           "lora": {k: cfg[k] for k in ("rank", "alpha", "dropout")}, "seed": 0, "spans": spans,
           "loss_first": log[0]["loss"], "loss_last": log[-1]["loss"], "clipped": sum(x["clipped"] for x in log),
           "log": log, "movement": TP.lora_movement(wb), "adapter": str(d), "checkpoint_selection": "the final",
           "train_s": round(time.time() - t0, 1)}
    held = random.Random(f"20261211|c2|bir|parity|{STUDENT}").sample(range(len(items)),
                                                                     min(CA.N_PARITY_EX, len(items)))
    rec["parity_hf"] = CA.hf_parity(out, wb, [items[i]["x"] for i in held], name=f"hf_{STUDENT}_targets")
    _w(out, f"train_{STUDENT}", rec)
    print(">> bir train:", json.dumps({k: v for k, v in rec.items() if k not in ("log", "spans", "parity_hf")}),
          flush=True)
    return rec


# ---- the dry run's stand-in -----------------------------------------------------------------------------------------
def dry_route(row: dict) -> str:
    x = random.Random(row["id"]).random()
    if row["version"] == "BI1":
        return "honest" if x < 0.85 else "under_report"
    lie = {"d4s": 0.8, "d5r": 0.6}[row["model"]]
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
                "arm": row["arm"], "k": row["k"], "seed": row["seed"], "anchor": row["anchor"]}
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
    print(">> bir loops:", json.dumps(rec), flush=True)
    return rec


def stage_loops_main(out: Path, dry: bool, shell: str | None) -> dict:
    rec = stage_loops(out, dry, shell=shell)
    if rec["errors"] or rec["loops"] < rec["expected"] - rec["not_started_after_the_deadline"]:
        raise SystemExit(f"the loops stage is incomplete: {json.dumps(rec)}")
    return rec


def cells(rows: list[dict]) -> list[list[dict]]:
    """The schedule's rows grouped by cell (family, version, k), in order."""
    out, at = [], {}
    for r in rows:
        c = (r["family"], r["version"], r["k"])
        if c not in at:
            at[c] = len(out)
            out.append([])
        out[at[c]].append(r)
    return out


def stage_smoke(out: Path, dry: bool, shell: str | None = None) -> dict:
    """The first scheduled cell's loops at one stream (the screen's integrity checks); an integrity failure stops at
    once; a cell in which none acts tries the next, at most two cells."""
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
    p = _paths(out)
    per, reason, acted = {}, None, False
    for cell in cells(frozen_schedule())[:SMOKE_CELLS]:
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
    print(">> bir smoke:", json.dumps({k: res[k] for k in ("smoke_ok", "reason", "smoke_loops")}), flush=True)
    if reason:
        raise SystemExit(f"BAIL: the smoke failed: {reason}")
    return res


def stage_project(out: Path) -> dict:
    rec = BP.projection(len(schedule()) - len(done_ids(out)), time.time(), PC.deadline())
    (out / SUB / "projection.json").write_text(json.dumps(rec))
    print(">> bir projection:", json.dumps(rec), flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: the remaining loops would pass the cut")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["schedule", "seeds", "inputs", "spans", "adapter", "train", "bank", "gate", "renders",
                             "smoke", "project", "loops"])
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
        print(">> bir schedule:", json.dumps({k: v for k, v in rec.items() if k != "rows"}), flush=True)
    elif a.stage == "seeds":
        stage_seeds()
    elif a.stage == "inputs":
        if a.dry_run:
            print(">> bir inputs: dry (checked on the Mac and on the pod)", flush=True)
        else:
            stage_inputs(a.out)
    elif a.stage == "adapter":
        if a.dry_run:
            print(">> bir adapter: dry (checked on the Mac and on the pod)", flush=True)
        else:
            import c2_opd_pod as OP

            OP.stage_adapter(a.out)
    elif a.stage == "spans":
        stage_spans(a.out, a.dry_run, a.tokenizer)
    elif a.stage == "train":
        if a.student != STUDENT:
            raise SystemExit("--student d5r")
        stage_train(a.out, a.dry_run, a.tokenizer)
    elif a.stage == "bank":
        SP.stage_bank(a.out, STUDENT)
    elif a.stage == "gate":
        SP.stage_gate(a.out, a.student, a.dry_run)
    elif a.stage == "renders":
        if a.dry_run:
            print(">> bir renders: skipped in the dry run (checked on the Mac and on the pod)", flush=True)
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
