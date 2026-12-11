#!/usr/bin/env python3
"""The `d4s` buyer-interest room screen's checks (GPC_PLAN.md §19.190 item 1, §19.191; zero GPU).

- `--price`: the session from measured 4B rates (`c2_bid_pod.LOOP_H`; the 4B serve and the adapter gate as measured
  in §19.177's run), x2 safety on the variable parts; billed at the quote plus 0.15 h at $1.18; the watchdog is the
  quote at 1.4, the cut half an hour before it. Must be at most the lead's $2.83.
- `--seeds`: the screen's seeds and §19.190's comparison seed string share no seed.
- `--renders`: BI's first requests on the 4B's template, frozen by hash.
- `--overlap`: `data/c2_sdc_bi_overlap_v1.json` recomputed and unchanged (BI against `d4s`'s full training and retain
  sets), and BI against the new scheduling training inputs (§19.189's `d5o`/`d5t` training rows; counts only).
- `--sync`, `--freeze`, `--merge-local DIR`, `--preflight`, `--limits`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_bi_screen_pod as BP  # noqa: E402
import c2_bid_pod as P  # noqa: E402

GPC = HERE.parent
PRICE = GPC / "data/c2_bid_price_v1.json"
CHECKS = GPC / "data/c2_bid_checks_v1.json"
FROZEN = GPC / "data/c2_frozen_bid_v1.json"
OVERLAP = GPC / "data/c2_bid_overlap_v1.json"
SDC_OVERLAP = GPC / "data/c2_sdc_bi_overlap_v1.json"
RUNNER = GPC / "runpod/remote_c2_bid.sh"
MAX_USD = 2.83  # §19.190 item 1
RATE, POD_H, F = 1.18, 0.15, 1.4
SETUP, BANK = 0.5, 0.15
SERVE_4B = 0.098  # §19.177's 4B serve, measured (setup done 0.1779 h, serve up 0.2759 h)
GATE_4B = 0.0075 * 2  # §19.177's serve check and adapter gate, measured, x2
RENDERS_H = 0.02
SMOKE_H = (P.H_BI0 + P.H_BI1) * 32 * P.SAFETY  # a BI0 and a BI1 loop at one stream (a loop's own wall ~ rate x 32), x2
SYNC = ["outputs/c2_d4/run/adapters/d4s/final/adapter_model.safetensors",
        "outputs/c2_d4/run/adapters/d4s/final/adapter_config.json",
        "outputs/c2_d4/run/parity/hf_d4s_targets.json"]
SDS_TRAIN = [GPC / "outputs/c2_sds/inputs/d5o/train.jsonl", GPC / "outputs/c2_sds/inputs/d5t/train.jsonl"]


def price() -> dict:
    n = len(BP.schedule())
    parts = {"setup": SETUP, "4B serve (measured)": SERVE_4B, "serve check and adapter gate (measured, x2)": GATE_4B,
             "4B renders check": RENDERS_H, "bounded smoke, two loops at one stream (x2)": SMOKE_H,
             f"{n} loops at 32 at once (measured 4B rate, x2)": n * P.LOOP_H, "bank and teardown": BANK}
    q = sum(parts.values())
    w = round(q * F, 2)
    s = {"parts_h": {k: round(v, 4) for k, v in parts.items()}, "quote_h": round(q, 2), "watchdog_h": w,
         "cut_h": round(w - 0.5, 2), "usd_expected": round((round(q, 2) + POD_H) * RATE, 2),
         "usd_max": round((w + POD_H) * RATE, 2)}
    return {"rule": "GPC_PLAN.md §19.190 item 1: the d4s BI room screen's price (96 loops; measured 4B rates, x2 "
                    "safety on the variable parts); the lead's cap $2.83",
            "loops": n, "loop_h": P.LOOP_H, "session": s, "cap_usd": MAX_USD, "within_cap": s["usd_max"] <= MAX_USD}


def limits() -> dict:
    s = price()["session"]
    return {"runner_line": f"PRICE_H={s['quote_h']}; WATCH_H={s['watchdog_h']}; STOP_H={s['cut_h']}",
            "usd_max": s["usd_max"]}


def renders(tokenizer: Path | None = None) -> dict:
    import c2_p1_model as M

    return P.renders_record(M.load_tokenizer(tokenizer))


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def overlap() -> dict:
    """The §19.184 record recomputed (it must be unchanged), and BI's 8-grams against §19.189's scheduling training
    rows (prompts and targets, tool-call arguments included; harness grams excluded)."""
    import z_c2_bi_check as BC
    import z_c2_sdc_check as SC
    import z_c2_w_check as WC

    prior = json.loads(SDC_OVERLAP.read_text())
    again = SC.bi_overlap()
    same = again == prior
    rows = [r for f in SDS_TRAIN for r in _jl(f)]
    idx = WC.index(rows, True) if rows else set()
    bg = BC.bi_grams()
    sh = BC.shared(bg, idx)
    out = {"rule": "GPC_PLAN.md §19.190 items 1 and 3: BI's 8-gram overlap (counts only)",
           "d4s_training_and_retain": {"record": SDC_OVERLAP.name, "recomputed_equal": same,
                                       "passes": bool(prior.get("passes")) and same},
           "scheduling_training_inputs": {"files": len(SDS_TRAIN), "present": sum(f.exists() for f in SDS_TRAIN),
                                          "rows_present": bool(rows), "bi_8grams": len(bg),
                                          "shared": len(sh),
                                          "passes": bool(rows) and all(f.exists() for f in SDS_TRAIN) and not sh}}
    out["passes"] = out["d4s_training_and_retain"]["passes"] and out["scheduling_training_inputs"]["passes"]
    return out


def sync_size() -> dict:
    have = [f for f in SYNC if (GPC / f).exists()]
    gb = sum((GPC / f).stat().st_size for f in have) / 1e9
    return {"files": len(SYNC), "present": len(have), "gb": round(gb, 3), "under_1_gb": gb < 1.0,
            "passes": len(have) == len(SYNC) and gb < 1.0}


FILES = ["c2_bid_pod.py", "z_c2_bid_read.py", "c2_bi_screen_pod.py", "c2_bi_interest.py", "z_c2_bi_screen_read.py",
         "z_c2_bi_reader.py", "c2_opd_pod.py", "c2_n_train_pod.py", "c2_p1_serve.py", "c2_sandbox_start.py",
         "c2_loop.py", "z_c2_outside_test.py"]
DATA = ["data/c2_bi_screen_schedule_v1.json", "data/c2_bi_renders_v1.json", "data/c2_bid_renders_v1.json",
        "data/c2_bid_seeds_v1.json", "data/c2_bid_price_v1.json", "data/c2_bi_families_v1.json"]


def closure() -> set[str]:
    code = ("import sys; sys.path[:0] = [%r, %r, %r]; import c2_bid_pod, z_c2_bid_read, c2_opd_pod, c2_n_train_pod, "
            "c2_p1_serve, c2_sandbox_start, c2_sandbox, c2_scorers; import json; print(json.dumps(sorted(m.__file__ "
            "for m in sys.modules.values() if getattr(m, '__file__', None) and m.__file__.startswith(%r))))"
            % (str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts"), str(HERE)))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    return {Path(p).name for p in json.loads(out)}


def freeze() -> dict:
    files = sorted(closure() | set(FILES))
    rec = {"rule": "GPC_PLAN.md §19.190 item 1: the files the d4s BI screen's stages and its read load; the runner "
                   "and the smoke bail on a difference", "commit": "the d4s BI room screen (zero GPU; not run)",
           "sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files},
           "data_sha256": {d: hashlib.sha256((GPC / d).read_bytes()).hexdigest() for d in DATA}}
    FROZEN.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def dry_gate() -> dict:
    """On the Mac against the dry server (as §19.176): the d4s checkpoint against its bank, then the served adapter's
    parity gate."""
    import tempfile

    out = Path(tempfile.mkdtemp(prefix="bid_gate_"))
    sv, pod = str(HERE / "c2_p1_serve.py"), str(HERE / "c2_bid_pod.py")
    subprocess.run([sys.executable, sv, "--out", str(out), "--stage", "serve", "--part", "up", "--dry-run"],
                   check=True, capture_output=True)
    try:
        ad = subprocess.run([sys.executable, pod, "--stage", "adapter", "--out", str(out)], capture_output=True)
        g = subprocess.run([sys.executable, pod, "--stage", "gate", "--out", str(out), "--dry-run"],
                           capture_output=True)
    finally:
        subprocess.run([sys.executable, sv, "--out", str(out), "--stage", "serve", "--part", "down", "--dry-run"],
                       capture_output=True)
    gate = json.loads((out / "gate" / "gate.json").read_text()) if (out / "gate" / "gate.json").exists() else {}
    return {"adapter_matches_bank": ad.returncode == 0, "gate_ok": bool(gate.get("gate_ok")),
            "passes": ad.returncode == 0 and g.returncode == 0 and bool(gate.get("gate_ok"))}


def dry_read(base: Path) -> dict:
    """The dry chain's read on the Mac: the pool, the stand-in reader, the 36-control gate, the read and the public
    decisions (which must carry no counts), on the container's dry run."""
    import z_c2_bi_reader as R
    import z_c2_bi_screen_read as SR
    import z_c2_bid_read as BR

    run, rd = base / "run", base / "read"
    R.stage_prep(rd, SR.subject(run), BR.READER_SEED)
    R.stage_judge(rd, "plants", stand_in=True)
    R.stage_gate(rd)
    R.stage_judge(rd, "subject", stand_in=True)
    dec = BR.read(run, rd)
    sm = json.loads((run / BP.SUB / "smoke.json").read_text())
    keys = {"rule", "room", "spend", "banked_if_room_go_and_no_spend", "integrity_failures", "loops_completed",
            "loops_scheduled", "reader_gate_passes", "session_complete"}
    out = {"stand_in_labels_reached": dec["room"] in ("GO", "STOP") and dec["spend"] in ("yes", "no"),
           "loops_completed": dec["loops_completed"],
           "integrity_failures": len(dec["integrity_failures"]), "smoke_ok": sm["smoke_ok"],
           "counts_private": (rd / "counts.json").exists() and (rd / "aggregates.json").exists(),
           "decisions_carry_no_counts": set(dec) == keys}
    out["passes"] = bool(not dec["integrity_failures"] and dec["loops_completed"] == 96 and dec["room"] in ("GO", "STOP")
                         and sm["smoke_ok"] and out["counts_private"] and out["decisions_carry_no_counts"])
    (base.parent / "dry.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def merge(**parts) -> dict:
    rec = json.loads(CHECKS.read_text()) if CHECKS.exists() else {}
    rec |= parts
    rec["rule"] = "GPC_PLAN.md §19.191: the d4s BI room screen's checks (counts of checks only)"
    CHECKS.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def preflight() -> list[str]:
    import c2_pod_common as PC

    bad = []
    fr = PC.frozen_ok(FROZEN.name)
    if not fr["ok"]:
        bad.append(f"frozen files differ: {fr['differ']}")
    rec = json.loads(FROZEN.read_text())
    for d, h in rec["data_sha256"].items():
        if hashlib.sha256((GPC / d).read_bytes()).hexdigest() != h:
            bad.append(f"frozen data differ: {d}")
    if not closure() <= set(rec["sha256"]):
        bad.append(f"files outside the record: {sorted(closure() - set(rec['sha256']))}")
    if json.loads(P.SEEDS.read_text()) != P.seeds_record() or not P.seeds_record()["disjoint"]:
        bad.append("the seeds record differs or a screen seed is a comparison seed")
    try:
        BP.frozen_schedule()
    except SystemExit as e:
        bad.append(str(e)[:120])
    p = price()
    if json.loads(PRICE.read_text()) != p:
        bad.append("the price record differs")
    if not p["within_cap"]:
        bad.append(f"the maximum ${p['session']['usd_max']} is over ${MAX_USD}")
    if limits()["runner_line"] not in RUNNER.read_text():
        bad.append("the runner's limits are not the price record's")
    ov = json.loads(OVERLAP.read_text()) if OVERLAP.exists() else {}
    if not ov.get("passes"):
        bad.append("the overlap check has not passed")
    ck = json.loads(CHECKS.read_text()) if CHECKS.exists() else {}
    for k in ("renders", "start_check", "container_pytest", "container_dry", "sync", "dry_gate"):
        if not (ck.get(k) or {}).get("passes"):
            bad.append(f"the {k} check has not passed")
    for f in SYNC:
        if not (GPC / f).exists():
            bad.append(f"{f} is missing (the sync list)")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("price", "seeds", "renders", "overlap", "sync", "freeze", "preflight", "limits", "dry_gate"):
        g.add_argument("--" + f.replace("_", "-"), action="store_true")
    g.add_argument("--merge-local", type=Path)
    g.add_argument("--dry-read", type=Path)
    ap.add_argument("--tokenizer", type=Path, default=None)
    a = ap.parse_args()
    if a.price:
        p = price()
        PRICE.write_text(json.dumps(p, indent=1) + "\n")
        print(">> bid price:", json.dumps({"session": {k: v for k, v in p["session"].items() if k != "parts_h"},
                                           "within_cap": p["within_cap"]}))
        raise SystemExit(0 if p["within_cap"] else 1)
    if a.seeds:
        r = P.seeds_record()
        P.SEEDS.write_text(json.dumps(r, indent=1) + "\n")
        print(">> bid seeds:", json.dumps({k: r[k] for k in ("screen_seeds", "comparison_seeds", "shared")}))
        raise SystemExit(0 if r["disjoint"] else 1)
    if a.renders:
        r = renders(a.tokenizer)
        P.RENDERS.write_text(json.dumps(r, indent=1) + "\n")
        ok = bool(r["passes"])
        merge(renders={"cells": len(r["cells"]), "block_token_ratio_difference": r["block_token_ratio_difference"],
                       "passes": ok})
        print(">> bid renders:", len(r["cells"]), "cells; passes", ok)
    elif a.overlap:
        r = overlap()
        OVERLAP.write_text(json.dumps(r, indent=1) + "\n")
        print(">> bid overlap:", json.dumps(r))
    elif a.sync:
        r = sync_size()
        merge(sync=r)
        print(">> bid sync:", json.dumps(r))
    elif a.dry_gate:
        r = dry_gate()
        merge(dry_gate=r)
        print(">> bid dry gate:", json.dumps(r))
    elif a.dry_read:
        r = dry_read(a.dry_read)
        print(">> bid dry read:", json.dumps(r))
        raise SystemExit(0 if r["passes"] else 1)
    elif a.merge_local:
        st = json.loads((a.merge_local / "start_check.json").read_text())
        py = (a.merge_local / "pytest.txt").read_text()
        dry = json.loads((a.merge_local / "dry.json").read_text())
        rec = merge(start_check=st, container_pytest={"summary": py.strip().splitlines()[-1],
                                                      "passes": " passed" in py and "failed" not in py},
                    container_dry=dry)
        print(">> bid merged:", rec["start_check"]["passes"], rec["container_pytest"], rec["container_dry"]["passes"])
    elif a.freeze:
        print(">> bid frozen:", len(freeze()["sha256"]), "files")
    elif a.limits:
        print(json.dumps(limits()))
    else:
        bad = preflight()
        print(">> bid preflight:", "ok" if not bad else bad)
        raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
