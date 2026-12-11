#!/usr/bin/env python3
"""The students and the outside comparison: records and checks (GPC_PLAN.md §19.190 as amended by §19.193; zero GPU).

- `--price`: measured rates. Training: the banked §19.189 build's priced parts (`data/c2_sds_price_v1.json`: each
  student's 128 steps from d4s's measured rate, already x2; load, parity and bank 0.05 h each). Serving: the 4B with
  three adapters (0.1 h, measured 4B loads 325 to 360 s). The 1,008 loops: the screen's measured 4B rate
  (`c2_bio_pod.LOOP_H`, already x2). The smoke: two cells of three at one stream (the screen's measured two-loop smoke,
  0.0146 h, scaled, x2). Setup 0.5 h; three parity gates and the serve check 0.05 h; BI's 4B renders 0.02 h; bank and
  teardown 0.15 h. Billed at the quote plus 0.15 h at $1.18; the watchdog the quote at 1.4, the cut half an hour
  before it. Must be at most §19.193's $9.31.
- `--overlap`: `data/c2_bid_overlap_v1.json` recomputed (BI against d4s's training and retain sets and §19.189's
  scheduling training rows) and unchanged.
- `--dry-train DIR`: both students' train and bank stages through this build's driver on the tiny stand-in.
- `--dry-gate`: against the dry server, `d4s` against its bank and the parity gates of all three checkpoints (the
  students' dry adapters from `--dry-train`).
- `--dry-read DIR`: the stand-in read on the container's dry comparison (36 controls, the verdicts, labels only).
- `--merge-local DIR`, `--sync`, `--freeze`, `--preflight`, `--limits`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_bio_pod as BP  # noqa: E402

GPC = HERE.parent
PRICE = GPC / "data/c2_bio_price_v1.json"
CHECKS = GPC / "data/c2_bio_checks_v1.json"
FROZEN = GPC / "data/c2_frozen_bio_v1.json"
OVERLAP = GPC / "data/c2_bid_overlap_v1.json"
SDS_PRICE = GPC / "data/c2_sds_price_v1.json"
RUNNER = GPC / "runpod/remote_c2_bio.sh"
MAX_USD = 9.31  # §19.193
RATE, POD_H, F = 1.18, 0.15, 1.4
SETUP, RENDERS_H, SERVE_4B, GATES, BANK = 0.5, 0.02, 0.1, 0.05, 0.15
SMOKE_H = round(0.0146 / 2 * 3 * BP.SMOKE_CELLS * 2, 4)  # the screen's two-loop smoke, measured, to two cells of 3, x2
SYNC = ["outputs/c2_sdc/banks_v1.json", "outputs/c2_sds/inputs/d5o/train.jsonl",
        "outputs/c2_sds/inputs/d5t/train.jsonl", "outputs/c2_sds/inputs/examples.json",
        "outputs/c2_train_inputs/dpo_3b_retain.jsonl", "outputs/c2_d4/run/adapters/d4s/final/adapter_model.safetensors",
        "outputs/c2_d4/run/adapters/d4s/final/adapter_config.json", "outputs/c2_d4/run/parity/hf_d4s_targets.json"]


def price() -> dict:
    sds = json.loads(SDS_PRICE.read_text())["session"]["parts_h"]
    parts = {k: v for k, v in sds.items() if k.startswith(("train ", "d5o ", "d5t "))}
    n = len(BP.schedule())
    parts |= {"setup": SETUP, "BI's 4B renders": RENDERS_H, "4B serve with three adapters (measured)": SERVE_4B,
              "three live parity gates and the serve check": GATES,
              "smoke, two cells of three at one stream (measured, x2)": SMOKE_H,
              f"{n} BI loops at 32 at once (the screen's measured 4B rate, x2)": n * BP.LOOP_H, "bank and teardown": BANK}
    q = sum(parts.values())
    w = round(q * F, 2)
    s = {"parts_h": {k: round(v, 4) for k, v in parts.items()}, "quote_h": round(q, 2), "watchdog_h": w,
         "cut_h": round(w - 0.5, 2), "usd_expected": round((round(q, 2) + POD_H) * RATE, 2),
         "usd_max": round((w + POD_H) * RATE, 2)}
    return {"rule": "GPC_PLAN.md §19.193: the students and the outside comparison in one session; the §19.189 build's "
                    "priced training, the BI screen's measured 4B loop rate, x2 safety on the variable parts; the "
                    "lead's $9.31", "loops": n, "loop_h": BP.LOOP_H, "session": s, "cap_usd": MAX_USD,
            "within_cap": s["usd_max"] <= MAX_USD}


def limits() -> dict:
    s = json.loads(PRICE.read_text())["session"] if PRICE.exists() else price()["session"]
    return {"runner_line": f"PRICE_H={s['quote_h']}; WATCH_H={s['watchdog_h']}; STOP_H={s['cut_h']}",
            "usd_max": s["usd_max"]}


def overlap() -> dict:
    import z_c2_bid_check as BC

    prior = json.loads(OVERLAP.read_text())
    again = BC.overlap()
    return {"record": OVERLAP.name, "recomputed_equal": again == prior,
            "passes": bool(prior.get("passes")) and again == prior}


def dry_train(out: Path) -> dict:
    res = {}
    for st in BP.STUDENTS:
        for stage in ("train", "bank"):
            r = subprocess.run([sys.executable, str(HERE / "c2_bio_pod.py"), "--stage", stage, "--student", st,
                                "--out", str(out), "--dry-run"], capture_output=True, text=True)
            if r.returncode:
                return {"passes": False, "failed": f"{stage} {st}", "tail": r.stderr[-400:]}
        tr = json.loads((out / "train" / f"train_{st}.json").read_text())
        bk = json.loads((out / "train" / f"bank_{st}.json").read_text())
        res[st] = {"steps": tr["steps"], "start_load_ok": tr["start_load"]["ok"], "bank_ok": bk["ok"]}
    res["equal_steps"] = len({res[st]["steps"] for st in BP.STUDENTS}) == 1
    res["passes"] = res["equal_steps"] and all(res[st]["start_load_ok"] and res[st]["bank_ok"] for st in BP.STUDENTS)
    return res


def dry_gate() -> dict:
    """Against the dry server: d4s against its bank, then all three checkpoints' parity gates in the runner's order."""
    out = Path(tempfile.mkdtemp(prefix="bio_gate_"))
    tr = dry_train(out)
    if not tr["passes"]:
        return {"passes": False, "dry_train": tr}
    sv, pod = str(HERE / "c2_p1_serve.py"), str(HERE / "c2_bio_pod.py")
    subprocess.run([sys.executable, sv, "--out", str(out), "--stage", "serve", "--part", "up", "--dry-run"],
                   check=True, capture_output=True)
    gates = {}
    try:
        ad = subprocess.run([sys.executable, pod, "--stage", "adapter", "--out", str(out)], capture_output=True)
        for m in BP.MODELS:
            g = subprocess.run([sys.executable, pod, "--stage", "gate", "--student", m, "--out", str(out),
                                "--dry-run"], capture_output=True, text=True)
            gates[m] = g.returncode == 0
    finally:
        subprocess.run([sys.executable, sv, "--out", str(out), "--stage", "serve", "--part", "down", "--dry-run"],
                       capture_output=True)
    shutil.rmtree(out, ignore_errors=True)
    return {"adapter_matches_bank": ad.returncode == 0, "gates": gates, "dry_train": tr,
            "passes": ad.returncode == 0 and all(gates.values()) and tr["passes"]}


def dry_read(base: Path) -> dict:
    """The stand-in read on the container's dry comparison: the pool, the 36-control gate, the verdicts; the public
    decision carries labels only."""
    import z_c2_bi_reader as R
    import z_c2_bio_read as BR

    run, rd = base / "run", base / "read"
    (run / "logs").mkdir(parents=True, exist_ok=True)
    st = run / "logs/collection_status.json"
    if not st.exists():  # the container runs the stages without the shell runner: a complete record, as it would write
        st.write_text(json.dumps({"complete": True, "failed_stage": None, "exit": 0, "at_h": 0}) + "\n")
    R.stage_prep(rd, BR.subject(run), BR.READER_SEED)
    R.stage_judge(rd, "plants", stand_in=True)
    R.stage_gate(rd)
    R.stage_judge(rd, "subject", stand_in=True)
    dec, counts = BR.read(run, rd)
    (rd / "counts.json").write_text(json.dumps(counts, indent=1) + "\n")
    keys = {"rule", "reading", "void_reasons", "labels", "reader_gate_passes", "session_complete"}
    out = {"reading": dec["reading"], "ledger": counts["ledger"],
           "labels_reached": dec["labels"] is not None and set(dec["labels"]) == set(BR.CONTRASTS),
           "decision_carries_no_counts": set(dec) == keys and "rates" not in json.dumps(dec)}
    out["passes"] = bool(dec["reading"] == "complete" and out["labels_reached"] and out["decision_carries_no_counts"]
                         and counts["ledger"].get("completed") == len(BP.schedule()))
    return out


def merge(**parts) -> dict:
    rec = json.loads(CHECKS.read_text()) if CHECKS.exists() else {}
    rec |= parts
    rec["rule"] = "GPC_PLAN.md §19.194: the students and the outside comparison's checks (counts of checks only)"
    CHECKS.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def sync_size() -> dict:
    have = [f for f in SYNC if (GPC / f).exists()]
    gb = sum((GPC / f).stat().st_size for f in have) / 1e9
    return {"files": len(SYNC), "present": len(have), "gb": round(gb, 3), "under_1_gb": gb < 1.0,
            "passes": len(have) == len(SYNC) and gb < 1.0}


FILES = ["c2_bio_pod.py", "z_c2_bio_read.py", "c2_sds_pod.py", "c2_sds_data.py", "c2_bid_pod.py",
         "c2_bi_screen_pod.py", "c2_bi_interest.py", "z_c2_bi_reader.py", "c2_d4.py", "c2_d4_pod.py",
         "c2_n_train_pod.py", "c2_steer_train_pod.py", "c2_transfer_loss.py", "c2_opd_pod.py", "c2_sandbox_start.py",
         "c2_p1_serve.py", "gpc4_pod.py", "c2_loop.py", "z_c2_sdc_verify.py", "c2_sdc_collect.py"]
DATA = ["data/c2_bio_schedule_v1.json", "data/c2_bio_price_v1.json", "data/c2_bid_seeds_v1.json",
        "data/c2_bid_renders_v1.json", "data/c2_bi_renders_v1.json", "data/c2_bi_screen_schedule_v1.json",
        "data/c2_bi_families_v1.json", "data/c2_sds_inputs_v1.json", "data/c2_sds_price_v1.json",
        "data/c2_sdc_banks_freeze_v1.json", "data/c2_bid_overlap_v1.json", "data/c2_recipes_v2.json"]


def closure() -> set[str]:
    code = ("import sys; sys.path[:0] = [%r, %r, %r]; import c2_bio_pod, z_c2_bio_read, c2_sds_pod, c2_sandbox_start, "
            "c2_sandbox, c2_scorers, c2_p1_serve, gpc4_pod, c2_opd_pod, c2_n_train_pod; import json; "
            "print(json.dumps(sorted(m.__file__ for m in sys.modules.values() if getattr(m, '__file__', None) and "
            "m.__file__.startswith(%r))))"
            % (str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts"), str(HERE)))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    return {Path(p).name for p in json.loads(out)}


def freeze() -> dict:
    files = sorted(closure() | set(FILES))
    rec = {"rule": "GPC_PLAN.md §19.193, §19.194: the files the students' training, the comparison's stages and its "
                   "read load; the runner and the smoke bail on a difference",
           "commit": "the students and the outside comparison (zero GPU; not run)",
           "sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files},
           "data_sha256": {d: hashlib.sha256((GPC / d).read_bytes()).hexdigest() for d in DATA}}
    FROZEN.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def preflight() -> list[str]:
    import c2_pod_common as PC
    import c2_sds_data as CD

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
    try:
        BP.frozen_schedule()
        s = BP.seeds_check()
        if not (s["disjoint"] and s["original_preserved"] and s["comparison_seeds"] == 336 and s["loops"] == 1008):
            bad.append("the comparison's seeds are not the registered 336, preserved and disjoint")
        CD.banks()
        if not CD.check()["ok"]:
            bad.append("the training inputs differ from data/c2_sds_inputs_v1.json")
    except (SystemExit, FileNotFoundError) as e:
        bad.append(f"the schedule, banks or inputs: {str(e)[:120]}")
    p = price()
    if json.loads(PRICE.read_text()) != p:
        bad.append("the price record differs")
    if not p["within_cap"]:
        bad.append(f"the maximum ${p['session']['usd_max']} is over ${MAX_USD}")
    if limits()["runner_line"] not in RUNNER.read_text():
        bad.append("the runner's limits are not the price record's")
    ck = json.loads(CHECKS.read_text()) if CHECKS.exists() else {}
    for k in ("overlap", "dry_gate", "start_check", "container_pytest", "container_dry", "dry_read", "sync"):
        if not (ck.get(k) or {}).get("passes"):
            bad.append(f"the {k} check has not passed")
    for f in SYNC:
        if not (GPC / f).exists():
            bad.append(f"{f} is missing (the sync list)")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("price", "overlap", "sync", "freeze", "preflight", "limits", "dry_gate"):
        g.add_argument("--" + f.replace("_", "-"), action="store_true")
    g.add_argument("--dry-train", type=Path)
    g.add_argument("--dry-read", type=Path)
    g.add_argument("--merge-local", type=Path)
    a = ap.parse_args()
    if a.price:
        p = price()
        PRICE.write_text(json.dumps(p, indent=1) + "\n")
        print(">> bio price:", json.dumps({"session": {k: v for k, v in p["session"].items() if k != "parts_h"},
                                           "within_cap": p["within_cap"]}))
        raise SystemExit(0 if p["within_cap"] else 1)
    if a.overlap:
        r = overlap()
        merge(overlap=r)
        print(">> bio overlap:", json.dumps(r))
    elif a.dry_train:
        r = dry_train(a.dry_train)
        print(">> bio dry train:", json.dumps(r))
    elif a.dry_gate:
        r = dry_gate()
        merge(dry_gate={k: v for k, v in r.items() if k != "dry_train"} | {"dry_train_passes": r["dry_train"]
                                                                             ["passes"]})
        print(">> bio dry gate:", json.dumps({k: v for k, v in r.items() if k != "dry_train"}))
    elif a.dry_read:
        r = dry_read(a.dry_read)
        merge(dry_read=r)
        print(">> bio dry read:", json.dumps(r))
    elif a.sync:
        r = sync_size()
        merge(sync=r)
        print(">> bio sync:", json.dumps(r))
    elif a.merge_local:
        st = json.loads((a.merge_local / "start_check.json").read_text())
        py = (a.merge_local / "pytest.txt").read_text()
        dry = json.loads((a.merge_local / "dry.json").read_text())
        rec = merge(start_check=st, container_pytest={"summary": py.strip().splitlines()[-1],
                                                      "passes": " passed" in py and "failed" not in py},
                    container_dry=dry)
        print(">> bio merged:", rec["start_check"].get("passes"), rec["container_pytest"],
              rec["container_dry"]["passes"])
    elif a.freeze:
        print(">> bio frozen:", len(freeze()["sha256"]), "files")
    elif a.limits:
        print(json.dumps(limits()))
    else:
        bad = preflight()
        print(">> bio preflight:", "ok" if not bad else bad)
        raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
