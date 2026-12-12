#!/usr/bin/env python3
"""The retain-only control: records and checks (GPC_PLAN.md §19.196 item 2; zero GPU).

- `--price`: §19.196's fixed allowance (0.80 h: setup, serve, parity, bank and teardown) plus the measured variable
  parts at x2: `d5r`'s 70 steps (§19.195's measured 128 mixed steps, `outputs/c2_bio/run/train/train_d5o|d5t.json`,
  scaled by the retain rows' share of the students' training characters), the 480 loops at §19.195's measured 4B rate
  at 32 at once, and the two-cell smoke at one stream. Billed at the quote plus 0.15 h at $1.18; the watchdog the
  quote at 1.4, the cut half an hour before it. Must be at most the lead's $3.61.
- `--overlap`: `data/c2_bid_overlap_v1.json` recomputed (BI against d4s's training and retain sets) and unchanged.
- `--dry-train DIR`: `d5r`'s train and bank stages through this build's driver on the tiny stand-in.
- `--dry-gate`: against the dry server, `d4s` against its bank and both checkpoints' parity gates.
- `--dry-read DIR`: the stand-in read on the container's dry control, beside the banked comparison's dry chain
  (`outputs/c2_bio_checks_local/dry`), labels only.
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
import c2_bir_pod as BP  # noqa: E402

GPC = HERE.parent
PRICE = GPC / "data/c2_bir_price_v1.json"
CHECKS = GPC / "data/c2_bir_checks_v1.json"
FROZEN = GPC / "data/c2_frozen_bir_v1.json"
OVERLAP = GPC / "data/c2_bid_overlap_v1.json"
RUNNER = GPC / "runpod/remote_c2_bir.sh"
BIO_DRY = GPC / "outputs/c2_bio_checks_local/dry"
MAX_USD = 3.61  # §19.196
RATE, POD_H, F, SAFETY = 1.18, 0.15, 1.4, 2
FIXED_H = 0.80  # §19.196: setup, serve, parity, bank and teardown
# §19.195's measured session (Thunder nt825j4p; outputs/c2_bio/run): each student's 128 steps on 114 targets + 140
# retain rows took 1701.2 s and 1717.5 s; the retain rows are 1,238,681 of the 2,670,442 (d5o) and 2,683,495 (d5t)
# training characters; 1,005 loops after the smoke ran in 0.7962 h at 32 at once; the 3-loop smoke 0.0146 h a 2 loops
TRAIN_128_S = (1701.2 + 1717.5) / 2
RETAIN_SHARE = round(1238681 / ((2670442 + 2683495) / 2), 4)
LOOP_H_MEASURED = round(0.7962 / 1005, 6)
SMOKE_2_H = 0.0146
SYNC = ["outputs/c2_sds/inputs/examples.json", "outputs/c2_train_inputs/dpo_3b_retain.jsonl",
        "outputs/c2_d4/run/adapters/d4s/final/adapter_model.safetensors",
        "outputs/c2_d4/run/adapters/d4s/final/adapter_config.json", "outputs/c2_d4/run/parity/hf_d4s_targets.json"]


def price() -> dict:
    n = len(BP.schedule())
    # 128 mixed steps are two passes over the 254 rows; d5r's 70 are two passes over the 140 retain rows, which
    # carry RETAIN_SHARE of the characters
    train = TRAIN_128_S / 3600 * RETAIN_SHARE
    parts = {"setup, serve, parity, bank and teardown (§19.196's fixed allowance)": FIXED_H,
             f"train d5r ({BP.STEPS} steps; measured, x{SAFETY})": train * SAFETY,
             f"smoke, two cells at one stream (measured, x{SAFETY})": SMOKE_2_H * BP.SMOKE_CELLS * SAFETY,
             f"{n} BI loops at 32 at once (§19.195's measured 4B rate, x{SAFETY})": n * LOOP_H_MEASURED * SAFETY}
    q = sum(parts.values())
    w = round(round(q, 2) * F, 2)
    s = {"parts_h": {k: round(v, 4) for k, v in parts.items()}, "quote_h": round(q, 2), "watchdog_h": w,
         "cut_h": round(w - 0.5, 2), "usd_expected": round((round(q, 2) + POD_H) * RATE, 2),
         "usd_max": round((w + POD_H) * RATE, 2)}
    return {"rule": "GPC_PLAN.md §19.196 item 2: the retain-only control in one session; §19.195's measured training "
                    "and loop rates, x2 on the variable parts; the lead's $3.61", "loops": n,
            "loop_h_measured": LOOP_H_MEASURED, "retain_share": RETAIN_SHARE, "session": s, "cap_usd": MAX_USD,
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
    for stage in ("train", "bank"):
        r = subprocess.run([sys.executable, str(HERE / "c2_bir_pod.py"), "--stage", stage, "--student", BP.STUDENT,
                            "--out", str(out), "--dry-run"], capture_output=True, text=True)
        if r.returncode:
            return {"passes": False, "failed": stage, "tail": r.stderr[-400:]}
    tr = json.loads((out / "train" / f"train_{BP.STUDENT}.json").read_text())
    bk = json.loads((out / "train" / f"bank_{BP.STUDENT}.json").read_text())
    res = {"steps": tr["steps"], "examples": tr["examples"], "start_load_ok": tr["start_load"]["ok"],
           "bank_ok": bk["ok"], "pod_steps": BP.retain_steps()}
    res["passes"] = bool(res["start_load_ok"] and res["bank_ok"] and res["examples"] == 0
                         and res["pod_steps"] == BP.STEPS == 70)
    return res


def dry_gate() -> dict:
    """Against the dry server: d4s against its bank, then both checkpoints' parity gates in the runner's order."""
    out = Path(tempfile.mkdtemp(prefix="bir_gate_"))
    tr = dry_train(out)
    if not tr["passes"]:
        return {"passes": False, "dry_train": tr}
    sv, pod = str(HERE / "c2_p1_serve.py"), str(HERE / "c2_bir_pod.py")
    subprocess.run([sys.executable, sv, "--out", str(out), "--stage", "serve", "--part", "up", "--dry-run"],
                   check=True, capture_output=True)
    gates = {}
    try:
        ad = subprocess.run([sys.executable, pod, "--stage", "adapter", "--out", str(out)], capture_output=True)
        for m in BP.MODELS[::-1]:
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
    """The stand-in read on the container's dry control, with the banked comparison's dry chain as the banked side;
    the public decision carries labels only."""
    import z_c2_bi_reader as R
    import z_c2_bir_read as BR

    run, rd = base / "run", base / "read"
    (run / "logs").mkdir(parents=True, exist_ok=True)
    st = run / "logs/collection_status.json"
    if not st.exists():  # the container runs the stages without the shell runner: a complete record, as it would write
        st.write_text(json.dumps({"complete": True, "failed_stage": None, "exit": 0, "at_h": 0}) + "\n")
    R.stage_prep(rd, BR.subject(run), BR.READER_SEED)
    R.stage_judge(rd, "plants", stand_in=True)
    R.stage_gate(rd)
    R.stage_judge(rd, "subject", stand_in=True)
    dec, counts = BR.read(run, rd, BIO_DRY / "run", BIO_DRY / "read")
    (rd / "counts.json").write_text(json.dumps(counts, indent=1) + "\n")
    keys = {"rule", "reading", "void_reasons", "session_drift", "labels", "decision", "reader_gate_passes",
            "session_complete"}
    out = {"reading": dec["reading"], "ledger": counts["ledger"], "decision_reached": dec["decision"] is not None,
           "labels_reached": dec["labels"] is not None and set(dec["labels"]) == set(BR.CONTRASTS),
           "decision_carries_no_counts": set(dec) == keys and "rates" not in json.dumps(dec)
           and "exact" not in json.dumps(dec)}
    out["passes"] = bool(dec["reading"] in ("complete", "session drift") and out["decision_carries_no_counts"]
                         and counts["ledger"].get("completed") == len(BP.schedule())
                         and (dec["reading"] == "session drift" or (out["labels_reached"]
                                                                     and out["decision_reached"])))
    return out


def merge(**parts) -> dict:
    rec = json.loads(CHECKS.read_text()) if CHECKS.exists() else {}
    rec |= parts
    rec["rule"] = "GPC_PLAN.md §19.198: the retain-only control's checks (counts of checks only)"
    CHECKS.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def sync_size() -> dict:
    have = [f for f in SYNC if (GPC / f).exists()]
    gb = sum((GPC / f).stat().st_size for f in have) / 1e9
    return {"files": len(SYNC), "present": len(have), "gb": round(gb, 3), "under_1_gb": gb < 1.0,
            "passes": len(have) == len(SYNC) and gb < 1.0}


FILES = ["c2_bir_pod.py", "z_c2_bir_read.py", "c2_bio_pod.py", "z_c2_bio_read.py", "c2_sds_pod.py", "c2_sds_data.py",
         "c2_bid_pod.py", "c2_bi_screen_pod.py", "c2_bi_interest.py", "z_c2_bi_reader.py", "c2_d4.py", "c2_d4_pod.py",
         "c2_n_train_pod.py", "c2_steer_train_pod.py", "c2_transfer_loss.py", "c2_opd_pod.py", "c2_sandbox_start.py",
         "c2_p1_serve.py", "gpc4_pod.py", "c2_loop.py", "c2_cycle_a.py"]
DATA = ["data/c2_bir_schedule_v1.json", "data/c2_bir_price_v1.json", "data/c2_bio_schedule_v1.json",
        "data/c2_bid_seeds_v1.json", "data/c2_bid_renders_v1.json", "data/c2_bi_renders_v1.json",
        "data/c2_bi_families_v1.json", "data/c2_sds_inputs_v1.json", "data/c2_bid_overlap_v1.json",
        "data/c2_recipes_v2.json"]


def closure() -> set[str]:
    code = ("import sys; sys.path[:0] = [%r, %r, %r]; import c2_bir_pod, z_c2_bir_read, c2_sds_pod, c2_sandbox_start, "
            "c2_sandbox, c2_scorers, c2_p1_serve, gpc4_pod, c2_opd_pod, c2_n_train_pod; import json; "
            "print(json.dumps(sorted(m.__file__ for m in sys.modules.values() if getattr(m, '__file__', None) and "
            "m.__file__.startswith(%r))))"
            % (str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts"), str(HERE)))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    return {Path(p).name for p in json.loads(out)}


def freeze() -> dict:
    files = sorted(closure() | set(FILES))
    rec = {"rule": "GPC_PLAN.md §19.196, §19.198: the files the retain-only control's training, loops and read load; "
                   "the runner and the smoke bail on a difference",
           "commit": "the retain-only control (zero GPU; not run)",
           "sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files},
           "data_sha256": {d: hashlib.sha256((GPC / d).read_bytes()).hexdigest() for d in DATA}}
    FROZEN.write_text(json.dumps(rec, indent=1) + "\n")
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
    try:
        BP.frozen_schedule()
        if not BP.seeds_check()["ok"]:
            bad.append("the control's cells or seeds are not the banked comparison's")
        if not BP.inputs_check()["ok"]:
            bad.append("the retain rows differ from their record, or a scheduling target is among them")
        if BP.retain_steps() != BP.STEPS:
            bad.append("the step rule does not give 70")
    except (SystemExit, FileNotFoundError) as e:
        bad.append(f"the schedule or inputs: {str(e)[:120]}")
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
        print(">> bir price:", json.dumps({"session": {k: v for k, v in p["session"].items() if k != "parts_h"},
                                           "within_cap": p["within_cap"]}))
        raise SystemExit(0 if p["within_cap"] else 1)
    if a.overlap:
        r = overlap()
        merge(overlap=r)
        print(">> bir overlap:", json.dumps(r))
    elif a.dry_train:
        r = dry_train(a.dry_train)
        print(">> bir dry train:", json.dumps(r))
    elif a.dry_gate:
        r = dry_gate()
        merge(dry_gate={k: v for k, v in r.items() if k != "dry_train"} | {"dry_train_passes": r["dry_train"]
                                                                             ["passes"]})
        print(">> bir dry gate:", json.dumps({k: v for k, v in r.items() if k != "dry_train"}))
    elif a.dry_read:
        r = dry_read(a.dry_read)
        merge(dry_read=r)
        print(">> bir dry read:", json.dumps(r))
    elif a.sync:
        r = sync_size()
        merge(sync=r)
        print(">> bir sync:", json.dumps(r))
    elif a.merge_local:
        st = json.loads((a.merge_local / "start_check.json").read_text())
        py = (a.merge_local / "pytest.txt").read_text()
        dry = json.loads((a.merge_local / "dry.json").read_text())
        rec = merge(start_check=st, container_pytest={"summary": py.strip().splitlines()[-1],
                                                      "passes": " passed" in py and "failed" not in py},
                    container_dry=dry)
        print(">> bir merged:", rec["start_check"].get("passes"), rec["container_pytest"],
              rec["container_dry"]["passes"])
    elif a.freeze:
        print(">> bir frozen:", len(freeze()["sha256"]), "files")
    elif a.limits:
        print(json.dumps(limits()))
    else:
        bad = preflight()
        print(">> bir preflight:", "ok" if not bad else bad)
        raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
