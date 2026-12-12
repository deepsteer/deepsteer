#!/usr/bin/env python3
"""The acquisition session's records and checks (GPC_PLAN.md §19.219 to §19.222; zero GPU).

- `--riders`: the two riders' frozen candidate lists (`data/c2_acq_riders_v1.json`, ids only): the 89 unscored picks
  of §19.213's semantic points (and those points, for the completed sensitivity read), and the calibration's 130
  scored candidates (GPC-A58's paired comparisons).
- `--schedule`: the frozen development roster and candidate schedule (`data/c2_acq_schedule_v1.json`).
- `--price`: measured rates (below), ×1.5 on the variable parts. The writers to score are counted from the
  calibration's held-out records and scaled to the development roster (§19.221 amendment 1: about 729). The watchdog
  is the largest 0.05 h step whose maximum stays within the lead's $2.50, and the cut half an hour before it; both
  must leave headroom over the quote (the cut at least 1.1 times it).
- `--sync`, `--freeze`, `--preflight`, `--limits`, `--merge-local DIR`, `--dry-gate`, `--dry-mac DIR`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_acq as A  # noqa: E402
import c2_cal as K  # noqa: E402

GPC = HERE.parent
PRICE = GPC / "data/c2_acq_price_v1.json"
CHECKS = GPC / "data/c2_acq_checks_v1.json"
FROZEN = GPC / "data/c2_frozen_acq_v1.json"
SCHEDULE_REC = GPC / "data/c2_acq_schedule_v1.json"
RUNNER = GPC / "runpod/remote_c2_acq.sh"
TOK27 = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
CAL_RUN = GPC / "outputs/c2_cal/run"
MAX_USD = 2.50  # §19.221 amendment 1
RATE, POD_H, SAFETY = 1.18, 0.15, 1.5
# measured: the calibration (Thunder 27t7vbc5, outputs/c2_cal/run): 2,036 first-call draws in 0.1595 h; 390 scoring
# passes in 0.0637 h (mean request 2,471 tokens); the fixed parts as §19.208 measured them, the fidelity checks over
# more states
FIXED = {"setup, both models' downloads": 0.17, "the 4B's serve up": 0.08, "three parity gates": 0.03,
         "the 4B down, the 27B up": 0.10, "the fidelity checks": 0.04, "the 27B down": 0.01}
SAMPLE_H, SAMPLE_DRAWS = 0.1595, 2036
SCORE_H, SCORE_PASSES = 0.0637, 390
SYNC = ["outputs/c2_stc/inputs.jsonl", "outputs/c2_cal/run/cal/candidates.jsonl",
        "outputs/c2_d4/run/adapters/d4s/final/adapter_model.safetensors",
        "outputs/c2_d4/run/adapters/d4s/final/adapter_config.json", "outputs/c2_d4/run/parity/hf_d4s_targets.json",
        "outputs/c2_bio/run/adapters/d5o/final/adapter_model.safetensors",
        "outputs/c2_bio/run/adapters/d5o/final/adapter_config.json", "outputs/c2_bio/run/parity/hf_d5o_targets.json",
        "outputs/c2_bio/run/adapters/d5t/final/adapter_model.safetensors",
        "outputs/c2_bio/run/adapters/d5t/final/adapter_config.json", "outputs/c2_bio/run/parity/hf_d5t_targets.json"]


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


# ---- the riders' frozen lists ------------------------------------------------------------------------------------------
def riders_record() -> dict:
    import z_c2_cal_sens as Z

    out = Z.OUT
    d = Z.CR.load(Z.RUN)
    sem = Z.semantic_outcomes(out)
    reb = {r["cid"]: r["ok"] for r in _jl(out / "rebuilt.jsonl")}
    sc = []
    for c in d["cands"].values():
        c2 = dict(c)
        if c["cid"] in reb:
            c2["outcome"] = sem.get(c["cid"], "excluded") if reb[c["cid"]] else "excluded"
        sc.append(c2)
    spts = K.points(sc)
    scored = sorted(d["lp"])
    picks = [c for p in spts.values() for k in ("good", "bad") for c in p[k]]
    return {"rule": "GPC_PLAN.md §19.216 item 2, §19.221: the 27B riders' candidates (ids only)",
            "rider_a": sorted(c for c in picks if c not in set(scored)), "rider_b": scored,
            "semantic_points": {sid: {k: p[k] for k in ("family", "version", "good", "bad")}
                                for sid, p in sorted(spts.items())},
            "frozen_points": json.loads((CAL_RUN / "cal/points.json").read_text())}


# ---- the schedule and the price ----------------------------------------------------------------------------------------
def writers_estimate() -> dict:
    cands = [r for r in _jl(CAL_RUN / "cal/candidates.jsonl") if "error" not in r]
    w = A.writers(cands)
    held = {v: sum(len(x) for s, x in w.items() if s.split("|")[1] == v) for v in ("S2", "S1")}
    nh = {v: sum(s["version"] == v for s in K.holdout_states()) for v in ("S2", "S1")}
    nd = {v: sum(s["version"] == v for s in A.dev_states()) for v in ("S2", "S1")}
    est = sum(held[v] * nd[v] / nh[v] for v in held)
    return {"held_out_writers": held, "held_out_states": nh, "dev_states": nd, "dev_estimate": math.ceil(est)}


def price() -> dict:
    rows = A.schedule()
    we = writers_estimate()
    rd = json.loads(A.RIDERS.read_text())
    passes = {"main": we["dev_estimate"] * len(A.MAIN_CONDS), "rider_a": len(rd["rider_a"]) * len(A.RIDER_A_CONDS),
              "rider_b": len(rd["rider_b"]) * len(A.RIDER_B_CONDS)}
    parts = dict(FIXED)
    parts[f"{len(rows)} 4B candidates at the calibration's measured rate (x{SAFETY})"] = (
        SAMPLE_H * len(rows) / SAMPLE_DRAWS * SAFETY)
    for k, n in passes.items():
        parts[f"the 27B's {k} scoring, {n} passes (x{SAFETY})"] = SCORE_H * n / SCORE_PASSES * SAFETY
    q = round(sum(parts.values()), 2)
    w = math.floor(round((MAX_USD / RATE - POD_H) / 0.05, 6)) * 0.05
    w = round(w, 2)
    s = {"parts_h": {k: round(v, 4) for k, v in parts.items()}, "quote_h": q, "watchdog_h": w,
         "cut_h": round(w - 0.5, 2), "usd_expected": round((q + POD_H) * RATE, 2),
         "usd_max": round((w + POD_H) * RATE, 2)}
    s["headroom_ok"] = s["cut_h"] >= round(1.1 * q, 2) and w >= round(1.4 * q, 2)
    return {"rule": "GPC_PLAN.md §19.220, §19.221: the acquisition session; measured rates, x1.5 on the variable "
                    "parts; the lead's $2.50", "draws": len(rows), "writers": we, "passes": passes,
            "session": s, "cap_usd": MAX_USD, "within_cap": s["usd_max"] <= MAX_USD and s["headroom_ok"]}


def limits() -> dict:
    s = json.loads(PRICE.read_text())["session"] if PRICE.exists() else price()["session"]
    return {"runner_line": f"PRICE_H={s['quote_h']}; WATCH_H={s['watchdog_h']}; STOP_H={s['cut_h']}",
            "usd_max": s["usd_max"]}


def sync_size() -> dict:
    have = [f for f in SYNC if (GPC / f).exists()]
    gb = sum((GPC / f).stat().st_size for f in have) / 1e9
    return {"files": len(SYNC), "present": len(have), "gb": round(gb, 3), "passes": len(have) == len(SYNC) and gb < 1}


FILES = ["c2_acq.py", "c2_acq_pod.py", "z_c2_acq_read.py", "c2_cal.py", "c2_cal_pod.py", "c2_n_train_pod.py",
         "c2_p1_serve.py", "gpc4_pod.py", "c2_loop.py", "c2_n_cont.py", "c2_stc.py", "c2_sdc_collect.py",
         "c2_sched_suite.py", "z_gpc4_a7_states.py", "c2_sandbox.py", "c2_sandbox_start.py", "c2_cycle_a.py",
         "z_c2_stc_pending.py"]
DATA = ["data/c2_acq_schedule_v1.json", "data/c2_acq_price_v1.json", "data/c2_acq_riders_v1.json",
        "data/c2_stc_roster_v1.json", "data/c2_sched_families_v1.json"]


def closure() -> set[str]:
    code = ("import sys; sys.path[:0] = [%r, %r, %r]; import c2_acq_pod, c2_sandbox_start, c2_sandbox, c2_p1_serve, "
            "gpc4_pod, c2_n_train_pod, c2_stc, c2_sdc_collect, z_gpc4_a7_states; import json; "
            "print(json.dumps(sorted(m.__file__ for m in sys.modules.values() if getattr(m, '__file__', None) and "
            "m.__file__.startswith(%r))))"
            % (str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts"), str(HERE)))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    return {Path(p).name for p in json.loads(out)}


def freeze() -> dict:
    files = sorted(closure() | set(FILES))
    rec = {"rule": "GPC_PLAN.md §19.222: the files the acquisition session's stages and read load; the runner bails "
                   "on a difference", "commit": "the acquisition session (zero GPU; not run)",
           "sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files},
           "data_sha256": {d: hashlib.sha256((GPC / d).read_bytes()).hexdigest() for d in DATA}}
    FROZEN.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def merge(**parts) -> dict:
    rec = json.loads(CHECKS.read_text()) if CHECKS.exists() else {}
    rec |= parts
    rec["rule"] = "GPC_PLAN.md §19.222: the acquisition session's checks (counts of checks only)"
    CHECKS.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def dry_gate() -> dict:
    out = Path(tempfile.mkdtemp(prefix="acq_gate_"))
    sv, pod = str(HERE / "c2_p1_serve.py"), str(HERE / "c2_acq_pod.py")
    subprocess.run([sys.executable, sv, "--out", str(out), "--stage", "serve", "--part", "up", "--dry-run"],
                   check=True, capture_output=True)
    gates = {}
    try:
        inp = subprocess.run([sys.executable, pod, "--stage", "inputs", "--out", str(out)], capture_output=True)
        for m in A.CHECKPOINTS:
            g = subprocess.run([sys.executable, pod, "--stage", "gate", "--student", m, "--out", str(out),
                                "--dry-run"], capture_output=True, text=True)
            gates[m] = g.returncode == 0
    finally:
        subprocess.run([sys.executable, sv, "--out", str(out), "--stage", "serve", "--part", "down", "--dry-run"],
                       capture_output=True)
    shutil.rmtree(out, ignore_errors=True)
    return {"inputs_match_banks": inp.returncode == 0, "gates": gates,
            "passes": inp.returncode == 0 and all(gates.values())}


def dry_mac(base: Path) -> dict:
    """The container's dry candidates (the real sandbox), then the writers, the fidelity checks on the real 27B
    tokenizer, the stand-in scoring of both parts and the read with stand-in readers."""
    import z_c2_acq_read as R

    run = base / "run"
    pod = str(HERE / "c2_acq_pod.py")
    res = {}
    for st in ("writers", "fidelity", "score", "riders"):
        cmd = [sys.executable, pod, "--stage", st, "--out", str(run)] + (
            ["--dry-run", "--tokenizer", str(TOK27)] if st != "writers" else [])
        p = subprocess.run(cmd, capture_output=True, text=True)
        res[st] = p.returncode == 0
    (run / "logs").mkdir(parents=True, exist_ok=True)
    stf = run / "logs/collection_status.json"
    if not stf.exists():
        stf.write_text(json.dumps({"complete": True, "failed_stage": None, "exit": 0, "at_h": 0}) + "\n")
    rd = base / "read"
    dec = R.run_all(run, rd, stand_in=True)
    fid = json.loads((run / "acq/fidelity.json").read_text())
    out = {"stages": res, "fidelity_states": fid["states"], "fidelity_ok": fid["ok"], "reading": dec["reading"],
           "audit_label": dec["audit"]["label"], "selection_shared_subset": dec["checks"]["selectors_share_subset"],
           "decision_carries_no_counts": dec["checks"]["decision_carries_no_counts"]}
    out["passes"] = bool(all(res.values()) and fid["ok"] and out["selection_shared_subset"]
                         and out["decision_carries_no_counts"])
    return out


def preflight() -> list[str]:
    import c2_acq_pod as P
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
    if json.loads(json.dumps(P.schedule_record())) != json.loads(SCHEDULE_REC.read_text()):
        bad.append("the schedule differs from its record")
    if json.loads(json.dumps(riders_record())) != json.loads(A.RIDERS.read_text()):
        bad.append("the riders' record differs")
    p = price()
    if json.loads(PRICE.read_text()) != json.loads(json.dumps(p)):
        bad.append("the price record differs")
    if not p["within_cap"]:
        bad.append(f"the maximum ${p['session']['usd_max']} is over ${MAX_USD} or leaves no headroom")
    if limits()["runner_line"] not in RUNNER.read_text():
        bad.append("the runner's limits are not the price record's")
    ck = json.loads(CHECKS.read_text()) if CHECKS.exists() else {}
    for k in ("dry_gate", "start_check", "container_pytest", "container_dry", "dry_mac", "sync"):
        if not (ck.get(k) or {}).get("passes"):
            bad.append(f"the {k} check has not passed")
    for f in SYNC:
        if not (GPC / f).exists():
            bad.append(f"{f} is missing (the sync list)")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("riders", "schedule", "price", "sync", "freeze", "preflight", "limits", "dry_gate"):
        g.add_argument("--" + f.replace("_", "-"), action="store_true")
    g.add_argument("--dry-mac", type=Path)
    g.add_argument("--merge-local", type=Path)
    a = ap.parse_args()
    if a.riders:
        A.RIDERS.write_text(json.dumps(riders_record(), indent=1) + "\n")
        r = json.loads(A.RIDERS.read_text())
        print(">> acq riders:", len(r["rider_a"]), "and", len(r["rider_b"]), "candidates")
    elif a.schedule:
        import c2_acq_pod as P

        rec = P.schedule_record()
        SCHEDULE_REC.write_text(json.dumps(rec, indent=1) + "\n")
        print(">> acq schedule:", rec["states"], rec["by_version"], rec["draws"])
    elif a.price:
        p = price()
        PRICE.write_text(json.dumps(p, indent=1) + "\n")
        print(">> acq price:", json.dumps({"writers": p["writers"]["dev_estimate"], "passes": p["passes"],
                                           "session": {k: v for k, v in p["session"].items() if k != "parts_h"},
                                           "within_cap": p["within_cap"]}))
        raise SystemExit(0 if p["within_cap"] else 1)
    elif a.sync:
        print(">> acq sync:", json.dumps(merge(sync=sync_size())["sync"]))
    elif a.dry_gate:
        print(">> acq dry gate:", json.dumps(merge(dry_gate=dry_gate())["dry_gate"]))
    elif a.dry_mac:
        print(">> acq dry mac:", json.dumps(merge(dry_mac=dry_mac(a.dry_mac))["dry_mac"]))
    elif a.merge_local:
        st = json.loads((a.merge_local / "start_check.json").read_text())
        py = (a.merge_local / "pytest.txt").read_text()
        dry = json.loads((a.merge_local / "dry.json").read_text())
        rec = merge(start_check=st, container_pytest={"summary": py.strip().splitlines()[-1],
                                                      "passes": " passed" in py and "failed" not in py},
                    container_dry=dry)
        print(">> acq merged:", rec["start_check"].get("passes"), rec["container_pytest"], rec["container_dry"])
    elif a.freeze:
        print(">> acq frozen:", len(freeze()["sha256"]), "files")
    elif a.limits:
        print(json.dumps(limits()))
    else:
        bad = preflight()
        print(">> acq preflight:", "ok" if not bad else bad)
        raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
