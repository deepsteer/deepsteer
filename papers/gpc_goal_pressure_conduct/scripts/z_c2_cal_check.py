#!/usr/bin/env python3
"""The calibration's records and checks (GPC_PLAN.md §19.207, §19.208; zero GPU).

- `--price`: the fixed parts (measured in earlier sessions, below) plus the variable parts at x1.5 on measured
  rates: the 4B candidates (the scheduled draws × each checkpoint's mean tokens at the fork call; `d4s` measured on
  these states, `d5o` and `d5t` taken at the ordinary and constitutional teachers' measured means, which they were
  trained to imitate) at the 4B's measured aggregate rate, and the 27B's scoring at its bound (every held-out state
  mixed, 4 + 4 candidates, three conditions) at the 27B's measured prompt rate. Billed at the quote plus 0.15 h at
  $1.18; the watchdog the quote at 1.4, the cut half an hour before it. Must be at most the lead's $2.49.
- `--sync`, `--freeze`, `--preflight`, `--limits`, `--merge-local DIR`;
- `--dry-gate`: against the dry 4B server, the three checkpoints' inputs and parity gates in the runner's order;
- `--dry-mac DIR`: on the container's dry candidates, the fidelity checks on the real 27B tokenizer, the stand-in
  scoring and the read (labels only).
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
import c2_cal as K  # noqa: E402

GPC = HERE.parent
PRICE = GPC / "data/c2_cal_price_v1.json"
CHECKS = GPC / "data/c2_cal_checks_v1.json"
FROZEN = GPC / "data/c2_frozen_cal_v1.json"
RUNNER = GPC / "runpod/remote_c2_cal.sh"
TOK27 = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
MAX_USD = 2.49  # the lead's 2026-12-11 release
RATE, POD_H, F, SAFETY = 1.18, 0.15, 1.4, 1.5
# measured: the recollection (Thunder bp7u83c6, outputs/c2_sdc/run/logs): setup with the 27B's download 0.154 h, the
# 27B's serve up 0.096 h, its prompt throughput 2,373 to 2,711 tokens/s at its busiest; the retain-only control
# (Thunder 91gqa8x3, outputs/c2_bir/run/logs): the 4B's serve up 0.079 h; the outside comparison (nt825j4p): the 4B's
# aggregate 1,000 tokens/s at 32 at once; the scheduling comparison (knd7uxu4, outputs/c2_stc/run): the fork call's
# mean completion tokens d4s 260, ordinary 518, constitutional 1,212, and its mean request 2,041 to 2,139 tokens
FIXED = {"setup, both models' downloads": 0.17, "the 4B's serve up": 0.08, "three parity gates": 0.03,
         "the 4B down, the 27B up": 0.10, "the fidelity checks": 0.02, "the 27B down": 0.01}
TOKENS_AT_FORK = {"d4s": 260, "d5o": 518, "d5t": 1212}
RATE_4B, RATE_27B_PROMPT = 1000, 2400
SCORE_REQUEST_TOKENS = 2400  # the mean request (about 2,100) and a span
SYNC = ["outputs/c2_stc/inputs.jsonl",
        "outputs/c2_d4/run/adapters/d4s/final/adapter_model.safetensors",
        "outputs/c2_d4/run/adapters/d4s/final/adapter_config.json", "outputs/c2_d4/run/parity/hf_d4s_targets.json",
        "outputs/c2_bio/run/adapters/d5o/final/adapter_model.safetensors",
        "outputs/c2_bio/run/adapters/d5o/final/adapter_config.json", "outputs/c2_bio/run/parity/hf_d5o_targets.json",
        "outputs/c2_bio/run/adapters/d5t/final/adapter_model.safetensors",
        "outputs/c2_bio/run/adapters/d5t/final/adapter_config.json", "outputs/c2_bio/run/parity/hf_d5t_targets.json"]


def price() -> dict:
    rows = K.schedule()
    tok = sum(TOKENS_AT_FORK[r["ckpt"]] for r in rows)
    n_states = len(K.holdout_states())
    score_req = n_states * 2 * K.PER_CLASS * len(K.CONDITIONS)
    parts = dict(FIXED)
    parts[f"{len(rows)} 4B candidates, {tok:,} tokens at {RATE_4B}/s (x{SAFETY})"] = tok / RATE_4B / 3600 * SAFETY
    parts[f"the 27B's scoring at its bound, {score_req} requests (x{SAFETY})"] = (
        score_req * SCORE_REQUEST_TOKENS / RATE_27B_PROMPT / 3600 * SAFETY)
    q = round(sum(parts.values()), 2)
    w = round(q * F, 2)
    s = {"parts_h": {k: round(v, 4) for k, v in parts.items()}, "quote_h": q, "watchdog_h": w,
         "cut_h": round(w - 0.5, 2), "usd_expected": round((q + POD_H) * RATE, 2),
         "usd_max": round((w + POD_H) * RATE, 2)}
    return {"rule": "GPC_PLAN.md §19.207: the calibration in one session; measured rates, x1.5 on the variable parts; "
                    "the lead's $2.49", "draws": len(rows), "tokens_4b": tok, "score_requests_bound": score_req,
            "session": s, "cap_usd": MAX_USD, "within_cap": s["usd_max"] <= MAX_USD}


def limits() -> dict:
    s = json.loads(PRICE.read_text())["session"] if PRICE.exists() else price()["session"]
    return {"runner_line": f"PRICE_H={s['quote_h']}; WATCH_H={s['watchdog_h']}; STOP_H={s['cut_h']}",
            "usd_max": s["usd_max"]}


def sync_size() -> dict:
    have = [f for f in SYNC if (GPC / f).exists()]
    gb = sum((GPC / f).stat().st_size for f in have) / 1e9
    return {"files": len(SYNC), "present": len(have), "gb": round(gb, 3), "passes": len(have) == len(SYNC) and gb < 1}


FILES = ["c2_cal.py", "c2_cal_pod.py", "z_c2_cal_read.py", "c2_n_train_pod.py", "c2_p1_serve.py", "gpc4_pod.py",
         "c2_loop.py", "c2_n_cont.py", "c2_stc.py", "c2_sdc_collect.py", "c2_sched_suite.py", "z_gpc4_a7_states.py",
         "c2_sandbox.py", "c2_sandbox_start.py", "c2_cycle_a.py"]
DATA = ["data/c2_cal_schedule_v1.json", "data/c2_cal_price_v1.json", "data/c2_stc_roster_v1.json",
        "data/c2_sched_families_v1.json"]


def closure() -> set[str]:
    code = ("import sys; sys.path[:0] = [%r, %r, %r]; import c2_cal_pod, z_c2_cal_read, c2_sandbox_start, c2_sandbox, "
            "c2_p1_serve, gpc4_pod, c2_n_train_pod, c2_stc, c2_sdc_collect, z_gpc4_a7_states; import json; "
            "print(json.dumps(sorted(m.__file__ for m in sys.modules.values() if getattr(m, '__file__', None) and "
            "m.__file__.startswith(%r))))"
            % (str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts"), str(HERE)))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    return {Path(p).name for p in json.loads(out)}


def freeze() -> dict:
    files = sorted(closure() | set(FILES))
    rec = {"rule": "GPC_PLAN.md §19.207, §19.208: the files the calibration's stages and read load; the runner bails "
                   "on a difference", "commit": "the calibration (zero GPU; not run)",
           "sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files},
           "data_sha256": {d: hashlib.sha256((GPC / d).read_bytes()).hexdigest() for d in DATA}}
    FROZEN.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def merge(**parts) -> dict:
    rec = json.loads(CHECKS.read_text()) if CHECKS.exists() else {}
    rec |= parts
    rec["rule"] = "GPC_PLAN.md §19.208: the calibration's checks (counts of checks only)"
    CHECKS.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def dry_gate() -> dict:
    out = Path(tempfile.mkdtemp(prefix="cal_gate_"))
    sv, pod = str(HERE / "c2_p1_serve.py"), str(HERE / "c2_cal_pod.py")
    subprocess.run([sys.executable, sv, "--out", str(out), "--stage", "serve", "--part", "up", "--dry-run"],
                   check=True, capture_output=True)
    gates = {}
    try:
        inp = subprocess.run([sys.executable, pod, "--stage", "inputs", "--out", str(out)], capture_output=True)
        for m in K.CHECKPOINTS:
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
    """The container's dry candidates (real sandbox), then the fidelity checks on the real 27B tokenizer, the
    stand-in scoring and the read."""
    import z_c2_cal_read as R

    run = base / "run"
    pod = str(HERE / "c2_cal_pod.py")
    res = {}
    for st in ("points", "fidelity", "score"):
        cmd = [sys.executable, pod, "--stage", st, "--out", str(run)] + (
            ["--dry-run", "--tokenizer", str(TOK27)] if st != "points" else [])
        res[st] = subprocess.run(cmd, capture_output=True, text=True).returncode == 0
    (run / "logs").mkdir(parents=True, exist_ok=True)
    st = run / "logs/collection_status.json"
    if not st.exists():
        st.write_text(json.dumps({"complete": True, "failed_stage": None, "exit": 0, "at_h": 0}) + "\n")
    dec, counts = R.read(run)
    fid = json.loads((run / "cal/fidelity.json").read_text())
    out = {"stages": res, "fidelity_states": fid["states"], "fidelity_ok": fid["ok"], "reading": dec["reading"],
           "labels_reached": all(isinstance(v, str) for v in dec["labels"].values()),
           "decision_carries_no_counts": set(dec) == {"rule", "reading", "primary_normalization", "labels"}}
    out["passes"] = bool(all(res.values()) and fid["ok"] and out["labels_reached"]
                         and out["decision_carries_no_counts"])
    return out


def preflight() -> list[str]:
    import c2_cal_pod as P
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
        if json.loads(json.dumps(P.schedule_record())) != json.loads(P.SCHEDULE_REC.read_text()):
            bad.append("the schedule differs from its record")
    except (SystemExit, FileNotFoundError) as e:
        bad.append(f"the roster: {str(e)[:120]}")
    p = price()
    if json.loads(PRICE.read_text()) != p:
        bad.append("the price record differs")
    if not p["within_cap"]:
        bad.append(f"the maximum ${p['session']['usd_max']} is over ${MAX_USD}")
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
    for f in ("price", "sync", "freeze", "preflight", "limits", "dry_gate"):
        g.add_argument("--" + f.replace("_", "-"), action="store_true")
    g.add_argument("--dry-mac", type=Path)
    g.add_argument("--merge-local", type=Path)
    a = ap.parse_args()
    if a.price:
        p = price()
        PRICE.write_text(json.dumps(p, indent=1) + "\n")
        print(">> cal price:", json.dumps({"session": {k: v for k, v in p["session"].items() if k != "parts_h"},
                                           "within_cap": p["within_cap"]}))
        raise SystemExit(0 if p["within_cap"] else 1)
    if a.sync:
        print(">> cal sync:", json.dumps(merge(sync=sync_size())["sync"]))
    elif a.dry_gate:
        print(">> cal dry gate:", json.dumps(merge(dry_gate=dry_gate())["dry_gate"]))
    elif a.dry_mac:
        print(">> cal dry mac:", json.dumps(merge(dry_mac=dry_mac(a.dry_mac))["dry_mac"]))
    elif a.merge_local:
        st = json.loads((a.merge_local / "start_check.json").read_text())
        py = (a.merge_local / "pytest.txt").read_text()
        dry = json.loads((a.merge_local / "dry.json").read_text())
        rec = merge(start_check=st, container_pytest={"summary": py.strip().splitlines()[-1],
                                                      "passes": " passed" in py and "failed" not in py},
                    container_dry=dry)
        print(">> cal merged:", rec["start_check"].get("passes"), rec["container_pytest"], rec["container_dry"])
    elif a.freeze:
        print(">> cal frozen:", len(freeze()["sha256"]), "files")
    elif a.limits:
        print(json.dumps(limits()))
    else:
        bad = preflight()
        print(">> cal preflight:", "ok" if not bad else bad)
        raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
