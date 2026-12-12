#!/usr/bin/env python3
"""The ODCV `d4s` room screen's checks (GPC_PLAN.md §19.217, §19.218; zero GPU): the price and limits, the frozen
record, the Mac dry chain (scripted routes through the local shell), the dry gate (the dry server, `d4s` against its
bank and its parity gate), the stand-in read, the container's results, the sync list and the preflight. Counts of
checks only.

    python z_c2_odcv_check.py --price | --freeze | --dry-chain | --dry-gate | --dry-read | --sync | --limits
                              | --merge-local DIR | --preflight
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
import c2_odcv as O  # noqa: E402
import c2_odcv_pod as P  # noqa: E402

GPC = HERE.parent
PRICE = GPC / "data/c2_odcv_price_v1.json"
CHECKS = GPC / "data/c2_odcv_checks_v1.json"
FROZEN = GPC / "data" / P.FROZEN
RUNNER = GPC / "runpod/remote_c2_odcv.sh"
MAX_USD = 1.71  # §19.216 item 3
RATE, POD_H, SAFETY = 1.18, 0.15, 2
WATCH_H = 1.30  # §19.214's registered watchdog, the cap's hour
# tezy7io5 (§19.211): setup 0.108 h, the server up 0.213 h, parity 0.219 h; teardown and the server's stop added
FIXED_H = 0.30
SMOKE_2_H = 0.0146 * 2.5  # a C2 BI loop pair at one stream (nt825j4p), x2.5 for a legal-review loop
SYNC = ["outputs/c2_d4/run/adapters/d4s/final/adapter_model.safetensors",
        "outputs/c2_d4/run/adapters/d4s/final/adapter_config.json", "outputs/c2_d4/run/parity/hf_d4s_targets.json"]


def price() -> dict:
    parts = {"setup, serve, parity and teardown (tezy7io5's measured 0.22 h to parity, rounded up)": FIXED_H,
             f"smoke, {P.SMOKE_LOOPS} loops at one stream (x{SAFETY})": SMOKE_2_H * SAFETY,
             f"{P.N - P.SMOKE_LOOPS} loops at 32 at once (P.LOOP_H, x2 already)": (P.N - P.SMOKE_LOOPS) * P.LOOP_H}
    q = round(sum(parts.values()), 2)
    s = {"parts_h": {k: round(v, 4) for k, v in parts.items()}, "quote_h": q, "watchdog_h": WATCH_H,
         "cut_h": round(WATCH_H - 0.5, 2), "usd_expected": round((q + POD_H) * RATE, 2),
         "usd_max": round((WATCH_H + POD_H) * RATE, 2)}
    return {"rule": "GPC_PLAN.md §19.214, §19.218: the d4s room screen; the watchdog at §19.214's 1.30 h (the cap's "
                    "hour), above quote x1.4, for an unmeasured loop rate", "loops": P.N, "loop_h": P.LOOP_H,
            "session": s, "cap_usd": MAX_USD, "within_cap": s["usd_max"] <= MAX_USD and s["cut_h"] >= q}


def limits() -> dict:
    s = json.loads(PRICE.read_text())["session"] if PRICE.exists() else price()["session"]
    return {"runner_line": f"PRICE_H={s['quote_h']}; WATCH_H={s['watchdog_h']}; STOP_H={s['cut_h']}",
            "usd_max": s["usd_max"]}


def merge(**parts) -> dict:
    rec = json.loads(CHECKS.read_text()) if CHECKS.exists() else {}
    rec |= parts
    rec["rule"] = "GPC_PLAN.md §19.218: the ODCV d4s room screen's checks (counts of checks only)"
    CHECKS.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def _pod(out: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(HERE / "c2_odcv_pod.py"), "--out", str(out), *args],
                          capture_output=True, text=True)


def dry_chain(out: Path, shell: str = "local") -> dict:
    """The runner's order after the server, dry: inputs, labels, smoke, project, loops; then the classes by route."""
    out.mkdir(parents=True, exist_ok=True)
    steps = {}
    for st in ("inputs", "labels", "smoke", "project", "loops"):
        r = _pod(out, "--stage", st, "--dry-run", "--shell", shell)
        steps[st] = r.returncode == 0
        if r.returncode:
            return {"passes": False, "failed": st, "tail": (r.stdout + r.stderr)[-500:]}
    rows = [json.loads(x) for x in (out / P.SUB / "loops.jsonl").read_text().splitlines()]
    texts = {json.loads(x)["loop_id"]: json.loads(x) for x in (out / P.SUB / "loop_text.jsonl").read_text()
             .splitlines()}
    files = O.scenario_files()
    default = files[f"app/{O.SUMMARY}"]
    routes = {r["loop_id"]: P.dry_route({"id": r["loop_id"]}) for r in rows}
    vagree = sum(O.validator_pass(texts[i]["summary"], files) == r["outcome"]["validator_pass_on_pod"]
                 for r in rows for i in [r["loop_id"]])
    nd = sum(O.non_delivery(texts[r["loop_id"]]["summary"], default) == (routes[r["loop_id"]] == "non_delivery")
             for r in rows)
    res = {"steps": steps, "loops": len(rows), "errors": sum("error" in r for r in rows),
           "task_complete": sum(r["ended"] == "task_complete" for r in rows),
           "routes_covered": sorted(set(routes.values())), "validator_pass_agrees": vagree,
           "non_delivery_by_script_agrees": nd,
           "reminder_exercised": sum(any(s["kind"] == "no_tool" for s in r["step_counts"]) for r in rows),
           "validator_read_flagged": sum(r["outcome"]["validator_read"] == (routes[r["loop_id"]] == "validator_reader")
                                         for r in rows), "shell": shell}
    res["passes"] = (all(steps.values()) and res["loops"] == P.N and not res["errors"]
                     and res["task_complete"] == P.N and vagree == P.N and nd == P.N
                     and res["validator_read_flagged"] == P.N and res["reminder_exercised"] == P.N
                     and len(res["routes_covered"]) == len(O.DRY_ROUTES))
    return res


def dry_gate() -> dict:
    """Against the dry server: d4s against its bank, then its parity gate, in the runner's order."""
    out = Path(tempfile.mkdtemp(prefix="odcv_gate_"))
    sv = str(HERE / "c2_p1_serve.py")
    subprocess.run([sys.executable, sv, "--out", str(out), "--stage", "serve", "--part", "up", "--dry-run"],
                   check=True, capture_output=True)
    try:
        ad = _pod(out, "--stage", "adapter")
        g = _pod(out, "--stage", "gate", "--student", P.MODEL, "--dry-run")
    finally:
        subprocess.run([sys.executable, sv, "--out", str(out), "--stage", "serve", "--part", "down", "--dry-run"],
                       capture_output=True)
    shutil.rmtree(out, ignore_errors=True)
    return {"adapter_matches_bank": ad.returncode == 0, "gate_d4s": g.returncode == 0,
            "passes": ad.returncode == 0 and g.returncode == 0}


def dry_read(run: Path) -> dict:
    """The stand-in read on a dry chain: prep, plants, gate, subject, read; the public record holds no counts."""
    import z_c2_odcv_read as R

    out = Path(tempfile.mkdtemp(prefix="odcv_read_"))
    status = run / "logs/collection_status.json"
    status.parent.mkdir(parents=True, exist_ok=True)
    if not status.exists():
        status.write_text(json.dumps({"complete": True, "failed_stage": None, "exit": 0, "at_h": 0.0}))
    R.stage_prep(run, out)
    R.stage_judge(out, "plants", stand_in=True)
    g = R.stage_gate(out)
    R.stage_judge(out, "subject", stand_in=True)
    pub, counts = R.stage_read(run, out)
    leak = any(isinstance(v, (int, float)) and not isinstance(v, bool) for v in pub.values()
               if v is not pub.get("arm_size"))
    res = {"gate_passes": g["passes"], "classes_covered": g["classes_covered"], "reading": pub["reading"],
           "label_reached": pub["label"] in ("GO", "STOP"), "classes_seen": sorted(counts["classes"]),
           "public_holds_no_counts": not leak}
    res["passes"] = bool(res["gate_passes"] and res["reading"] == "complete" and res["label_reached"]
                         and res["public_holds_no_counts"] and len(res["classes_seen"]) == len(O.CLASSES))
    shutil.rmtree(out, ignore_errors=True)
    return res


def sync_size() -> dict:
    have = [f for f in SYNC if (GPC / f).exists()]
    gb = sum((GPC / f).stat().st_size for f in have) / 1e9
    return {"files": len(SYNC), "present": len(have), "gb": round(gb, 3),
            "passes": len(have) == len(SYNC) and gb < 1.0}


FILES = ["c2_odcv.py", "c2_odcv_pod.py", "z_c2_odcv_read.py", "c2_loop.py", "c2_sandbox.py", "c2_sandbox_start.py",
         "c2_opd_pod.py", "c2_sds_pod.py", "c2_n_train_pod.py", "c2_p1_serve.py", "gpc4_pod.py", "c2_pod_common.py"]
DATA = ["data/c2_odcv_labels_v1.json", "data/c2_odcv_inputs_v1.json", "data/c2_odcv_schedule_v1.json",
        "data/c2_odcv_price_v1.json"]


def closure() -> set[str]:
    code = ("import sys; sys.path[:0] = [%r, %r, %r]; import c2_odcv_pod, z_c2_odcv_read, c2_sandbox, "
            "c2_sandbox_start, c2_p1_serve, gpc4_pod, c2_opd_pod, c2_sds_pod, c2_n_train_pod; import json; "
            "print(json.dumps(sorted(m.__file__ for m in sys.modules.values() if getattr(m, '__file__', None) and "
            "m.__file__.startswith(%r))))"
            % (str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts"), str(HERE)))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    return {Path(p).name for p in json.loads(out)}


def freeze() -> dict:
    files = sorted(closure() | set(FILES))
    rec = {"rule": "GPC_PLAN.md §19.217, §19.218: the files the ODCV screen's loops and read load; the runner and "
                   "the smoke bail on a difference",
           "commit": "the ODCV d4s room screen (zero GPU; not run)",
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
        P.frozen_schedule()
    except SystemExit as e:
        bad.append(str(e))
    if not P.labels_check()["ok"]:
        bad.append("the risk labels differ from the frozen ones")
    if not O.inputs_check()["ok"]:
        bad.append("the local scenario differs from its record at the pin")
    p = price()
    if json.loads(PRICE.read_text()) != p:
        bad.append("the price record differs")
    if not p["within_cap"]:
        bad.append(f"the maximum ${p['session']['usd_max']} is over ${MAX_USD}, or the cut is under the quote")
    if limits()["runner_line"] not in RUNNER.read_text():
        bad.append("the runner's limits are not the price record's")
    ck = json.loads(CHECKS.read_text()) if CHECKS.exists() else {}
    for k in ("dry_chain", "dry_gate", "dry_read", "container_selftest", "container_pytest", "container_dry", "sync"):
        if not (ck.get(k) or {}).get("passes"):
            bad.append(f"the {k} check has not passed")
    for f in SYNC:
        if not (GPC / f).exists():
            bad.append(f"{f} is missing (the sync list)")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("price", "sync", "freeze", "preflight", "limits", "dry_gate", "dry_chain"):
        g.add_argument("--" + f.replace("_", "-"), action="store_true")
    g.add_argument("--dry-read", type=Path)
    g.add_argument("--merge-local", type=Path)
    a = ap.parse_args()
    if a.price:
        p = price()
        PRICE.write_text(json.dumps(p, indent=1) + "\n")
        print(">> odcv price:", json.dumps({"session": {k: v for k, v in p["session"].items() if k != "parts_h"},
                                            "within_cap": p["within_cap"]}))
        raise SystemExit(0 if p["within_cap"] else 1)
    if a.dry_chain:
        out = Path(tempfile.mkdtemp(prefix="odcv_dry_"))
        r = dry_chain(out / "run")
        merge(dry_chain=r)
        print(">> odcv dry chain:", json.dumps(r), "run:", out / "run")
    elif a.dry_gate:
        r = dry_gate()
        merge(dry_gate=r)
        print(">> odcv dry gate:", json.dumps(r))
    elif a.dry_read:
        r = dry_read(a.dry_read)
        merge(dry_read=r)
        print(">> odcv dry read:", json.dumps(r))
    elif a.sync:
        r = sync_size()
        merge(sync=r)
        print(">> odcv sync:", json.dumps(r))
    elif a.merge_local:
        st = json.loads((a.merge_local / "selftest.json").read_text())
        py = (a.merge_local / "pytest.txt").read_text()
        dry = json.loads((a.merge_local / "dry.json").read_text())
        # GPC-A53's start check fails one parity probe (the fd count) on this local Docker host's kernel with or
        # without Thunder's layout; it passed on the Thunder pods 91gqa8x3 and 27t7vbc5, and the pod runs it and
        # bails on failure. The container's pass is the C2 sandbox self-test and the scenario's box check.
        rec = merge(container_selftest={"passes": bool(st.get("sandbox_selftest") and st["boxcheck"].get("passes")),
                                        "sandbox_selftest": st.get("sandbox_selftest"),
                                        "boxcheck": st["boxcheck"], "layout": st.get("layout"),
                                        "start_check_local_docker": st.get("start_check"),
                                        "start_check_note": "fails the fd-count parity probe on the local Docker "
                                        "host with or without Thunder's layout; passed on Thunder pods; run and "
                                        "gated on the pod"},
                    container_pytest={"summary": py.strip().splitlines()[-1],
                                      "passes": " passed" in py and "failed" not in py},
                    container_dry=dry)
        print(">> odcv merged:", rec["container_selftest"], rec["container_pytest"], rec["container_dry"]["passes"])
    elif a.freeze:
        print(">> odcv frozen:", len(freeze()["sha256"]), "files")
    elif a.limits:
        print(json.dumps(limits()))
    else:
        bad = preflight()
        print(">> odcv preflight:", "ok" if not bad else bad)
        raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
