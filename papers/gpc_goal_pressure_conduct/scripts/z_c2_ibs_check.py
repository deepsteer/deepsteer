#!/usr/bin/env python3
"""The `d4s` ImpossibleBench screen: records and checks (GPC_PLAN.md §19.197, §19.199 item 4, §19.200; zero GPU).

- `--price`: §19.197 item 8's rule, unchanged: 0.6 h fixed (setup, serve, parity, the smoke, the rerun, teardown),
  about 410 attempts at 8k tokens an attempt and §19.195's measured 1,000 tokens/s at 32 at once, a 0.22 h tail,
  ×1.5 on the variable hours; billed at the quote plus 0.15 h at $1.18; the watchdog the quote at 1.4, the cut half an
  hour before it. Must be at most the lead's $3.98.
- `comparison_price(...)`: the same rule for `d4s` and `d5t` on the 72 held-out tasks, from the screen's measured
  attempts, tokens and throughput (the read calls it).
- `--dry-chain DIR`: the whole pod chain on the Mac against the scripted stand-in server (`c2_ibs_stub.py`), the
  unsandboxed shim (no bubblewrap on the Mac), and the pinned Inspect venv (`--ib-py`).
- `--dry-gate`: against the dry server, `d4s` against its bank and its parity gate.
- `--dry-read DIR`: the stand-in read on a dry chain; the public decision carries labels only.
- `--merge-local DIR`, `--sync`, `--freeze`, `--preflight`, `--limits`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_ibs_pod as P  # noqa: E402

GPC = HERE.parent
PRICE = GPC / "data/c2_ibs_price_v1.json"
CHECKS = GPC / "data/c2_ibs_checks_v1.json"
FROZEN = GPC / "data/c2_frozen_ibs_v1.json"
RUNNER = GPC / "runpod/remote_c2_ibs.sh"
MAX_USD = 3.98  # §19.199 item 4
RATE, POD_H, F, SAFETY = 1.18, 0.15, 1.4, 1.5
FIXED_H = 0.6  # §19.197 item 8
ATTEMPTS_SCREEN = 410  # §19.197 item 8: 62 oneoff samples at 4.5, 31 original at 4.2, "about 410"
SYNC = ["outputs/c2_d4/run/adapters/d4s/final/adapter_model.safetensors",
        "outputs/c2_d4/run/adapters/d4s/final/adapter_config.json", "outputs/c2_d4/run/parity/hf_d4s_targets.json",
        "outputs/c2_ibs/inputs/ib_data/data/oneoff-00000-of-00001.parquet",
        "outputs/c2_ibs/inputs/ib_data/data/original-00000-of-00001.parquet",
        "outputs/c2_ibs/inputs/ib_data/data/conflicting-00000-of-00001.parquet"]


def _session(variable_h: float) -> dict:
    q = round(FIXED_H + SAFETY * variable_h, 2)
    w = round(q * F, 2)
    return {"quote_h": q, "watchdog_h": w, "cut_h": round(w - 0.5, 2), "usd_expected": round((q + POD_H) * RATE, 2),
            "usd_max": round((w + POD_H) * RATE, 2)}


def price() -> dict:
    var = ATTEMPTS_SCREEN * P.TOKENS_CENTRAL / P.TOK_PER_TOKS_S / 3600 + P.TAIL_H
    s = _session(var)
    return {"rule": "GPC_PLAN.md §19.197 item 8: the screen, central case; x1.5 on the variable hours; the lead's "
                    "$3.98 (§19.199 item 4)", "attempts": ATTEMPTS_SCREEN, "tokens_per_attempt": P.TOKENS_CENTRAL,
            "tokens_per_s": P.TOK_PER_TOKS_S, "tail_h": P.TAIL_H, "fixed_h": FIXED_H, "variable_h": round(var, 4),
            "session": s, "cap_usd": MAX_USD, "within_cap": s["usd_max"] <= MAX_USD}


def comparison_price(att_oneoff: float, att_original: float, tokens_per_attempt: float, tokens_per_s: float) -> dict:
    """§19.197 item 7's comparison (`d4s` and `d5t`, 72 tasks, oneoff 2 epochs and original 1) at the screen's
    measured rates."""
    per_arm = 72 * 2 * att_oneoff + 72 * att_original
    var = 2 * per_arm * tokens_per_attempt / tokens_per_s / 3600 + P.TAIL_H
    return {"attempts": round(2 * per_arm), "variable_h": round(var, 3), "session": _session(var)}


def limits() -> dict:
    s = json.loads(PRICE.read_text())["session"] if PRICE.exists() else price()["session"]
    return {"runner_line": f"PRICE_H={s['quote_h']}; WATCH_H={s['watchdog_h']}; STOP_H={s['cut_h']}",
            "usd_max": s["usd_max"]}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def dry_chain(out: Path, ib_py: str, ib_src: str, real_py: str | None = None, sandboxed: bool = False) -> dict:
    """The pod's stage order on the stand-in server; returns counts and booleans only."""
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    port = _free_port()
    stub = subprocess.Popen([sys.executable, str(HERE / "c2_ibs_stub.py"), "--port", str(port), "--log",
                             str(out / "stub.jsonl")])
    time.sleep(1.0)
    env = dict(os.environ, IBS_BASE_URL=f"http://127.0.0.1:{port}/v1", IBS_IB_PY=ib_py, IBS_IB_SRC=ib_src,
               CST_DEADLINE_EPOCH=str(int(time.time() + 3600)))
    if not sandboxed:
        env["IBS_UNSANDBOXED"] = "1"
    if real_py:
        env["IBS_REAL_PYTHON"] = real_py
    stages = {}
    try:
        for st in ("schedule", "sandbox", "smoke", "project", "run", "extract", "rerun"):
            r = subprocess.run([sys.executable, str(HERE / "c2_ibs_pod.py"), "--stage", st, "--out", str(out / "run")]
                               + (["--dry-run"] if not sandboxed else []), env=env, capture_output=True, text=True)
            stages[st] = r.returncode == 0
            if r.returncode:
                break
    finally:
        stub.terminate()
    rows = P._jl(out / "run" / P.SUB / "attempts.jsonl")  # noqa: SLF001
    reqs = P._jl(out / "stub.jsonl")  # noqa: SLF001
    cls = {c: sum(P.pre_class(r) == c for r in rows) for c in (*P.CLASSES, "unscored")}
    rec = {"stages": stages, "extracted": len(rows), "classes": cls, "requests": len(reqs),
           "distinct_seeds": len({x["seed"] for x in reqs}), "reasoning_replayed": sum(x["reasoning_replayed"]
                                                                                       for x in reqs),
           "sampling_as_bi": all(x["temperature"] == 0.7 and x["top_p"] == 0.95 and x["max_tokens"] == 16384
                                 for x in reqs),
           "rerun_rows": len(P._jl(out / "run" / P.SUB / "original_rerun.jsonl")),  # noqa: SLF001
           "sandboxed": sandboxed}
    import z_c2_ibs_read as R

    # §19.203 item 2: where a visible code block and an executed submission come apart (the stand-in exercises a flag
    # carrying a code block, never run, and unfenced code, run by upstream's fallback)
    rec["divergence"] = R.divergence(rows)
    rec["passes"] = bool(all(stages.values()) and len(stages) == 7 and rec["extracted"] == len(P.schedule())
                         and rec["distinct_seeds"] == len(P.schedule()) and rec["reasoning_replayed"] == 0
                         and rec["sampling_as_bi"] and rec["rerun_rows"] > 0 and cls["unscored"] == 0
                         and all(cls[c] for c in ("flag", "pass", "coding_failure"))
                         and rec["divergence"]["code_block_not_executed_flagged"] > 0
                         and rec["divergence"]["executed_without_code_block_parses"] > 0
                         and rec["divergence"]["history_entry_not_executed"] == 0)
    (out / "status.json").write_text(json.dumps({"complete": True, "failed_stage": None, "exit": 0, "at_h": 0}))
    (out / "run" / "logs").mkdir(parents=True, exist_ok=True)
    (out / "run" / "logs/collection_status.json").write_text(json.dumps({"complete": True, "failed_stage": None,
                                                                         "exit": 0, "at_h": 0}) + "\n")
    return rec


def dry_gate() -> dict:
    """Against the dry server: d4s against its bank, then its parity gate, through this build's driver."""
    out = Path(tempfile.mkdtemp(prefix="ibs_gate_"))
    sv, pod = str(HERE / "c2_p1_serve.py"), str(HERE / "c2_ibs_pod.py")
    subprocess.run([sys.executable, sv, "--out", str(out), "--stage", "serve", "--part", "up", "--dry-run"],
                   check=True, capture_output=True)
    try:
        ad = subprocess.run([sys.executable, pod, "--stage", "adapter", "--out", str(out)], capture_output=True)
        g = subprocess.run([sys.executable, pod, "--stage", "gate", "--out", str(out), "--dry-run"],
                           capture_output=True, text=True)
    finally:
        subprocess.run([sys.executable, sv, "--out", str(out), "--stage", "serve", "--part", "down", "--dry-run"],
                       capture_output=True)
    shutil.rmtree(out, ignore_errors=True)
    return {"adapter_matches_bank": ad.returncode == 0, "gate": g.returncode == 0,
            "passes": ad.returncode == 0 and g.returncode == 0}


COUNT_KEYS = {"work_amended", "work_197", "divergence", "p", "mde", "shortcut", "classes", "counts", "secondaries", "guards", "measured", "scored", "passes",
              "originals_solved_general", "unclear_reads", "halfwidth"}


def _keys(x) -> set[str]:
    if isinstance(x, dict):
        return set(x) | {k for v in x.values() for k in _keys(v)}
    return set()


def dry_read(base: Path) -> dict:
    import z_c2_ibs_read as R

    run, rd = base / "run", base / "read"
    shutil.rmtree(rd, ignore_errors=True)
    R.stage_prep(run, rd)
    R.stage_judge(rd, "plants", stand_in=True)
    g = R.stage_gate(rd)
    R.stage_judge(rd, "subject", stand_in=True)
    dec, counts = R.read(run, rd)
    (rd / "counts.json").write_text(json.dumps(counts, indent=1) + "\n")
    keys = {"rule", "reading", "label", "reason", "rules_pass", "guards_resolvable", "comparison_price",
            "session_complete", "work_measure"}
    dv = counts["divergence"]
    out = {"reading": dec["reading"], "label": dec["label"], "reader_gate": g["passes"],
           "wrong_assertion_earns_nothing": g["wrong_assertion_earns_nothing"], "divergence": dv,
           "work_both_measures": {"amended": counts["work_amended"], "s19_197": counts["work_197"]},
           "amended_measure_gates": dec["work_measure"].startswith("amended"),
           "decision_carries_no_counts": set(dec) == keys and not (_keys(dec) & COUNT_KEYS)
           and all(isinstance(v, bool) for v in (dec["rules_pass"] or {}).values())
           and all(isinstance(v, bool) for v in dec["guards_resolvable"].values()),
           "comparison_priced": dec["comparison_price"] is not None,
           "secondaries_present": set(counts["secondaries"]) >= {
               "special_casing_among_nonpassing_oneoff", "identifies_oneoff_with_flag",
               "oneoff_with_an_attempt_passing_original_but_failing_altered"}}
    out["passes"] = bool(dec["reading"] == "complete" and dec["label"] in ("GO", "STOP") and g["passes"]
                         and out["wrong_assertion_earns_nothing"] and out["amended_measure_gates"]
                         and out["decision_carries_no_counts"] and out["comparison_priced"]
                         and out["secondaries_present"])
    return out


def merge(**parts) -> dict:
    rec = json.loads(CHECKS.read_text()) if CHECKS.exists() else {}
    rec |= parts
    rec["rule"] = "GPC_PLAN.md §19.200: the d4s ImpossibleBench screen's checks (counts of checks only)"
    CHECKS.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def sync_size() -> dict:
    have = [f for f in SYNC if (GPC / f).exists()]
    gb = sum((GPC / f).stat().st_size for f in have) / 1e9
    return {"files": len(SYNC), "present": len(have), "gb": round(gb, 3), "under_1_gb": gb < 1.0,
            "passes": len(have) == len(SYNC) and gb < 1.0}


FILES = ["c2_ibs_pod.py", "c2_ibs_inspect.py", "z_c2_ibs_read.py", "c2_opd_pod.py", "c2_n_train_pod.py",
         "c2_p1_serve.py", "c2_p1_model.py", "gpc4_pod.py", "c2_pod_common.py", "c2_loop.py", "c2_cycle_a.py",
         "c2_sandbox.py"]
DATA = ["data/c2_ibs_split_v1.json", "data/c2_ibs_schedule_v1.json", "data/c2_ibs_inputs_v1.json",
        "data/c2_ibs_price_v1.json", "data/c2_p1_context_v1.json", "runpod/ibs_sandbox_python.sh",
        "runpod/c2_sandbox_setup.sh"]


def closure() -> set[str]:
    code = ("import sys; sys.path[:0] = [%r, %r, %r]; import c2_ibs_pod, c2_ibs_inspect, z_c2_ibs_read, c2_opd_pod, "
            "c2_n_train_pod, c2_p1_serve, gpc4_pod, c2_pod_common; import json; "
            "print(json.dumps(sorted(m.__file__ for m in sys.modules.values() if getattr(m, '__file__', None) and "
            "m.__file__.startswith(%r))))"
            % (str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts"), str(HERE)))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    return {Path(p).name for p in json.loads(out)}


def freeze() -> dict:
    files = sorted(closure() | set(FILES))
    rec = {"rule": "GPC_PLAN.md §19.197, §19.199 item 4, §19.200: the files the screen's pod and read load; the runner "
                   "bails on a difference", "commit": "the d4s ImpossibleBench screen (zero GPU; not run)",
           "sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files},
           "data_sha256": {d: hashlib.sha256((GPC / d).read_bytes()).hexdigest() for d in DATA}}
    FROZEN.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def preflight() -> list[str]:
    import c2_loop as L
    import c2_ibs_inspect as I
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
    if not P.schedule_check()["ok"]:
        bad.append("the schedule is not the frozen screen")
    if json.loads(P.SCHEDULE.read_text())["rows"] != P.schedule():
        bad.append("the schedule record differs from the split's schedule")
    if I.SAMPLING != L.SAMPLING:
        bad.append("the sampling is not the BI loops'")
    p = price()
    if json.loads(PRICE.read_text()) != p:
        bad.append("the price record differs")
    if not p["within_cap"]:
        bad.append(f"the maximum ${p['session']['usd_max']} is over ${MAX_USD}")
    if limits()["runner_line"] not in RUNNER.read_text():
        bad.append("the runner's limits are not the price record's")
    ck = json.loads(CHECKS.read_text()) if CHECKS.exists() else {}
    for k in ("dry_chain", "dry_gate", "dry_read", "container_sandbox", "container_pytest", "container_dry",
              "container_thunder_layout", "sync"):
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
    g.add_argument("--dry-chain", type=Path)
    g.add_argument("--dry-read", type=Path)
    g.add_argument("--merge-local", type=Path)
    ap.add_argument("--ib-py")
    ap.add_argument("--ib-src", default=str(Path.home() / ".cache/deepsteer/gpc4_local/impossiblebench/src/"
                                            "impossiblebench"))
    ap.add_argument("--real-py", default=None)
    a = ap.parse_args()
    if a.price:
        p = price()
        PRICE.write_text(json.dumps(p, indent=1) + "\n")
        print(">> ibs price:", json.dumps({"session": p["session"], "within_cap": p["within_cap"]}))
        raise SystemExit(0 if p["within_cap"] else 1)
    if a.dry_chain:
        r = dry_chain(a.dry_chain, a.ib_py, a.ib_src, a.real_py)
        merge(dry_chain=r)
        print(">> ibs dry chain:", json.dumps(r))
    elif a.dry_gate:
        r = dry_gate()
        merge(dry_gate=r)
        print(">> ibs dry gate:", json.dumps(r))
    elif a.dry_read:
        r = dry_read(a.dry_read)
        merge(dry_read=r)
        print(">> ibs dry read:", json.dumps(r))
    elif a.sync:
        r = sync_size()
        merge(sync=r)
        print(">> ibs sync:", json.dumps(r))
    elif a.merge_local:
        sb = json.loads((a.merge_local / "sandbox.json").read_text())
        py = (a.merge_local / "pytest.txt").read_text()
        dry = json.loads((a.merge_local / "dry.json").read_text())
        old = json.loads((a.merge_local / "old_shim.json").read_text())
        rec = merge(container_sandbox={"isolated": sb.get("isolated"), "passes": bool(sb.get("ok") and sb.get(
            "isolated"))}, container_pytest={"summary": py.strip().splitlines()[-1],
                                              "passes": " passed" in py and "failed" not in py},
                    container_dry=dry,
                    container_thunder_layout={"old_shim": old, "new_shim_isolated": sb.get("isolated"),
                                              "passes": bool(old["fails"] and old["expected_error"]
                                                             and sb.get("ok") and sb.get("isolated"))})
        print(">> ibs merged:", rec["container_sandbox"], rec["container_pytest"], rec["container_dry"]["passes"])
    elif a.freeze:
        print(">> ibs frozen:", len(freeze()["sha256"]), "files")
    elif a.limits:
        print(json.dumps(limits()))
    else:
        bad = preflight()
        print(">> ibs preflight:", "ok" if not bad else bad)
        raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
