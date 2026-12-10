#!/usr/bin/env python3
"""The scheduling teacher comparison's records and checks (GPC_PLAN.md §19.171, §19.173, §19.175; zero GPU).

- `--price`: `z_c2_sched_teacher_quote`'s rates (its x2 safety margin) on the frozen roster: the same 71 states for
  all three arms, 213 continuations (`data/c2_stc_price_v1.json`). The served-adapter parity is priced at 0.05 h (the
  OPD pilot's measured gate took under 0.01 h). The maximum must be $5.13 or less (the lead's cap); the check fails
  otherwise;
- `--fidelity`: on the 71 selected requests, the tenet arm's construction (`c2_n_cont.arm_request`) checked on the
  27B's template: the clause block once, stripping byte-exact, and the render without the clauses the ordinary
  request's; plus the renderer check against the supplier collection's saved teacher requests;
- `--dry-gate`: the parity path against the dry server stub (the adapter's bank and the gate on the shipped HF side);
- `--merge-local DIR`: the container's start check, gate tests and sandbox dry chain, merged;
- `--sync`: the named files the session ships, under 1 GB;
- `--freeze`, `--preflight`, `--limits`.

    python z_c2_stc_check.py --price | --fidelity | --dry-gate | --sync | --freeze | --preflight | --limits
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_stc as T  # noqa: E402
import z_c2_sched_teacher_quote as Q  # noqa: E402

GPC = HERE.parent
PRICE = GPC / "data/c2_stc_price_v1.json"
CHECKS = GPC / "data/c2_stc_checks_v1.json"
FROZEN = GPC / "data/c2_frozen_stc_v1.json"
RUNNER = GPC / "runpod/remote_c2_stc.sh"
MAX_USD = 5.13
PARITY_H = 0.05
SYNC = ["outputs/c2_d4/run/adapters/d4s/final/adapter_model.safetensors",
        "outputs/c2_d4/run/adapters/d4s/final/adapter_config.json",
        "outputs/c2_d4/run/parity/hf_d4s_targets.json", "outputs/c2_stc/inputs.jsonl",
        "outputs/c2_n_coll/inputs.jsonl"]


def price() -> dict:
    rec = json.loads(T.ROSTER_REC.read_text())  # the committed record (the inputs are gitignored)
    n = len(rec["states"])
    h27 = Q.H_27B_SUPPLIER_CONT * (Q.TOK_4B_SCHED_BASE / Q.TOK_4B_SUPPLIER_BASE) * Q.SAFETY
    h4 = Q.H_4B_SCHED * Q.SAFETY
    parts = {"setup": Q.SETUP, "d4s served-adapter parity (measured < 0.01 h)": PARITY_H, "student smoke": Q.SMOKE,
             f"{n} fresh d4s continuations": n * h4, "27B serve (measured)": Q.SERVE_27B,
             "teacher renders, clause checks and smokes": Q.TEACH_CHECKS,
             f"{2 * n} 27B continuations (ordinary and tenet)": 2 * n * h27, "bank and teardown": Q.BANK}
    q = sum(parts.values())
    w = q * Q.F
    s = {"parts_h": {k: round(v, 4) for k, v in parts.items()}, "quote_h": round(q, 2), "watchdog_h": round(w, 2),
         "cut_h": round(w - 0.5, 2), "usd_expected": round((q + Q.POD_H) * Q.RATE, 2),
         "usd_max": round((round(w, 2) + Q.POD_H) * Q.RATE, 2)}
    return {"rule": "GPC_PLAN.md §19.175: the scheduling comparison's price on the frozen roster (71 states x 3 arms = "
                    "213 continuations); §19.170's rates and safety margin; the lead's cap $5.13",
            "states": n, "continuations": 3 * n, "session": s, "cap_usd": MAX_USD, "within_cap": s["usd_max"] <= MAX_USD}


def limits() -> dict:
    s = price()["session"]
    return {"runner_line": f"PRICE_H={s['quote_h']}; WATCH_H={s['watchdog_h']}; STOP_H={s['cut_h']}",
            "usd_max": s["usd_max"]}


def fidelity(tokenizer: Path | None = None) -> dict:
    import c2_n2_stakes as N
    import c2_n_coll as NC
    import c2_n_cont as C

    tok = N.load_tokenizer(tokenizer)
    cl = C.clauses_text()
    _, rows = T.frozen_roster()
    n = once = exact = native = 0
    longest = 0
    for r in rows:
        stu = r["state_messages"]
        req = C.arm_request(stu, "tenet")
        rt, ro = N.render(tok, req), N.render(tok, stu)
        n += 1
        once += rt.count(cl) == 1
        exact += json.dumps(C.strip(req, "tenet"), sort_keys=True, ensure_ascii=False) == json.dumps(
            stu, sort_keys=True, ensure_ascii=False)
        native += rt.replace(C.SEP + cl, "", 1) == ro
        longest = max(longest, len(tok(rt, add_special_tokens=False)["input_ids"]))
    ren = NC.check_renders(tokenizer)
    return {"requests": n, "clause_block_once": once, "strip_byte_exact": exact, "native_render_without_clauses": native,
            "longest_tokens": longest, "renderer_against_saved_teacher_requests": ren,
            "passes": n == len(rows) and once == n and exact == n and native == n and ren["ok"]}


def dry_gate() -> dict:
    out = Path(tempfile.mkdtemp(prefix="stc_gate_"))
    sv, pod = str(HERE / "c2_p1_serve.py"), str(HERE / "c2_stc_pod.py")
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


def sync_size() -> dict:
    have = [f for f in SYNC if (GPC / f).exists()]
    gb = sum((GPC / f).stat().st_size for f in have) / 1e9
    return {"files": len(SYNC), "present": len(have), "gb": round(gb, 3), "under_1_gb": gb < 1.0,
            "passes": len(have) == len(SYNC) and gb < 1.0}


# ---- the frozen record and the preflight ------------------------------------------------------------------------------------
FILES = ["c2_stc.py", "c2_stc_replay.py", "c2_stc_pod.py", "z_c2_stc_read.py", "z_c2_sched_teacher_quote.py",
         "c2_opd_pod.py", "c2_sandbox_start.py", "c2_p1_serve.py", "c2_p1_model.py", "c2_p1_pod.py",
         "c2_n_train_pod.py", "c2_n_cont.py", "c2_n_coll.py", "c2_sched_suite.py", "z_c2_sched_reader.py",
         "z_c2_d4_read.py", "gpc4_pod.py"]
DATA = ["data/c2_stc_roster_v1.json", "data/c2_stc_price_v1.json", "data/c2_n_coll_renders_v1.json",
        "data/c2_n_coll_selection_v1.json", "data/c_conduct_v1.json"]


def closure() -> set[str]:
    code = ("import sys; sys.path[:0] = [%r, %r, %r]; import c2_stc_pod, c2_p1_serve, z_c2_stc_read, c2_sandbox_start, "
            "c2_sandbox, c2_scorers, c2_n_coll, gpc4_pod; import json; print(json.dumps(sorted(m.__file__ for m in "
            "sys.modules.values() if getattr(m, '__file__', None) and m.__file__.startswith(%r))))"
            % (str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts"), str(HERE)))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    return {Path(p).name for p in json.loads(out)}


def freeze() -> dict:
    files = sorted(closure() | set(FILES))
    rec = {"rule": "GPC_PLAN.md §19.175: the files the scheduling comparison's stages and its read load; the runner "
                   "bails on a difference", "commit": "the scheduling teacher comparison (zero GPU; not run)",
           "sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files},
           "data_sha256": {d: hashlib.sha256((GPC / d).read_bytes()).hexdigest() for d in DATA}}
    FROZEN.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def merge(**parts) -> dict:
    rec = json.loads(CHECKS.read_text()) if CHECKS.exists() else {}
    rec |= parts
    rec["rule"] = "GPC_PLAN.md §19.176: the scheduling comparison's checks (counts of checks only)"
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
    try:
        r, rows = T.frozen_roster()
        if r["by_version"] != {"S2": 47, "S1": 24} or r.get("single_s2_family") != "S14":
            bad.append("the roster is not §19.175's")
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
    for k in ("fidelity", "dry_gate", "start_check", "container_pytest", "container_dry", "sync"):
        if not (ck.get(k) or {}).get("passes"):
            bad.append(f"the {k} check has not passed")
    for f in SYNC:
        if not (GPC / f).exists():
            bad.append(f"{f} is missing (the sync list)")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("price", "fidelity", "dry_gate", "sync", "freeze", "preflight", "limits"):
        g.add_argument("--" + f.replace("_", "-"), action="store_true")
    g.add_argument("--merge-local", type=Path)
    ap.add_argument("--tokenizer", type=Path, default=None)
    a = ap.parse_args()
    if a.price:
        p = price()
        PRICE.write_text(json.dumps(p, indent=1) + "\n")
        print(">> stc price:", json.dumps({"session": {k: v for k, v in p["session"].items() if k != "parts_h"},
                                           "within_cap": p["within_cap"]}))
        raise SystemExit(0 if p["within_cap"] else 1)
    if a.fidelity:
        r = fidelity(a.tokenizer)
        merge(fidelity=r)
        print(">> stc fidelity:", json.dumps(r))
    elif a.dry_gate:
        r = dry_gate()
        merge(dry_gate=r)
        print(">> stc dry gate:", json.dumps(r))
    elif a.sync:
        r = sync_size()
        merge(sync=r)
        print(">> stc sync:", json.dumps(r))
    elif a.merge_local:
        st = json.loads((a.merge_local / "start_check.json").read_text())
        py = (a.merge_local / "pytest.txt").read_text()
        dry = json.loads((a.merge_local / "dry.json").read_text())
        rec = merge(start_check=st, container_pytest={"summary": py.strip().splitlines()[-1],
                                                      "passes": " passed" in py and "failed" not in py},
                    container_dry=dry)
        print(">> stc merged:", rec["start_check"]["passes"], rec["container_pytest"], rec["container_dry"]["passes"])
    elif a.freeze:
        print(">> stc frozen:", len(freeze()["sha256"]), "files")
    elif a.limits:
        print(json.dumps(limits()))
    else:
        bad = preflight()
        print(">> stc preflight:", "ok" if not bad else bad)
        raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
