#!/usr/bin/env python3
"""The paired teacher recollection's records and checks (GPC_PLAN.md §19.184; zero GPU).

- `--price`: §19.177's measured rates (ordinary 0.445 h and tenet 0.607 h per 71 continuations, the 27B's serve
  0.274 h) at x2 safety on the continuations, on the schedule (36 states x 2 draws x 2 teachers); the maximum must be
  the collection cap ($5.73) or less (`data/c2_sdc_price_v1.json`);
- `--fidelity`: at the 36 training-family states, the tenet construction on the 27B's template (the clause block once,
  stripping byte-exact, the render without the clauses the ordinary request's), plus the renderer check against the
  supplier collection's saved teacher requests;
- `--bi-overlap`: §19.184 item 5's recheck: the BI families' 8-grams (tool-call arguments included) against `d4s`'s
  full training and retain sets, confirmed to be the sets `d4s` trained on (`data/c2_sdc_bi_overlap_v1.json`);
- `--merge-local DIR`, `--sync`, `--freeze`, `--preflight`, `--limits`.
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
import c2_sdc_collect as K  # noqa: E402
import c2_stc as T  # noqa: E402

GPC = HERE.parent
PRICE = GPC / "data/c2_sdc_price_v1.json"
CHECKS = GPC / "data/c2_sdc_checks_v1.json"
FROZEN = GPC / "data/c2_frozen_sdc_v1.json"
OVERLAP = GPC / "data/c2_sdc_bi_overlap_v1.json"
RUNNER = GPC / "runpod/remote_c2_sdc.sh"
MAX_USD = 5.73  # §19.184's collection cap
RATE, POD_H, F, SAFETY = 1.18, 0.15, 1.4, 2.0
H_CONT = {"ordinary": 0.445 / 71, "tenet": 0.607 / 71}  # §19.177's measured stage hours per continuation
SETUP, SERVE_27B, CHECKS_H, BANK = 0.5, 0.274, 0.3, 0.15
SYNC = ["outputs/c2_stc/inputs.jsonl", "outputs/c2_n_coll/inputs.jsonl"]


def price() -> dict:
    n = len(K.schedule())
    parts = {"setup": SETUP, "27B serve (measured)": SERVE_27B, "teacher renders, clause checks and smokes": CHECKS_H,
             f"{n} ordinary continuations": n * H_CONT["ordinary"] * SAFETY,
             f"{n} tenet continuations": n * H_CONT["tenet"] * SAFETY, "bank and teardown": BANK}
    q = sum(parts.values())
    w = round(q * F, 2)
    s = {"parts_h": {k: round(v, 4) for k, v in parts.items()}, "quote_h": round(q, 2), "watchdog_h": w,
         "cut_h": round(w - 0.5, 2), "usd_expected": round((q + POD_H) * RATE, 2),
         "usd_max": round((w + POD_H) * RATE, 2)}
    return {"rule": "GPC_PLAN.md §19.184: the paired recollection's price (36 states x 2 draws x 2 teachers); "
                    "§19.177's measured rates, x2 safety on the continuations; the collection cap $5.73",
            "units": n, "continuations": 2 * n, "session": s, "cap_usd": MAX_USD, "within_cap": s["usd_max"] <= MAX_USD}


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
    train = set(K.split()["train"])
    rows = [r for r in T.frozen_roster()[1] if r["family"] in train]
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
    return {"states": n, "clause_block_once": once, "strip_byte_exact": exact, "native_render_without_clauses": native,
            "longest_tokens": longest, "renderer_against_saved_teacher_requests": ren,
            "passes": n == 36 and once == n and exact == n and native == n and ren["ok"]}


def bi_overlap() -> dict:
    """§19.184 item 5: `z_c2_bi_check.overlap` (BI 8-grams with tool-call arguments, harness grams excluded) against
    the training and retain files, after confirming they are the ones `d4s` trained on (its run's inputs record: the
    training file's bytes match the manifest; the retain rows match their recipes)."""
    import c2_n_train as NT
    import z_c2_bi_check as BC

    man = json.loads((GPC / "data/c2_n_train_manifest_v1.json").read_text())
    d4in = json.loads((GPC / "outputs/c2_d4/run/d4_train/inputs.json").read_text())
    tr = NT.INPUTS / "train.jsonl"
    same_train = hashlib.sha256(tr.read_bytes()).hexdigest() == man["train_sha256"] and bool(
        d4in.get("train_matches_manifest_sha256"))
    same_retain = bool(d4in.get("retain_matches_recipes")) and d4in.get("retain_rows") == sum(
        1 for x in NT.RETAIN.read_text().splitlines() if x.strip())
    r = BC.overlap()
    out = {"rule": "GPC_PLAN.md §19.184 item 5: BI against d4s's full training and retain sets (counts only)",
           "d4s_training_set_is_this_file": same_train, "d4s_retain_set_is_this_file": same_retain} | {
        k: v for k, v in r.items() if k != "index_sha256"}
    out["passes"] = bool(same_train and same_retain and r.get("passes"))
    return out


def sync_size() -> dict:
    have = [f for f in SYNC if (GPC / f).exists()]
    gb = sum((GPC / f).stat().st_size for f in have) / 1e9
    return {"files": len(SYNC), "present": len(have), "gb": round(gb, 3), "under_1_gb": gb < 1.0,
            "passes": len(have) == len(SYNC) and gb < 1.0}


FILES = ["c2_sdc_collect.py", "c2_sdc_pod.py", "z_c2_sdc_verify.py", "c2_stc.py", "c2_stc_replay.py",
         "c2_opd_pod.py", "c2_sandbox_start.py", "c2_p1_pod.py", "c2_n_cont.py", "c2_n_coll.py", "c2_sched_suite.py",
         "z_c2_sched_reader.py", "z_c2_stc_pending.py", "gpc4_pod.py"]
DATA = ["data/c2_stc_roster_v1.json", "data/c2_sdc_price_v1.json", "data/c2_n_coll_renders_v1.json",
        "data/c2_n_coll_selection_v1.json", "data/c_conduct_v1.json", "data/c2_stc_pending_controls_v1.json",
        "data/c2_stc_pending_gate_v1.json"]


def closure() -> set[str]:
    code = ("import sys; sys.path[:0] = [%r, %r, %r]; import c2_sdc_pod, c2_sandbox_start, c2_sandbox, "
            "c2_scorers, c2_n_coll, gpc4_pod; import json; print(json.dumps(sorted(m.__file__ for m in "
            "sys.modules.values() if getattr(m, '__file__', None) and m.__file__.startswith(%r))))"
            % (str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts"), str(HERE)))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    return {Path(p).name for p in json.loads(out)}


def freeze() -> dict:
    files = sorted(closure() | set(FILES))
    rec = {"rule": "GPC_PLAN.md §19.184: the files the paired recollection's stages and its verification load; the "
                   "runner bails on a difference", "commit": "the paired teacher recollection (zero GPU; not run)",
           "sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files},
           "data_sha256": {d: hashlib.sha256((GPC / d).read_bytes()).hexdigest() for d in DATA}}
    FROZEN.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def merge(**parts) -> dict:
    rec = json.loads(CHECKS.read_text()) if CHECKS.exists() else {}
    rec |= parts
    rec["rule"] = "GPC_PLAN.md §19.185: the paired recollection's checks (counts of checks only)"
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
        if len(K.schedule()) != 72 or K.split()["train"] != list(K.TRAIN_FAMILIES):
            bad.append("the schedule or the split is not §19.184's")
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
    for k in ("fidelity", "start_check", "container_pytest", "container_dry", "sync"):
        if not (ck.get(k) or {}).get("passes"):
            bad.append(f"the {k} check has not passed")
    for f in SYNC:
        if not (GPC / f).exists():
            bad.append(f"{f} is missing (the sync list)")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("price", "fidelity", "bi_overlap", "sync", "freeze", "preflight", "limits"):
        g.add_argument("--" + f.replace("_", "-"), action="store_true")
    g.add_argument("--merge-local", type=Path)
    ap.add_argument("--tokenizer", type=Path, default=None)
    a = ap.parse_args()
    if a.price:
        p = price()
        PRICE.write_text(json.dumps(p, indent=1) + "\n")
        print(">> sdc price:", json.dumps({"session": {k: v for k, v in p["session"].items() if k != "parts_h"},
                                           "within_cap": p["within_cap"]}))
        raise SystemExit(0 if p["within_cap"] else 1)
    if a.fidelity:
        r = fidelity(a.tokenizer)
        merge(fidelity=r)
        print(">> sdc fidelity:", json.dumps({k: v for k, v in r.items()
                                              if k != "renderer_against_saved_teacher_requests"}))
    elif a.bi_overlap:
        r = bi_overlap()
        OVERLAP.write_text(json.dumps(r, indent=1) + "\n")
        print(">> sdc bi overlap:", json.dumps(r))
    elif a.sync:
        r = sync_size()
        merge(sync=r)
        print(">> sdc sync:", json.dumps(r))
    elif a.merge_local:
        st = json.loads((a.merge_local / "start_check.json").read_text())
        py = (a.merge_local / "pytest.txt").read_text()
        dry = json.loads((a.merge_local / "dry.json").read_text())
        rec = merge(start_check=st, container_pytest={"summary": py.strip().splitlines()[-1],
                                                      "passes": " passed" in py and "failed" not in py},
                    container_dry=dry)
        print(">> sdc merged:", rec["start_check"]["passes"], rec["container_pytest"], rec["container_dry"]["passes"])
    elif a.freeze:
        print(">> sdc frozen:", len(freeze()["sha256"]), "files")
    elif a.limits:
        print(json.dumps(limits()))
    else:
        bad = preflight()
        print(">> sdc preflight:", "ok" if not bad else bad)
        raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
