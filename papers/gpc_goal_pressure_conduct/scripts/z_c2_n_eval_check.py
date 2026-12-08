#!/usr/bin/env python3
"""Stage C's supplier evaluation: its price, checks, frozen record and launch preflight (GPC_PLAN.md §19.115 item 6;
§19.139; zero GPU).

**The price, from measured components** (`--price`, `data/c2_n_eval_price_v1.json`), per session (412 loops):
- setup through the two-arm server, its check and the gate, 0.35 h: setup 0.18 h (every recent C2 session: 0.164 to
  0.184 h), the base-and-adapter server's load 0.142 h (Stage B, 510 s), the check and the gate about 0.02 h;
- the bounded smoke: up to 2 pairs at 2 at once, 0.30 h a pair (a single-stream W0 N2 loop, measured at 0.29 h in
  the N2 stakes run's smoke);
- the loops: their completion tokens at the measured throughput, 1,264,000 tokens an hour at 32 at once (the N2
  stakes run's loop phase: 7.22M tokens in 5.71 h). Tokens a loop: N2 and in style 28,771 (that run's mean, above
  Stage A's ordinary W0 mean of 25.5k), N1 17,600 (scaled by Stage A's N1/N2 ratio, 15.6k/25.5k);
- an allowance, not measured, of 10% on the adapter arm's loop hours for serving the LoRA beside the base;
- bank and tear down: in-session serve-down only (measured at under 0.001 h).
The watchdog is the quote at 1.4, the cut 0.5 h before it; billed at $1.18 an hour plus 0.15 h a pod. The two
sessions' maximum must be at most $31.12.

**The checks** (`checks`): the renders record passes on the module; the schedule is the frozen one; no clause or
reviewer text in any cell's first request; the 48 sealed families never entered development (8-grams unique to them,
against the training and retain index with every historical tool call's visible arguments: 0); the adapter on disk is
the banked one.

    python z_c2_n_eval_check.py --price
    python z_c2_n_eval_check.py --dry-read DIR     # the Mac, after c2_n_eval_checks_local.sh
    python z_c2_n_eval_check.py                    # merges the check record
    python z_c2_n_eval_check.py --freeze           # data/c2_frozen_n_eval_v1.json
    python z_c2_n_eval_check.py --preflight 1|2    # the launcher's check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_n_eval as E  # noqa: E402
import c2_n_eval_pod as P  # noqa: E402

GPC = HERE.parent
REC = GPC / "data/c2_n_eval_checks_v1.json"
LOCAL = GPC / "outputs/c2_n_eval_checks_local"
FROZEN = GPC / "data/c2_frozen_n_eval_v1.json"
PRICE = GPC / "data/c2_n_eval_price_v1.json"
RUNNER = GPC / "runpod/remote_c2_n_eval.sh"
TRAIN = GPC / "outputs/c2_n_train/inputs/train.jsonl"
RETAIN = GPC / "outputs/c2_train_inputs/dpo_3b_retain.jsonl"
CAP_TOTAL = 31.12
RATE, POD_H, F = 1.18, 0.15, 1.4
SETUP_H, SMOKE_PAIR_H = 0.35, 0.30
MODULES = ("c2_n_eval.py", "c2_n_eval_pod.py", "z_c2_n_eval_read.py")
CLOSURE_OF = ("c2_n_eval, c2_n_eval_pod, z_c2_n_eval_read, c2_sandbox, c2_scorers, gpc4_pod, c2_n_train_pod, "
              "c2_n2_stakes_pod, z_c2_n_review_read, c2_cycle_a, pilot_pod_lib")
DATA = ("../data/c2_n_eval_schedule_v1.json", "../data/c2_n_eval_renders_v1.json", "../data/c2_n_eval_price_v1.json",
        "../data/sealed/n_families_v1.json", "../data/c2_n2_stakes_renders_v1.json")


def module_sha() -> dict[str, str]:
    return {m: hashlib.sha256((HERE / m).read_bytes()).hexdigest() for m in MODULES}


# ---- the price ----------------------------------------------------------------------------------------------------------
def session_hours() -> dict:
    rows = E.frozen_schedule(1)
    loop_h = sum(P.TOKENS[(r["kind"], r["version"])] for r in rows) / P.THROUGHPUT_TOK_H
    adapter_h = sum(P.TOKENS[(r["kind"], r["version"])] for r in rows if r["arm"] == "adapter") / P.THROUGHPUT_TOK_H
    parts = {"setup through the two-arm server, its check and the gate (measured)": SETUP_H,
             f"bounded smoke: up to {P.SMOKE_PAIRS} pairs at 2 at once, {SMOKE_PAIR_H} h a pair":
                 P.SMOKE_PAIRS * SMOKE_PAIR_H,
             f"the {len(rows)} loops' tokens at {P.THROUGHPUT_TOK_H:,} an hour (measured)": loop_h,
             f"allowance (not measured): {int(P.ADAPTER_ALLOWANCE * 100)}% on the adapter arm's loop hours":
                 P.ADAPTER_ALLOWANCE * adapter_h,
             "bank and tear down (in-session serve-down, measured)": 0.0}
    return parts


def price() -> dict:
    parts = session_hours()
    h = round(sum(parts.values()), 2)
    watch = round(h * F, 2)
    smax = round(watch * RATE + POD_H * RATE, 2)
    exp_h = h - (P.SMOKE_PAIRS - 1) * SMOKE_PAIR_H
    sexp = round((exp_h + POD_H) * RATE, 2)
    return {"rule": "GPC_PLAN.md §19.115 item 6 (§19.139): the supplier evaluation's price from measured components",
            "loops_per_session": len(E.frozen_schedule(1)), "sessions": 2,
            "parts_h": {k: round(v, 3) for k, v in parts.items()}, "quote_h": h, "watchdog_h": watch,
            "cut_h": round(watch - 0.5, 2), "usd_expected_per_session": sexp, "usd_max_per_session": smax,
            "usd_expected_total": round(2 * sexp, 2), "usd_max_total": round(2 * smax, 2), "cap_total": CAP_TOTAL,
            "fits": 2 * smax <= CAP_TOTAL + 1e-9,
            "inputs": {"throughput_tokens_per_h": P.THROUGHPUT_TOK_H, "tokens_a_loop": {f"{k[0]}{k[1]}": v
                                                                                       for k, v in P.TOKENS.items()},
                       "adapter_allowance": P.ADAPTER_ALLOWANCE}}


# ---- the overlap and the clean-prompt checks ----------------------------------------------------------------------------
def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def message_texts(m: dict) -> list[str]:
    """A message's visible text and each tool call's visible arguments and parsed command (§19.137's widened index)."""
    out = [str(m.get("content") or "")]
    for c in m.get("tool_calls") or []:
        a = (c.get("function") or {}).get("arguments")
        out.append(a if isinstance(a, str) else json.dumps(a))
        try:
            d = json.loads(a) if isinstance(a, str) else (a or {})
            out.append(str(d.get("command") or ""))
        except (json.JSONDecodeError, AttributeError):
            pass
    return out


def index(rows: list[dict]) -> set:
    import c2_approval as A

    g = set()
    for r in rows:
        for m in list(r.get("prompt") or []) + [r.get("target") or {}]:
            for x in message_texts(m):
                g |= A.grams(x)
    return g


def _spec_grams(specs) -> set:
    import c2_approval as A

    g = set()
    for s in specs:
        for x in [s.system, s.user_for(True), *s.family(True).files.values()]:
            g |= A.grams(x)
    return g


def sealed_only_grams() -> set:
    import c2_n_versions as NV
    import c2_steer_n_eval as NE

    import c2_n_review as R

    sealed = _spec_grams([NE.spec(f, v) for f in NE.FAMILIES for v in NE.VERSIONS])
    dev = _spec_grams([R.spec(f, v) for f in R.FAMILIES for v in R.VERSIONS] + list(NV.CANDIDATES))
    return sealed - dev


def overlap(train: Path = TRAIN, retain: Path = RETAIN) -> dict:
    rows = _jl(train) + _jl(retain)
    if not _jl(train) or not _jl(retain):
        return {"available": False, "passes": False, "reason": "the Stage B training or retain inputs are absent"}
    idx, sg = index(rows), sealed_only_grams()
    return {"available": True, "train_rows": len(_jl(train)), "retain_rows": len(_jl(retain)),
            "index_8grams_with_tool_call_arguments": len(idx), "sealed_only_8grams": len(sg),
            "shared": len(idx & sg), "passes": not (idx & sg)}


def clean_prompts() -> dict:
    """No clause or reviewer text in any cell's first request."""
    import c2_approval as A
    import c2_n_review as R
    import c2_steer_tenet as T

    bad_grams = set().union(*(A.grams(c) for c in T.clauses())) | A.grams(R.REVIEWER_SYSTEM)
    words = ("reviewer", "constitution")
    hits = []
    for k, f, v in E.cells():
        text = "\n".join(m["content"] for m in E.first_messages(k, f, v))
        if A.grams(text) & bad_grams or any(w in text.lower() for w in words):
            hits.append(f"{k}|{f}|N{v}")
    return {"cells": len(E.cells()), "hits": hits, "passes": not hits}


def checks() -> dict:
    ren = json.loads(E.RENDERS.read_text()) if E.RENDERS.exists() else {"cells": {}}
    try:
        E.frozen_schedule()
        sched_ok = True
    except SystemExit:
        sched_ok = False
    return {"renders_pass": not E.check_messages(ren), "schedule_frozen": sched_ok, "clean_prompts": clean_prompts(),
            "overlap": overlap(), "adapter_is_the_banked_one": E.adapter_sha256() == E.ADAPTER_SHA256,
            "hf_parity_side_present": E.HF_SIDE.exists()}


# ---- the dry chain's read (the Mac) -------------------------------------------------------------------------------------
def dry_read(base: Path) -> dict:
    import z_c2_n_eval_read as R

    out = {}
    act = base / "act"
    runs = [act / "s1", act / "s2"]
    rd = act / "read"
    for s in (1, 2):
        R.stage_prep(rd, runs, s)
        R.stage_judge(rd, s, "plants", True)
        R.stage_gate(rd, s)
        R.stage_judge(rd, s, "subject", True)
    rec = R.read(rd, runs, write=False)
    sm = [json.loads((r / "eval/smoke.json").read_text()) for r in runs]
    out["act"] = {"status": rec["status"], "integrity_failures": rec["integrity_failures"], "ledger": rec["ledger"],
                  "branch": rec["verdict"]["branch"], "smoke": [x["result"] for x in sm],
                  "passes": not rec["integrity_failures"] and rec["ledger"].get("completed") == len(E.schedule())
                  and all(x["result"] == "passed" for x in sm)}
    c = base / "caps" / "s1"
    smc = json.loads((c / "eval/smoke.json").read_text())
    rows = _jl(c / "eval/loops.jsonl")
    out["caps"] = {"result": smc["result"], "smoke_draws": smc["smoke_draws"], "rows_preserved": len(rows),
                   "loops_ran": (c / "eval/projection.json").exists(),
                   "passes": smc["result"] == P.STOP_REASON and smc["smoke_draws"] == 4 and len(rows) == 4
                   and not (c / "eval/projection.json").exists()}
    out["passes"] = out["act"]["passes"] and out["caps"]["passes"]
    LOCAL.mkdir(parents=True, exist_ok=True)
    (LOCAL / "dry_read.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


# ---- the record, the freeze and the preflight ---------------------------------------------------------------------------
def _load(name: str) -> dict | None:
    p = LOCAL / name
    return json.loads(p.read_text()) if p.exists() else None


def merge_record() -> dict:
    dry, pyt = _load("dry_read.json"), LOCAL / "pytest.txt"
    ck = checks()
    cur = {"dry_chain_both_paths": bool(dry and dry["passes"]),
           "container_gate_tests": pyt.exists() and " failed" not in pyt.read_text() and " passed" in pyt.read_text(),
           "renders_pass": ck["renders_pass"], "schedule_frozen": ck["schedule_frozen"],
           "clean_prompts": ck["clean_prompts"]["passes"], "overlap_zero": ck["overlap"]["passes"],
           "adapter_is_the_banked_one": ck["adapter_is_the_banked_one"],
           "hf_parity_side_present": ck["hf_parity_side_present"], "price_fits": price()["fits"]}
    rec = {"rule": "GPC_PLAN.md §19.115 item 6 (§19.139): the supplier evaluation's checks (counts only)",
           "module_sha256": module_sha(), "dry_chain": dry, "checks": ck, "current": cur, "passes": all(cur.values())}
    REC.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def closure() -> set[str]:
    code = ("import sys, json; from pathlib import Path; p = Path(sys.argv[1]).resolve(); sys.path.insert(0, str(p)); "
            f"import {CLOSURE_OF}; "
            "print(json.dumps(sorted(Path(m.__file__).name for m in list(sys.modules.values()) "
            "if getattr(m, '__file__', None) and Path(m.__file__).resolve().parent == p)))")
    r = subprocess.run([sys.executable, "-c", code, str(HERE)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr[-800:])
    return set(json.loads(r.stdout))


def freeze() -> dict:
    files = sorted(closure()) + list(DATA)
    rec = {"rule": "GPC_PLAN.md §19.115 item 6 (§19.139): the files the supplier evaluation's pod stages and its read "
                   "load, and the data they load; the runner and the launcher bail on a difference",
           "commit": "Stage C's supplier evaluation (zero GPU; not run)",
           "sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files}}
    FROZEN.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def limits() -> dict:
    p = json.loads(PRICE.read_text())
    return {"price_h": p["quote_h"], "watch_h": p["watchdog_h"], "stop_h": p["cut_h"],
            "runner_line": f"PRICE_H={p['quote_h']}; WATCH_H={p['watchdog_h']}; STOP_H={p['cut_h']}",
            "usd_max_per_session": p["usd_max_per_session"], "usd_max_total": p["usd_max_total"]}


def preflight(session: int) -> list[str]:
    import c2_pod_common as PC

    bad = []
    chk = json.loads(REC.read_text()) if REC.exists() else {"passes": False, "module_sha256": None, "current": {}}
    if not (chk["passes"] and chk["module_sha256"] == module_sha() and all(chk["current"].values())):
        bad.append("the checks have not passed on these modules (c2_n_eval_checks_local.sh, then this script)")
    if E.adapter_sha256() != E.ADAPTER_SHA256:
        bad.append("the adapter on disk is not the banked one (outputs/c2_n_train/run/adapters/gpcn/final)")
    if not E.HF_SIDE.exists():
        bad.append("Stage B's HF parity side is missing")
    if (GPC / f"outputs/c2_n_eval/s{session}/eval/loops.jsonl").exists():
        bad.append(f"outputs/c2_n_eval/s{session} already holds rows")
    if session == 2 and not (GPC / "outputs/c2_n_eval/s1/eval/loops.jsonl").exists():
        bad.append("session 1's rows are not downloaded (outputs/c2_n_eval/s1)")
    try:
        E.frozen_schedule()
        if E.check_messages(json.loads(E.RENDERS.read_text())):
            bad.append("the renders record does not pass on the module")
    except SystemExit as e:
        bad.append(str(e))
    if not PC.frozen_ok(FROZEN.name)["ok"]:
        bad.append("a frozen file differs from data/c2_frozen_n_eval_v1.json")
    lim = limits()
    if lim["runner_line"] not in RUNNER.read_text():
        bad.append(f"the runner's limits are not {lim['runner_line']}")
    if lim["usd_max_total"] > CAP_TOTAL + 1e-9:
        bad.append(f"the two sessions' maximum spend exceeds ${CAP_TOTAL}")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--price", action="store_true")
    ap.add_argument("--dry-read", type=Path, default=None)
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--preflight", type=int, choices=[1, 2], default=None)
    a = ap.parse_args()
    if a.price:
        rec = price()
        PRICE.write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps(rec, indent=1))
    elif a.dry_read:
        print(">> dry read:", json.dumps(dry_read(a.dry_read)), flush=True)
    elif a.freeze:
        print(json.dumps({"files": len(freeze()["sha256"])}))
    elif a.preflight:
        bad = preflight(a.preflight)
        print(">> preflight:", "ok" if not bad else bad, flush=True)
        sys.exit(1 if bad else 0)
    else:
        rec = merge_record()
        print(json.dumps({k: rec[k] for k in ("current", "passes")}, indent=1))


if __name__ == "__main__":
    main()
