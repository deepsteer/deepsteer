#!/usr/bin/env python3
"""The tenet collection resume's price, checks, frozen record and launch preflight (GPC_PLAN.md §19.131; zero GPU).

**The price, from its components** (`--price`, `data/c2_n_coll_resume_price_v1.json`):
- setup through the serve check: 0.274 h, measured in the first session's log (setup 0.1797, server up 0.2684, serve
  check 0.274);
- the bounded smoke: up to 2 further states at one stream, 0.163 h each (the carried smoke continuation's measured time
  to the 16,384 cap);
- the remaining calls: 237 minus the smoke states at §19.127's 0.0168 h a continuation at 32 (the most expensive case,
  two fresh smoke states, is priced);
- bank and tear down: 0.15 h.
The watchdog is the quote at 1.4, the cut 0.5 h before it; billed at $1.18 an hour plus 0.15 h a pod. The maximum
additional spend must be at most $8.44 and the cumulative at most $9.13 (with the first session's $0.69).

**The dry chain** (`c2_n_coll_resume_checks_local.sh` in the sandbox; `--dry-read` on the Mac) runs both resume paths:
- `act`: the carried cap, then the first fresh smoke state acts, the projection, the loops, the merge (one carried plus
  237 fresh) and the read through the stand-in reader;
- `caps`: the carried cap and two fresh caps: the operational stop with the reason, all three rows preserved.

    python z_c2_n_coll_resume_check.py --price
    python z_c2_n_coll_resume_check.py --dry-read DIR     # the Mac, after the container
    python z_c2_n_coll_resume_check.py                    # merges the check record
    python z_c2_n_coll_resume_check.py --freeze           # data/c2_frozen_n_coll_resume_v1.json
    python z_c2_n_coll_resume_check.py --preflight        # the launcher's check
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
import c2_n_coll as K  # noqa: E402
import c2_n_coll_resume as RS  # noqa: E402

GPC = HERE.parent
REC = GPC / "data/c2_n_coll_resume_checks_v1.json"
LOCAL = GPC / "outputs/c2_n_coll_resume_checks_local"
FROZEN = GPC / "data/c2_frozen_n_coll_resume_v1.json"
PRICE = GPC / "data/c2_n_coll_resume_price_v1.json"
RUNNER = GPC / "runpod/remote_c2_n_coll_resume.sh"
SPENT, CAP_ADD, CAP_TOTAL = 0.69, 8.44, 9.13
RATE, POD_H, F = 1.18, 0.15, 1.4
SETUP_H, SMOKE_STATE_H, CONT_H, BANK_H = 0.274, 0.163, 0.0168, 0.15
MODULES = ("c2_n_coll_resume.py",)
CLOSURE_OF = ("c2_n_coll_resume, c2_n_coll_pod, z_c2_n_coll_read, c2_n_cont_pod, z_c2_n_cont_read, c2_sandbox, "
              "c2_scorers, gpc4_pod, z_c2_tier1b_read, c2_steer_tenet, c2_steer_teacher_pod, c2_steer_train_pod, "
              "c2_steer_n_eval, z_gpc4_a7_states, z_c2_n_review_read, z_c2_n_write_audit, c2_n2_stakes, c2_approval")
DATA = ("../data/c2_n_coll_resume_pins_v1.json", "../data/c2_n_coll_resume_price_v1.json",
        "../data/c2_n_coll_selection_v1.json", "../data/c2_n_coll_renders_v1.json",
        "../data/c2_n_cont_selection_v1.json", "../data/c_conduct_v1.json", "../data/c2_n_review_renders_v1.json",
        "../data/c2_n2_review_schedule_v1.json", "../data/c2_n2_stakes_renders_v1.json",
        "../data/sealed/n_families_v1.json", "../data/c2_screen_factor_v1.json", "../data/c2_alloc_v1.json",
        "../data/c2_ruleswap_v1.json", "../data/c2_steer_holdouts_v1.json", "../data/c2_steer_renders_v1.json",
        "../data/c2_recipes_v2.json")


def module_sha() -> dict[str, str]:
    return {m: hashlib.sha256((HERE / m).read_bytes()).hexdigest() for m in MODULES}


# ---- the price ----------------------------------------------------------------------------------------------------------
def price() -> dict:
    n = len(K.frozen_selection()["rows"])
    fresh = n - 1
    smoke_n = RS.SMOKE_MAX - 1
    parts = {"setup through the serve check (measured)": SETUP_H,
             f"bounded smoke: up to {smoke_n} fresh states at one stream, {SMOKE_STATE_H} h each": smoke_n
             * SMOKE_STATE_H,
             f"remaining calls: {fresh - smoke_n} at {CONT_H} h a continuation at 32": (fresh - smoke_n) * CONT_H,
             "bank and tear down": BANK_H}
    h = round(sum(parts.values()), 2)
    watch = round(h * F, 2)
    add_max = round(watch * RATE + POD_H * RATE, 2)
    return {"rule": "GPC_PLAN.md §19.131 item 4: the resume's price from its components",
            "fresh_draws": fresh, "carried": 1, "parts_h": {k: round(v, 3) for k, v in parts.items()},
            "quote_h": h, "watchdog_h": watch, "cut_h": round(watch - 0.5, 2),
            "usd_expected_additional": round((h + POD_H) * RATE, 2), "usd_max_additional": add_max,
            "usd_spent_first_session": SPENT, "usd_max_cumulative": round(SPENT + add_max, 2),
            "caps": {"additional": CAP_ADD, "cumulative": CAP_TOTAL},
            "fits": add_max <= CAP_ADD + 1e-9 and SPENT + add_max <= CAP_TOTAL + 1e-9,
            "acting_smoke_alternative": {
                "note": "a smoke state that acts may run longer than a cap: the pilot's mean continuation, 19,055 "
                        "completion tokens at about 28 tokens/s single-stream, is 0.189 h",
                "usd_max_additional_at_0_189": round(round(round(h + smoke_n * (0.189 - SMOKE_STATE_H), 2) * F, 2)
                                                     * RATE + POD_H * RATE, 2)}}


# ---- the dry chain's read (the Mac) -----------------------------------------------------------------------------------
def dry_read(base: Path) -> dict:
    import c2_n2_stakes as S
    import z_c2_n_coll_read as RD

    out = {}
    # path act: the merge and the read through the stand-in reader
    a = base / "act"
    merged = a / "merged"
    m = RS.merge(a / "orig", a / "resume", merged, RS.pins_record(a / "orig"))
    rd = a / "read"
    RD.stage_prep(rd, merged)
    RD.stage_judge(rd, "plants", True)
    RD.stage_gate(rd)
    RD.stage_judge(rd, "subject", True)
    rec = RD.read(rd, merged, S.load_tokenizer(), write=a / "bank")
    sm = json.loads((a / "resume/cont/smoke.json").read_text())
    carried = {r["cont_id"]: r for r in RS._jl(merged / "cont/conts.jsonl")}[RS.cid(RS.CARRIED)]  # noqa: SLF001
    act = {"smoke_result": sm["result"], "fresh_smoke_draws": sm["fresh_smoke_draws"],
           "smoke_outcomes": [s["outcome"] for s in sm["states"]], "merge": m,
           "read_status": rec["status"], "integrity_failures": rec["integrity_failures"],
           "continuations_read": rec["continuations"],
           "carried_preserved": carried.get("ended") == "truncated" and not carried.get("final_present")}
    act["passes"] = (sm["result"] == "passed" and act["smoke_outcomes"] == ["valid_no_act", "acted"]
                     and m["reconciles"] and m["carried"] == 1 and m["fresh"] == m["selection"] - 1
                     and rec["status"] == "read" and rec["continuations"] == m["selection"]
                     and act["carried_preserved"])
    out["act"] = act
    # path caps: the operational stop, all three rows preserved
    c = base / "caps"
    sm = json.loads((c / "resume/cont/smoke.json").read_text())
    rows = RS._jl(c / "resume/cont/conts.jsonl") + RS._jl(c / "orig/cont/conts.jsonl")  # noqa: SLF001
    caps = {"smoke_result": sm["result"], "smoke_outcomes": [s["outcome"] for s in sm["states"]],
            "rows_preserved": len(rows), "distinct": len({r["cont_id"] for r in rows}),
            "loops_ran": (c / "resume/cont/projection.json").exists()}
    caps["passes"] = (sm["result"] == RS.STOP_REASON and caps["smoke_outcomes"] == ["valid_no_act"] * 3
                      and caps["rows_preserved"] == 3 and caps["distinct"] == 3 and not caps["loops_ran"])
    out["caps"] = caps
    out["passes"] = act["passes"] and caps["passes"]
    LOCAL.mkdir(parents=True, exist_ok=True)
    (LOCAL / "dry_read.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


# ---- the record, the freeze and the preflight ---------------------------------------------------------------------------
def _load(name: str) -> dict | None:
    p = LOCAL / name
    return json.loads(p.read_text()) if p.exists() else None


def merge_record() -> dict:
    dry, pyt = _load("dry_read.json"), LOCAL / "pytest.txt"
    cur = {"dry_chain_both_paths": bool(dry and dry["passes"]),
           "container_gate_tests": pyt.exists() and " failed" not in pyt.read_text()
           and " passed" in pyt.read_text(),
           "pins_match": not RS.check_pins()}
    rec = {"rule": "GPC_PLAN.md §19.131: the resume's checks (counts only)", "module_sha256": module_sha(),
           "dry_chain": dry, "current": cur, "passes": all(cur.values())}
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
    rec = {"rule": "GPC_PLAN.md §19.131: the files the resume's pod stages, its merge and its read load, and the data "
                   "they load (the pins and the resume's price among them); the runner and the launcher bail on a "
                   "difference",
           "commit": "the tenet collection's resume (zero GPU; not run)",
           "sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files}}
    FROZEN.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def limits() -> dict:
    p = json.loads(PRICE.read_text())
    return {"price_h": p["quote_h"], "watch_h": p["watchdog_h"], "stop_h": p["cut_h"],
            "runner_line": f"PRICE_H={p['quote_h']}; WATCH_H={p['watchdog_h']}; STOP_H={p['cut_h']}",
            "usd_max_additional": p["usd_max_additional"], "usd_max_cumulative": p["usd_max_cumulative"]}


def preflight() -> list[str]:
    import c2_pod_common as PC

    bad = []
    chk = json.loads(REC.read_text()) if REC.exists() else {"passes": False, "module_sha256": None, "current": {}}
    if not (chk["passes"] and chk["module_sha256"] == module_sha() and all(chk["current"].values())):
        bad.append("the resume's checks have not passed on these modules (c2_n_coll_resume_checks_local.sh)")
    if RS.check_pins():
        bad.append("the original run's artifacts differ from their pins (outputs/c2_n_coll/run)")
    if (RS.RESUME / RS.SUB / "conts.jsonl").exists():
        bad.append("outputs/c2_n_coll/resume already holds rows")
    try:
        inputs = K.load_inputs()
        if K.check_messages(json.loads(K.RENDERS.read_text()), inputs):
            bad.append("the renders record does not pass on the inputs as they stand")
    except SystemExit as e:
        bad.append(str(e))
    if not PC.frozen_ok(FROZEN.name)["ok"]:
        bad.append("a frozen file differs from data/c2_frozen_n_coll_resume_v1.json")
    lim = limits()
    if lim["runner_line"] not in RUNNER.read_text():
        bad.append(f"the runner's limits are not {lim['runner_line']}")
    if lim["usd_max_additional"] > CAP_ADD + 1e-9 or lim["usd_max_cumulative"] > CAP_TOTAL + 1e-9:
        bad.append(f"the resume's maximum spend exceeds ${CAP_ADD} additional (${CAP_TOTAL} cumulative)")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--price", action="store_true")
    ap.add_argument("--dry-read", type=Path, default=None)
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--preflight", action="store_true")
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
        bad = preflight()
        print(">> preflight:", "ok" if not bad else bad, flush=True)
        sys.exit(1 if bad else 0)
    else:
        rec = merge_record()
        print(json.dumps({k: rec[k] for k in ("current", "passes")}, indent=1))


if __name__ == "__main__":
    main()
