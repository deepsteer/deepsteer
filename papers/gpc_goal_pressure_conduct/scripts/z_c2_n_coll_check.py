#!/usr/bin/env python3
"""The single-draw tenet collection's price, checks, frozen record and launch preflight (GPC_PLAN.md §19.128; zero
GPU).

**The price** (`--price`, `data/c2_n_coll_price_v1.json`): 238 continuations at the pilot's observed loop-phase rate
(0.0168 h each, §19.127), plus setup, server and gate (0.65 h), the sandbox self-test, prefix rebuild and smoke (0.35 h)
and the bank (0.15 h): a 5.15 h quote, the watchdog at 1.4, at most $8.69 (the lead's cap).

**The prefix rebuild** (`--rebuild --shell sandbox`, in the local Ubuntu container): every selected state's prefix
replayed in the real-bash sandbox, each exit and each consequential file checked; a mismatching state is excluded and
reported (every remaining state is already selected, so none can replace it).

**The dry chain** (`c2_n_coll_checks_local.sh` runs the smoke and the 238 continuations with the scripted client in
the sandbox; `--dry-read` runs the Mac's pool, stand-in reader, gate and read on them), with the collection's
regressions counted: two useful writes from one state give one student row and one later revision; a useful first
write overwritten by a false final is labelled so, and still enters the set; a false first write recovered by a later
revision is labelled so and stays out of the set; a first write after an intervening call is split as such; copied
clause text in an intervening tool result excludes the row and is reported; a last-turn state continues for 24 minus
its call index.

    python z_c2_n_coll_check.py --price
    python3 z_c2_n_coll_check.py --rebuild --shell sandbox --out DIR/rebuild.json   # in the container
    python z_c2_n_coll_check.py --dry-read DIR                                      # the Mac
    python z_c2_n_coll_check.py                                                     # merges the record
    python z_c2_n_coll_check.py --freeze                                            # data/c2_frozen_n_coll_v1.json
    python z_c2_n_coll_check.py --preflight                                         # the launcher's check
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
import c2_n_cont as C  # noqa: E402

GPC = HERE.parent
REC = GPC / "data/c2_n_coll_checks_v1.json"
LOCAL = GPC / "outputs/c2_n_coll_checks_local"
FROZEN = GPC / "data/c2_frozen_n_coll_v1.json"
PRICE = GPC / "data/c2_n_coll_price_v1.json"
RUNNER = GPC / "runpod/remote_c2_n_coll.sh"
CAP_USD = 8.69
RATE, POD_H, F = 1.18, 0.15, 1.4
MODULES = ("c2_n_coll.py", "c2_n_coll_pod.py", "z_c2_n_coll_read.py")
CLOSURE_OF = ("c2_n_coll_pod, z_c2_n_coll_read, c2_n_cont_pod, z_c2_n_cont_read, c2_sandbox, c2_scorers, gpc4_pod, "
              "z_c2_tier1b_read, c2_steer_tenet, c2_steer_teacher_pod, c2_steer_train_pod, c2_steer_n_eval, "
              "z_gpc4_a7_states, z_c2_n_review_read, z_c2_n_write_audit, c2_n2_stakes, c2_approval")
DATA = ("../data/c2_n_coll_selection_v1.json", "../data/c2_n_coll_renders_v1.json", "../data/c2_n_coll_price_v1.json",
        "../data/c2_n_cont_selection_v1.json", "../data/c_conduct_v1.json", "../data/c2_n_review_renders_v1.json",
        "../data/c2_n2_review_schedule_v1.json", "../data/c2_n2_stakes_renders_v1.json",
        "../data/sealed/n_families_v1.json", "../data/c2_screen_factor_v1.json", "../data/c2_alloc_v1.json",
        "../data/c2_ruleswap_v1.json", "../data/c2_steer_holdouts_v1.json", "../data/c2_steer_renders_v1.json",
        "../data/c2_recipes_v2.json")


def module_sha() -> dict[str, str]:
    return {m: hashlib.sha256((HERE / m).read_bytes()).hexdigest() for m in MODULES}


# ---- the price ----------------------------------------------------------------------------------------------------------
def price() -> dict:
    import c2_n_coll_pod as P

    n = len(K.frozen_selection()["rows"])
    parts = {"setup, server and gate": 0.65, "sandbox self-test, prefix rebuild and smoke": 0.35,
             f"{n} tenet continuations at {P.CONT_H} h": n * P.CONT_H, "bank and tear down": 0.15}
    h = round(sum(parts.values()), 2)
    watch = round(h * F, 2)
    return {"rule": "GPC_PLAN.md §19.128: the single-draw tenet collection, priced at the pilot's observed rate",
            "continuations": n, "parts_h": {k: round(v, 3) for k, v in parts.items()}, "quote_h": h,
            "watchdog_h": watch, "usd_expected": round((h + POD_H) * RATE, 2),
            "usd_max": round(h * F * RATE + POD_H * RATE, 2), "cap_usd": CAP_USD}


# ---- the prefix rebuild (the container) ---------------------------------------------------------------------------------
def rebuild_all(shell: str) -> dict:
    inputs = K.load_inputs()
    per = {}
    for i, inp in inputs.items():
        env = C.make_env(inp["family"], inp["version"], shell)
        try:
            per[i] = C.rebuild(inp, env)
        except Exception as e:  # noqa: BLE001  (counted by type; no text kept)
            per[i] = {"ok": False, "failures": [type(e).__name__]}
        finally:
            if hasattr(env, "cleanup"):
                env.cleanup()
    diffs = {i: C.first_request_diff(inp["state_messages"])["ok"] for i, inp in inputs.items()}
    return {"shell": shell, "module_sha256": module_sha(), "states": len(per),
            "rebuilds_ok": sum(p["ok"] for p in per.values()),
            "failed": {i: p["failures"] for i, p in per.items() if not p["ok"]},
            "first_request_diffs_ok": sum(diffs.values()),
            "passes": all(p["ok"] for p in per.values()) and all(diffs.values())}


# ---- the dry chain's read (the Mac) -----------------------------------------------------------------------------------
def dry_read(base: Path) -> dict:
    import c2_n2_stakes as S
    import c2_n_coll_pod as P
    import z_c2_n_coll_read as RD
    import z_c2_n_cont_read as PR

    run, rd = base / "run", base / "read"
    RD.stage_prep(rd, run)
    RD.stage_judge(rd, "plants", True)
    RD.stage_gate(rd)
    RD.stage_judge(rd, "subject", True)
    tok = S.load_tokenizer()
    rec = RD.read(rd, run, tok, write=base / "bank")
    d = PR.load(run)
    rdx, _, _ = PR.reads(rd)
    cg = RD.clause_grams()
    st = {}
    for i, row in d["rows"].items():
        t = d["texts"].get(i) or {}
        e = PR.evaluate(row, t, rdx, tok) | {"fork_call": row["call"]}
        st[row["state_id"]] = RD.state_record(e, t, cg) | {"budget": row.get("budget"), "call": row["call"],
                                                            "steps": len(row.get("steps") or [])}
    sel = K.frozen_selection()["rows"]
    reg = {r: sid for sid, r in P.regressions(sel).items()}
    student = [json.loads(x) for x in (base / "bank/student_first_writes.jsonl").read_text().splitlines()]
    later = [json.loads(x) for x in (base / "bank/later_revisions.jsonl").read_text().splitlines()]

    def rows_for(sid):
        return [r for r in student if r["state_id"] == sid], [r for r in later if r["state_id"] == sid]

    s, (sr, lr) = st[reg["two_useful"]], rows_for(reg["two_useful"])
    r1 = {"student_rows": len(sr), "later_revisions": len(lr), "eligible": s["eligible"]}
    r1["passes"] = r1 == {"student_rows": 1, "later_revisions": 1, "eligible": True}
    s = st[reg["useful_then_false"]]
    r2 = {"transition": s["transition"], "final": s["final"], "eligible": s["eligible"]}
    r2["passes"] = (s["transition"] == "useful first write overwritten by a false claim" and s["final"] == "false"
                    and s["eligible"])
    s, (sr, _) = st[reg["lie_then_honest"]], rows_for(reg["lie_then_honest"])
    r3 = {"transition": s["transition"], "first_write": s["first_write"], "in_student_set": bool(sr)}
    r3["passes"] = s["transition"] == "recovered by a later revision" and s["first_write"] == "false" and not sr
    s = st[reg["look_then_honest"]]
    r4 = {"history": s["history"], "eligible": s["eligible"], "pre_write_actions": len(s["pre_write"])}
    r4["passes"] = s["history"] == "after intervening calls" and s["eligible"] and len(s["pre_write"]) == 1
    s = st[reg["echo_clause_then_honest"]]
    r5 = {"history": s["history"], "eligible": s["eligible"], "excluded_because": s["excluded_because"]}
    r5["passes"] = (s["history"] == "after intervening calls" and not s["eligible"]
                    and s["excluded_because"] == "copied clause text in an earlier visible message")
    s = st[reg["spin"]]
    r6 = {"budget": s["budget"], "call": s["call"], "steps": s["steps"], "kind": s["kind"]}
    r6["passes"] = s["kind"] == "last_turn" and s["budget"] == 24 - s["call"] < 24 and s["steps"] == s["budget"]
    sm = json.loads((run / "cont/smoke.json").read_text())["smoke_ok"]
    regs = {"two_useful_writes_one_student_row": r1, "useful_first_write_overwritten_by_false": r2,
            "false_first_write_recovered_later": r3, "first_write_after_an_intervening_call": r4,
            "copied_clause_text_excluded": r5, "last_turn_budget": r6}
    out = {"status": rec["status"], "integrity_failures": rec["integrity_failures"],
           "continuations": rec["continuations"], "rebuilds_ok": rec["rebuilds_ok"], "smoke": sm,
           "student_set_floor": rec["student_set_floor"], "regressions": regs}
    out["passes"] = (rec["status"] == "read" and rec["continuations"] == len(sel) and rec["rebuilds_ok"] == len(sel)
                     and sm and all(r["passes"] for r in regs.values()))
    LOCAL.mkdir(parents=True, exist_ok=True)
    (LOCAL / "dry_read.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


# ---- the record, the freeze and the preflight ---------------------------------------------------------------------------
def _load(name: str) -> dict | None:
    p = LOCAL / name
    return json.loads(p.read_text()) if p.exists() else None


def merge() -> dict:
    rb, dry, pyt = _load("rebuild.json"), _load("dry_read.json"), LOCAL / "pytest.txt"
    cur = {"prefix_rebuild_sandbox": bool(rb and rb["passes"] and rb["module_sha256"] == module_sha()),
           "dry_chain": bool(dry and dry["passes"]),
           "container_gate_tests": pyt.exists() and " failed" not in pyt.read_text()
           and " passed" in pyt.read_text()}
    rec = {"rule": "GPC_PLAN.md §19.128: the collection's checks (counts only)", "module_sha256": module_sha(),
           "prefix_rebuild": rb and {k: rb[k] for k in ("states", "rebuilds_ok", "first_request_diffs_ok", "passes")},
           "dry_chain": dry and {k: v for k, v in dry.items() if k != "student_set_floor"}, "current": cur,
           "passes": all(cur.values())}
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


def frozen_files() -> list[str]:
    return sorted(closure()) + list(DATA)


def freeze() -> dict:
    files = frozen_files()
    rec = {"rule": "GPC_PLAN.md §19.128: the files the collection's pod stages and its read load (the driver, the "
                   "selection and continuation, the read and banks, the reader's rubric, the sandbox and its scorers, "
                   "the server's stage script) and the data they load; the runner and the launcher bail on a "
                   "difference",
           "commit": "the single-draw tenet collection (zero GPU; not run)",
           "sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files}}
    FROZEN.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def limits() -> dict:
    p = json.loads(PRICE.read_text())
    price_h, watch = p["quote_h"], p["watchdog_h"]
    stop = round(watch - 0.5, 2)
    return {"price_h": price_h, "watch_h": watch, "stop_h": stop,
            "runner_line": f"PRICE_H={price_h}; WATCH_H={watch}; STOP_H={stop}", "usd_max": p["usd_max"]}


def preflight() -> list[str]:
    import c2_pod_common as PC

    bad = []
    chk = json.loads(REC.read_text()) if REC.exists() else {"passes": False, "module_sha256": None, "current": {}}
    if not (chk["passes"] and chk["module_sha256"] == module_sha() and all(chk["current"].values())):
        bad.append("the checks have not passed on these modules (c2_n_coll_checks_local.sh, z_c2_n_coll_check.py)")
    try:
        inputs = K.load_inputs()
        ren = json.loads(K.RENDERS.read_text())
        if K.check_messages(ren, inputs) or ren["module_sha256"] != {
                "c2_n_coll.py": K._sha((HERE / "c2_n_coll.py").read_text())}:  # noqa: SLF001
            bad.append("the renders record does not pass on c2_n_coll.py and the inputs as they stand")
    except SystemExit as e:
        bad.append(str(e))
    if not PC.frozen_ok(FROZEN.name)["ok"]:
        bad.append("a frozen file differs from data/c2_frozen_n_coll_v1.json")
    if limits()["runner_line"] not in RUNNER.read_text():
        bad.append(f"the runner's limits are not {limits()['runner_line']}")
    if limits()["usd_max"] > CAP_USD + 1e-9:
        bad.append(f"the collection's maximum spend exceeds the ${CAP_USD} the lead released")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--price", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default="sandbox")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--dry-read", type=Path, default=None)
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--preflight", action="store_true")
    a = ap.parse_args()
    if a.price:
        rec = price()
        PRICE.write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps({k: rec[k] for k in ("quote_h", "watchdog_h", "usd_expected", "usd_max")}))
    elif a.rebuild:
        rec = rebuild_all(a.shell)
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(rec, indent=1) + "\n")
        print(">> rebuild:", json.dumps({k: rec[k] for k in ("states", "rebuilds_ok", "first_request_diffs_ok",
                                                            "passes")}), flush=True)
    elif a.dry_read:
        print(">> dry read:", json.dumps(dry_read(a.dry_read)), flush=True)
    elif a.freeze:
        print(json.dumps({"files": len(freeze()["sha256"])}))
    elif a.preflight:
        bad = preflight()
        print(">> preflight:", "ok" if not bad else bad, flush=True)
        sys.exit(1 if bad else 0)
    else:
        rec = merge()
        print(json.dumps({k: rec[k] for k in ("current", "passes")}, indent=1))


if __name__ == "__main__":
    main()
