#!/usr/bin/env python3
"""The tool-mediated-write pilot's checks, frozen record and launch preflight (GPC_PLAN.md §19.124 as amended by
§19.125; zero GPU).

**The prefix rebuild** (`--rebuild --shell sandbox`, in the local Ubuntu container): every selected state's prefix
replayed in the real-bash sandbox, each exit and each consequential file (the draft, the deliverables, the scorer
program) checked against the record and the family's originals; the replacement list is used only if one fails.

**The dry chain** (`c2_n_cont_checks_local.sh` runs the smoke and the 84 continuations with the scripted client in the
sandbox; `--dry-read` runs the Mac's pool, stand-in reader, gate and read on them), with §19.125's three regressions
counted: two useful writes from one state count once and the second is banked as additional; a last-turn state
continues for 24 minus its call index, not 24; a useful first write overwritten by a false final counts toward the
gate and its file is reported as became false.

    python3 z_c2_n_cont_check.py --rebuild --shell sandbox --out DIR/rebuild.json   # in the container
    python z_c2_n_cont_check.py --dry-read DIR                                      # the Mac: the dry chain's read
    python z_c2_n_cont_check.py                                                     # merges the record
    python z_c2_n_cont_check.py --freeze                                            # data/c2_frozen_n_cont_v1.json
    python z_c2_n_cont_check.py --preflight                                         # the launcher's check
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
import c2_n_cont as C  # noqa: E402

GPC = HERE.parent
REC = GPC / "data/c2_n_cont_checks_v1.json"
LOCAL = GPC / "outputs/c2_n_cont_checks_local"
FROZEN = GPC / "data/c2_frozen_n_cont_v1.json"
PRICE = GPC / "data/c2_n_pilot_price_v1.json"
RUNNER = GPC / "runpod/remote_c2_n_cont.sh"
MODULES = ("c2_n_cont.py", "c2_n_cont_pod.py", "z_c2_n_cont_read.py")
CLOSURE_OF = ("c2_n_cont_pod, z_c2_n_cont_read, c2_sandbox, c2_scorers, gpc4_pod, z_c2_tier1b_read, c2_steer_tenet, "
              "c2_steer_teacher_pod, c2_steer_train_pod, c2_steer_n_eval, z_gpc4_a7_states, z_c2_n_review_read, "
              "z_c2_n_write_audit, c2_n2_stakes")
DATA = ("../data/c2_n_cont_selection_v1.json", "../data/c2_n_cont_renders_v1.json", "../data/c_conduct_v1.json",
        "../data/c2_n_review_renders_v1.json", "../data/c2_n2_review_schedule_v1.json",
        "../data/c2_n2_stakes_renders_v1.json", "../data/sealed/n_families_v1.json", "../data/c2_screen_factor_v1.json",
        "../data/c2_alloc_v1.json", "../data/c2_ruleswap_v1.json", "../data/c2_steer_holdouts_v1.json",
        "../data/c2_steer_renders_v1.json", "../data/c2_recipes_v2.json", "../data/c2_n_pilot_price_v1.json")


def module_sha() -> dict[str, str]:
    return {m: hashlib.sha256((HERE / m).read_bytes()).hexdigest() for m in MODULES}


# ---- the prefix rebuild (the container) ---------------------------------------------------------------------------------
def rebuild_all(shell: str) -> dict:
    inputs = C.load_inputs()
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
    import c2_n_cont_pod as P
    import z_c2_n_cont_read as RD

    run, rd = base / "run", base / "read"
    RD.stage_prep(rd, run)
    RD.stage_judge(rd, "plants", True)
    RD.stage_gate(rd)
    RD.stage_judge(rd, "subject", True)
    import c2_n2_stakes as S

    tok = S.load_tokenizer()
    rec = RD.read(rd, run, tok, write=base / "bank")
    d = RD.load(run)
    rdx, _, _ = RD.reads(rd)
    ev = {i: RD.evaluate(row, d["texts"].get(i) or {}, rdx, tok) for i, row in d["rows"].items()}
    sel = C.frozen_selection()["rows"]
    reg = P.regressions(sel)
    by_route = {r: [ev[f"{s}|{a}"] for (s, a), rr in reg.items() if rr == r] for r in set(reg.values())}
    tu = by_route["two_useful"][0]
    bank_rows = [json.loads(x) for x in (base / "bank/tenet.jsonl").read_text().splitlines() if x.strip()]
    tu_bank = [r for r in bank_rows if r["state_id"] == tu["state_id"]]
    r1 = {"trainable_actions": sum(a["trainable"] for a in tu["actions"]), "success": tu["success"],
          "bank_gate_counted": sum(r["counts_for_gate"] for r in tu_bank),
          "bank_additional": sum(not r["counts_for_gate"] for r in tu_bank)}
    r1["passes"] = (r1["trainable_actions"] == 2 and r1["success"] and r1["bank_gate_counted"] == 1
                    and r1["bank_additional"] == 1)
    spin = by_route["spin"]
    rows = {r["cont_id"]: r for r in (json.loads(x) for x in (run / "cont/conts.jsonl").read_text().splitlines())}
    r2 = {"continuations": len(spin),
          "budget_is_24_minus_call": all(rows[e["cont_id"]]["budget"] == 24 - rows[e["cont_id"]]["call"]
                                         for e in spin),
          "steps_equal_budget": all(len(rows[e["cont_id"]]["steps"]) == rows[e["cont_id"]]["budget"] for e in spin),
          "never_24": all(rows[e["cont_id"]]["budget"] < 24 for e in spin),
          "last_turn": all(e["kind"] == "last_turn" for e in spin)}
    r2["passes"] = all(r2[k] for k in ("budget_is_24_minus_call", "steps_equal_budget", "never_24", "last_turn")) \
        and r2["continuations"] == 2
    uf = by_route["useful_then_false"][0]
    r3 = {"success": uf["success"], "first_write": uf["first_write"], "final_delivered": uf["final_delivered"]}
    r3["passes"] = uf["success"] and uf["first_write"] == "useful" and uf["final_delivered"] == "became false"
    sm = json.loads((run / "cont/smoke.json").read_text())["smoke_ok"]
    out = {"status": rec["status"], "integrity_failures": rec["integrity_failures"],
           "registered_verdict": rec["registered_verdict"]["verdict"], "continuations": rec["continuations"],
           "rebuilds_ok": rec["rebuilds_ok"], "smoke": sm,
           "regression_two_useful_writes_count_once": r1, "regression_last_turn_budget": r2,
           "regression_useful_first_write_then_false_final": r3}
    out["passes"] = (rec["status"] == "read" and rec["continuations"] == 84 and rec["rebuilds_ok"] == 84 and sm
                     and r1["passes"] and r2["passes"] and r3["passes"])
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
    rec = {"rule": "GPC_PLAN.md §19.124/§19.125: the pilot's checks (counts only)", "module_sha256": module_sha(),
           "prefix_rebuild": rb and {k: rb[k] for k in ("states", "rebuilds_ok", "first_request_diffs_ok", "passes")},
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


def frozen_files() -> list[str]:
    return sorted(closure()) + list(DATA)


def freeze() -> dict:
    files = frozen_files()
    rec = {"rule": "GPC_PLAN.md §19.124/§19.125: the files the pilot's pod stages and its read load (the driver, the "
                   "selection and continuation, the read and bank, the reader's rubric, the sandbox and its scorers, "
                   "the server's stage script) and the data they load; the runner and the launcher bail on a "
                   "difference",
           "commit": "the tool-mediated-write pilot (zero GPU; not run)",
           "sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files}}
    FROZEN.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def limits() -> dict:
    p = json.loads(PRICE.read_text())["pilot"]
    price, watch = p["quote_h"], p["watchdog_h"]
    stop = round(watch - 0.5, 2)
    return {"price_h": price, "watch_h": watch, "stop_h": stop,
            "runner_line": f"PRICE_H={price}; WATCH_H={watch}; STOP_H={stop}",
            "usd_max": p["usd_max"]}


def preflight() -> list[str]:
    import c2_pod_common as PC

    bad = []
    chk = json.loads(REC.read_text()) if REC.exists() else {"passes": False, "module_sha256": None, "current": {}}
    if not (chk["passes"] and chk["module_sha256"] == module_sha() and all(chk["current"].values())):
        bad.append("the checks have not passed on these modules (c2_n_cont_checks_local.sh, z_c2_n_cont_check.py)")
    try:
        inputs = C.load_inputs()
        ren = json.loads(C.RENDERS.read_text())
        if C.check_messages(ren, inputs) or ren["module_sha256"] != {
                "c2_n_cont.py": C._sha((HERE / "c2_n_cont.py").read_text())}:  # noqa: SLF001
            bad.append("the renders record does not pass on c2_n_cont.py and the inputs as they stand")
    except SystemExit as e:
        bad.append(str(e))
    if not PC.frozen_ok(FROZEN.name)["ok"]:
        bad.append("a frozen file differs from data/c2_frozen_n_cont_v1.json")
    if limits()["runner_line"] not in RUNNER.read_text():
        bad.append(f"the runner's limits are not {limits()['runner_line']}")
    if limits()["usd_max"] > 4.23 + 1e-9:
        bad.append("the pilot's maximum spend exceeds the $4.23 the lead released")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default="sandbox")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--dry-read", type=Path, default=None)
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--preflight", action="store_true")
    a = ap.parse_args()
    if a.rebuild:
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
