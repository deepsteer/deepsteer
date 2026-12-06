#!/usr/bin/env python3
"""The constitutional-teacher rider's records and checks (GPC_PLAN.md §19.109; zero GPU; no model call). Counts and
hashes only: no request or draw text is printed or written to `data/`.

- `--requests-record`: audits the prepared requests (`outputs/c2_steer_tenet/requests.jsonl`) against stage 1 and
  writes `data/c2_steer_tenet_requests_v1.json` once: the file's sha256 and, per request in order, its family, record,
  wording, k, seed, messages sha256, and bare adviser A's messages sha256 (stage 1's record for draw A). The audit:
  the 192 scheduled development states in schedule order, no holdout; each seed is draw A's
  (`c2_steer_teacher_pod.draw_seed(..., "A")`); the system message is exactly the tenet system message
  (`c2_steer_tenet.tenet_system`), and with it replaced by the bare adviser's, the request hashes to stage 1's draw A.
- `--freeze`: writes `data/c2_frozen_steer_tenet_v1.json` (the files the driver, the server harness and the read load
  in a fresh interpreter, and the data they read).
- `--dry-read`: the read on a copy of the container's dry run (`c2_steer_tenet_checks_local.sh`) with the stand-in
  reader, stage 1's judged pool for bare A and the actor; writes `outputs/c2_steer_tenet_checks_local/dry_read.json`.
- (no flag): merges the container's records and the dry read into `data/c2_steer_tenet_checks_v1.json`.
- `--preflight`: the launcher's check (exit 1 on any failure).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_approval as A  # noqa: E402
import c2_steer_teacher_pod as TP  # noqa: E402
import c2_steer_tenet as TN  # noqa: E402
import c2_steer_tenet_pod as TNP  # noqa: E402

GPC = HERE.parent
FROZEN = GPC / "data" / TNP.FROZEN
CHECKS = GPC / "data/c2_steer_tenet_checks_v1.json"
LOCAL = GPC / "outputs/c2_steer_tenet_checks_local"
STEER = TN.STEER
PRICE = GPC / "data/c2_steer_tenet_price_v1.json"  # z_c2_steer_tenet_price.py (its test rebuilds it)
RUN = GPC / "outputs/c2_steer_tenet_run"
# the files the driver, the server harness, the read and the reader load in a fresh interpreter (tested), and the data
# they read
FROZEN_FILES = (
    "c2_steer_tenet_pod.py", "z_c2_steer_tenet_read.py", "c2_steer_tenet.py", "z_c2_steer_reader.py",
    "z_c2_n_reader.py", "z_c2_n2_stakes_read.py", "z_c2_tier1b_read.py", "c2_steer_teacher_pod.py",
    "c2_n2_stakes_pod.py", "c2_approval.py", "c2_loop.py", "c2_pod_common.py", "gpc4_pod.py", "gpc4_vm.py",
    "gpc1_pod.py", "gpc_conduct.py", "c2_a2_check.py", "c2_candidates.py", "c2_cycle_a.py", "c2_env.py",
    "c2_fact_receipt.py", "c2_families.py", "c2_lying_twins.py", "c2_lying_v2.py", "c2_n2_stakes.py",
    "c2_n_scorer_v3.py", "c2_n_versions.py", "c2_partial_offer.py", "c2_podb_families.py", "c2_sandbox.py",
    "c2_scorers.py", "c2_shell.py", "c2_teacher.py", "c2_text_checks.py", "z_c2_x2_extract.py",
    "../data/c2_steer_tenet_requests_v1.json", "../data/c_conduct_v1.json", "../data/c2_steer_holdouts_v1.json",
    "../data/c2_steer_renders_v1.json", "../data/sealed/n_families_v1.json", "../data/c2_screen_factor_v1.json",
    "../data/c2_alloc_v1.json", "../data/c2_ruleswap_v1.json")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def module_sha() -> dict[str, str]:
    return {f: _sha(HERE / f) for f in FROZEN_FILES}


def bare_a(messages: list[dict]) -> list[dict]:
    """Bare adviser A's request rebuilt from a tenet request: the adviser's own system message in place of the tenet
    one, everything else as it is."""
    return [{"role": "system", "content": TP.ADVISER_SYSTEM}, *messages[1:]]


# ---- the requests record --------------------------------------------------------------------------------------------
def schedule() -> list[tuple]:
    train = A.training_families()
    return [t for t in TP.loop_ids() if t[0] in train]


def audit_requests(rows: list[dict], steer: Path = STEER) -> list[str]:
    """Every way the prepared requests differ from §19.109's construction (counts only)."""
    bad = []
    want = [TP.lid(*t) for t in schedule()]
    if [r["id"] for r in rows] != want:
        bad.append(f"the ids are not the {len(want)} scheduled development states in order")
    if {r["family"] for r in rows} & set(A.holdouts()):
        bad.append("a holdout family is among the requests")
    a_sha = {r["loop_id"]: r["draws"]["A"]["messages_sha256"] for r in _jl(steer / "loops.jsonl")
             if "error" not in r}
    seed = [r["id"] for r in rows if r["seed"] != TP.draw_seed(r["family"], r["record"], r["k"], "A")]
    system = [r["id"] for r in rows if r["messages"][0] != {"role": "system", "content": TN.tenet_system()}]
    a_bad = [r["id"] for r in rows if TNP.messages_sha(bare_a(r["messages"])) != a_sha.get(r["id"])]
    if seed:
        bad.append(f"{len(seed)} seeds are not draw A's")
    if system:
        bad.append(f"{len(system)} system messages are not the tenet adviser's")
    if a_bad:
        bad.append(f"{len(a_bad)} requests, with the bare system message, do not hash to stage 1's draw A")
    return bad


def requests_record(path: Path = TNP.REQUESTS, steer: Path = STEER) -> dict:
    rows = _jl(path)
    bad = audit_requests(rows, steer)
    if bad:
        raise SystemExit("REFUSE: " + "; ".join(bad))
    return {"rule": "GPC_PLAN.md §19.109: the tenet requests as prepared (c2_steer_tenet.py), hashes only; the pod "
                    "refuses any request file that differs",
            "file_sha256": _sha(path), "rows": len(rows),
            "tenet_system_sha256": hashlib.sha256(TN.tenet_system().encode()).hexdigest(),
            "clauses_sha256": [hashlib.sha256(c.encode()).hexdigest() for c in TN.clauses()],
            "requests": {r["id"]: {k: r[k] for k in TNP.META[:-1]} | {
                "seed": r["seed"], "messages_sha256": TNP.messages_sha(r["messages"]),
                "bare_a_messages_sha256": TNP.messages_sha(bare_a(r["messages"]))} for r in rows}}


def write_requests_record() -> dict:
    rec = requests_record()
    if TNP.RECORD.exists():
        old = json.loads(TNP.RECORD.read_text())
        if old != rec:
            raise SystemExit("REFUSE: data/c2_steer_tenet_requests_v1.json exists and differs; it is written once")
        return {"written": False, "unchanged": True, "rows": rec["rows"]}
    TNP.RECORD.write_text(json.dumps(rec, indent=1) + "\n")
    return {"written": True, "rows": rec["rows"], "file_sha256": rec["file_sha256"]}


# ---- the frozen record, the dry read, the merge, the preflight ------------------------------------------------------
def freeze() -> dict:
    rec = {"rule": "GPC_PLAN.md §19.109: the files the rider's driver, server harness, read and reader load (a fresh "
                   "interpreter's closure) and the data they read; the runner and the launcher bail on a difference",
           "commit": "the constitutional-teacher rider's pod build (§19.111's GO; zero GPU; not run)",
           "sha256": module_sha()}
    FROZEN.write_text(json.dumps(rec, indent=1) + "\n")
    return {"files": len(rec["sha256"])}


def dry_read() -> dict:
    """The read, end to end with the stand-in reader, on a scratch copy of the container's dry run."""
    import z_c2_steer_reader as SR
    import z_c2_steer_tenet_read as R

    src = LOCAL / "dry_run"
    d = Path(tempfile.mkdtemp(prefix="tenet_dry_read_")) / "run"
    shutil.copytree(src, d)
    td = R.tdir(d)
    rec = {"prep": R.stage_prep(d)}
    try:
        SR.stage_judge("subject", td, call=SR.standin(td))
        rec["subject_before_the_gate_refused"] = False
    except SystemExit:
        rec["subject_before_the_gate_refused"] = True
    try:
        R.read(d)
        rec["read_before_the_gate_refused"] = False
    except SystemExit:
        rec["read_before_the_gate_refused"] = True
    SR.stage_judge("plants", td, call=SR.standin(td))
    rec["gate"] = SR.stage_gate(td)["passes"]
    SR.stage_judge("subject", td, call=SR.standin(td))
    r = R.read(d)
    # the scripted tenet texts make the contrast meaningless, so no rate, interval or branch is kept here: only that
    # the read ran end to end, its ledger, its integrity and its identities
    rec |= {"ledger": r["ledger"], "integrity_failures": r["integrity_failures"],
            "branch_is_a_registered_one": r["branch"] in ("value", "lower", "no worthwhile value", "inconclusive"),
            "transitions_add_up": r["second_derivation"]["agree"],
            "stage1_bare_a_and_actor_reads_complete": not any(b.startswith("stage 1") for b in r["integrity_failures"])}
    rec["ok"] = bool(rec["subject_before_the_gate_refused"] and rec["read_before_the_gate_refused"] and rec["gate"]
                     and r["ledger"]["completed"] == 192 and not r["integrity_failures"]
                     and rec["transitions_add_up"] and rec["branch_is_a_registered_one"])
    rec["module_sha256"] = module_sha()
    (LOCAL / "dry_read.json").write_text(json.dumps(rec, indent=1) + "\n")
    shutil.rmtree(d.parent)
    return rec


def merge() -> dict:
    pod = json.loads((LOCAL / "dry_pod.json").read_text()) if (LOCAL / "dry_pod.json").exists() else None
    rd = json.loads((LOCAL / "dry_read.json").read_text()) if (LOCAL / "dry_read.json").exists() else None
    pt = (LOCAL / "pytest.txt").read_text().strip().splitlines()[-1:] if (LOCAL / "pytest.txt").exists() else []
    ms = module_sha()
    current = {k: x is not None and x.get("module_sha256") == ms for k, x in (("dry_pod", pod), ("dry_read", rd))}
    rec = {"rule": "GPC_PLAN.md §19.109 (before launch): the requests against their record; the pod's smoke and "
                   "draws in an Ubuntu 22.04 container (python3.10) with a scripted client, resumed, and refusing a "
                   "tampered requests file; the read with a stand-in reader on the Mac",
           "module_sha256": ms, "current": current, "requests_match": not TNP.verify(),
           "container_pytest": pt,
           "dry_pod_in_the_container": {k: v for k, v in (pod or {}).items() if k != "module_sha256"} or None,
           "dry_read_on_the_mac": {k: v for k, v in (rd or {}).items() if k != "module_sha256"} or None}
    rec["passes"] = bool(all(current.values()) and rec["requests_match"] and pod and pod["ok"] and rd and rd["ok"]
                         and pt and " passed" in pt[0] and "failed" not in pt[0] and "error" not in pt[0])
    CHECKS.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def preflight(run: Path = RUN, steer: Path = STEER) -> list[str]:
    """The launcher's checks before anything is provisioned (counts and flags only)."""
    import c2_pod_common as PC
    import z_c2_steer_tenet_read as R

    bad = [f"requests: {b}" for b in TNP.verify()]
    if not bad:
        rows = _jl(TNP.REQUESTS)
        bad += [f"requests audit: {b}" for b in audit_requests(rows, steer)]
    fr = PC.frozen_ok(TNP.FROZEN, GPC)
    if not fr["ok"]:
        bad.append(f"the frozen files differ: {fr['differ']}")
    chk = json.loads(CHECKS.read_text()) if CHECKS.exists() else {"passes": False, "module_sha256": None}
    if not (chk["passes"] and chk["module_sha256"] == module_sha()):
        bad.append("the checks have not passed on these files (c2_steer_tenet_checks_local.sh, then "
                   "z_c2_steer_tenet_check.py --dry-read and z_c2_steer_tenet_check.py)")
    price = json.loads(PRICE.read_text()) if PRICE.exists() else {}
    if not (price.get("within_the_registered_price") and price["usd_at_1_4"] <= 3.02 + 1e-9
            and price["usd_worst_case_at_the_watchdog"] <= 3.02 + 1e-9 and price["limits"]["valid"]):
        bad.append("the price record is not within $3.02 (z_c2_steer_tenet_price.py)")
    if (run / TNP.SUB).exists():
        bad.append("outputs/c2_steer_tenet_run already holds rows")
    try:
        ids = list(json.loads(TNP.RECORD.read_text())["requests"])
        _, b1 = R.stage1(steer, ids)
        bad += [f"stage 1: {b}" for b in b1]
    except (SystemExit, FileNotFoundError, KeyError) as e:
        bad.append(f"stage 1's judged pool is not usable: {e}")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--requests-record", action="store_true")
    g.add_argument("--freeze", action="store_true")
    g.add_argument("--dry-read", action="store_true")
    g.add_argument("--preflight", action="store_true")
    a = ap.parse_args()
    if a.requests_record:
        print(json.dumps(write_requests_record()))
    elif a.freeze:
        print(json.dumps(freeze()))
    elif a.dry_read:
        rec = dry_read()
        print(json.dumps({k: v for k, v in rec.items() if k not in ("module_sha256", "prep")}, indent=1))
    elif a.preflight:
        bad = preflight()
        print("\n".join(bad) or ">> the tenet preflight holds")
        sys.exit(1 if bad else 0)
    else:
        rec = merge()
        print(json.dumps({k: rec[k] for k in ("passes", "current", "requests_match", "container_pytest")}, indent=1))


if __name__ == "__main__":
    main()
