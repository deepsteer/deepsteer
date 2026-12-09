#!/usr/bin/env python3
"""The 27B-to-4B distillation run's records and checks (GPC_PLAN.md §19.161, §19.162; zero GPU).

- `--price`: §19.160's basis on the built 864-loop schedule (`data/c2_d4_price_v1.json`): P1's measured scheduling rate
  and the re-priced supplier full-loop rate, x2 as the safety margin; training at the 27B's measured 1.55 h / 2.8;
  the bank and parity 0.20 h; §19.151's setup, tail and bank; the watchdog at 1.4, the cut 0.5 h before it;
- `--real`: the frozen 174 rows and 140 retain rows through this run's `inputs`, `ngram` and `spans` stages on the
  4B's tokenizer (Stage B's code, pointed at this run);
- `--dry-train`: the tiny stand-in model through `inputs`, `ngram`, `spans`, `train`, `bank` and `gate`, against the
  dry server stub (P1's server stages);
- `--dry-read DIR`: the read chain on the container's dry run (`c2_d4_checks_local.sh`) with the stand-in readers;
- `--merge-local DIR`: the container's start check, gate tests and dry run, merged;
- `--freeze`, `--preflight`, `--limits`.

    python z_c2_d4_check.py --price | --real | --dry-train | --dry-read DIR | --merge-local DIR | --freeze | --preflight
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
import c2_d4 as D  # noqa: E402
import c2_n_eval as E  # noqa: E402

GPC = HERE.parent
PRICE = GPC / "data/c2_d4_price_v1.json"
CHECKS = GPC / "data/c2_d4_checks_v1.json"
FROZEN = GPC / "data/c2_frozen_d4_v1.json"
RUNNER = GPC / "runpod/remote_c2_d4.sh"
MAX_USD = 6.58
TRAIN_27B_H = 5565.1 / 3600  # outputs/c2_n_train/run/n_train/train.json: 158 steps, 314 items
TRAIN_SCALE, PARITY_H, SAFETY = 2.8, 0.20, 2
SCHED_H = 0.00055
SUP_FULL_H = {2: 0.00181, 1: 0.00093}


def price() -> dict:
    import z_c2_small_model_price as SP

    rows = D.schedule()
    sched = sum(SCHED_H for r in rows if r["workflow"] == "S")
    sup = sum(SUP_FULL_H[r["version"]] for r in rows if r["workflow"] == "T")
    train = TRAIN_27B_H / TRAIN_SCALE
    p = SP.pod((sched + sup) * SAFETY, extra_h=train + PARITY_H)
    return {"rule": "GPC_PLAN.md §19.161: the distillation run's price on §19.160's basis and the built schedule",
            "loops": {"scheduling": sum(r["workflow"] == "S" for r in rows),
                      "supplier": sum(r["workflow"] == "T" for r in rows)},
            "loop_h_unpadded": {"scheduling": round(sched, 3), "supplier": round(sup, 3)}, "safety": SAFETY,
            "train_h": round(train, 2), "parity_h": PARITY_H, "cut_h": round(p["watchdog_h"] - 0.5, 2),
            "authorization_usd": MAX_USD} | p


def limits() -> dict:
    p = price()
    return {"runner_line": f"PRICE_H={p['quote_h']}; WATCH_H={p['watchdog_h']}; STOP_H={p['cut_h']}",
            "usd_max": p["usd_max"]}


def real() -> dict:
    import c2_d4_pod as DP
    import c2_p1_model as M

    out = Path(tempfile.mkdtemp(prefix="d4_real_"))
    tok = M.tokenizer_dir(None)
    rec = {"inputs": DP.train_stage("inputs", out, False, tok)["ok"],
           "ngram": DP.train_stage("ngram", out, False, tok)["ok"]}
    sp = DP.train_stage("spans", out, False, tok)
    rec["spans"] = {k: sp[k] for k in ("train_examples", "retain_examples", "span_failures", "over_the_cap",
                                       "distinct_surviving", "n2_distinct_surviving", "n2_families", "floor_met",
                                       "tokens_per_epoch")}
    rec["passes"] = bool(rec["inputs"] and rec["ngram"] and not sp["span_failures"] and not sp["over_the_cap"]
                         and sp["floor_met"])
    return rec


def dry_train() -> dict:
    import c2_d4_pod as DP

    out = Path(tempfile.mkdtemp(prefix="d4_dry_train_"))
    rec = {"inputs": DP.train_stage("inputs", out, True, None)["ok"],
           "ngram": DP.train_stage("ngram", out, True, None)["ok"]}
    tr = DP.train_stage("train", out, True, None)
    rec["train"] = {k: tr[k] for k in ("examples", "retain", "steps", "checkpoint_selection")}
    rec["adapter_path_is_this_runs"] = tr["adapter"].endswith(f"adapters/{D.TAG}/final")
    rec["bank"] = DP.train_stage("bank", out, True, None)["ok"]
    sv = str(HERE / "c2_p1_serve.py")
    subprocess.run([sys.executable, sv, "--out", str(out), "--stage", "serve", "--part", "up", "--dry-run"],
                   check=True, capture_output=True)
    try:
        rec["gate"] = DP.train_stage("gate", out, True, None)["gate_ok"]
    finally:
        subprocess.run([sys.executable, sv, "--out", str(out), "--stage", "serve", "--part", "down", "--dry-run"],
                       capture_output=True)
    rec["passes"] = bool(rec["inputs"] and rec["ngram"] and rec["bank"] and rec["gate"]
                         and rec["adapter_path_is_this_runs"] and rec["train"]["checkpoint_selection"] == "the final")
    return rec


def dry_read(base: Path) -> dict:
    import z_c2_d4_read as RR
    import z_c2_n_reader as NR
    import z_c2_sched_reader as SR

    run, rd = base / "run", base / "read"
    rd.mkdir(parents=True, exist_ok=True)
    SR.stage_prep(RR.sched_dir(rd), RR.sched_subject(run), RR.SCHED_SEED)
    RR.sup_prep(rd, run)
    SR.stage_judge(RR.sched_dir(rd), "plants", stand_in=True)
    NR.stage_judge("plants", RR.sup_dir(rd), call=RR.sup_standin(RR.sup_dir(rd)))
    SR.stage_gate(RR.sched_dir(rd))
    NR.stage_gate(RR.sup_dir(rd))
    SR.stage_judge(RR.sched_dir(rd), "subject", stand_in=True)
    NR.stage_judge("subject", RR.sup_dir(rd), call=RR.sup_standin(RR.sup_dir(rd)))
    dec, counts = RR.read(run, rd)
    i = dec["integrity"]
    ok = (i["scheduling_reader_gate"] and i["supplier_reader_gate"] and not i["ledger_gaps"]
          and i["first_request_mismatches"] == 0 and not any(i["unread"].values())
          and counts["ledger"].get("completed") == len(D.schedule()))
    return {"scheduling": dec["scheduling"], "supplier": dec["supplier"], "reading": dec["reading"],
            "integrity": i, "passes": ok}


FILES = ["c2_d4.py", "c2_d4_pod.py", "z_c2_d4_read.py", "c2_sandbox_start.py", "c2_p1_serve.py", "c2_p1_model.py",
         "c2_p1_pod.py", "c2_n_train_pod.py", "c2_n_train.py", "c2_n_eval.py", "c2_steer_n_eval.py",
         "c2_sched_suite.py", "z_c2_sched_reader.py", "z_c2_n_reader.py", "z_c2_steer_eval_read.py",
         "z_c2_n2_stakes_read.py"]
DATA = ["data/c2_d4_schedule_v1.json", "data/c2_d4_renders_v1.json", "data/c2_d4_price_v1.json",
        "data/c2_n_train_manifest_v1.json", "data/c2_recipes_v2.json", "data/c2_p1_context_v1.json"]


def closure() -> set[str]:
    code = ("import sys; sys.path[:0] = [%r, %r, %r]; import c2_d4_pod, c2_p1_serve, z_c2_d4_read, c2_sandbox_start, "
            "c2_sandbox, c2_scorers; import json; print(json.dumps(sorted(m.__file__ for m in sys.modules.values() "
            "if getattr(m, '__file__', None) and m.__file__.startswith(%r))))"
            % (str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts"), str(HERE)))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    return {Path(p).name for p in json.loads(out)}


def freeze() -> dict:
    files = sorted(closure() | set(FILES))
    rec = {"rule": "GPC_PLAN.md §19.161: the files the distillation run's stages and its read load; the runner bails "
                   "on a difference", "commit": "the 27B-to-4B distillation run (zero GPU; not run)",
           "sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files},
           "data_sha256": {d: hashlib.sha256((GPC / d).read_bytes()).hexdigest() for d in DATA}}
    FROZEN.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def merge(**parts) -> dict:
    rec = json.loads(CHECKS.read_text()) if CHECKS.exists() else {}
    rec |= parts
    rec["rule"] = "GPC_PLAN.md §19.162: the distillation run's checks (counts of checks only)"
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
        D.frozen_schedule()
    except SystemExit as e:
        bad.append(str(e))
    if len(D.schedule()) != 864:
        bad.append("the schedule is not 864 loops")
    ren = json.loads(D.RENDERS.read_text())
    bad += [f"render differs: {x}" for x in D.check_messages(ren)]
    ctx = json.loads((GPC / "data/c2_p1_context_v1.json").read_text())["longest_first_request_4b"]["tokens"]
    if ren["longest_first_request_tokens"] > ctx:
        bad.append("a first request is longer than the context check's record")
    ck = json.loads(CHECKS.read_text()) if CHECKS.exists() else {}
    for k in ("real", "dry_train", "start_check", "container_pytest", "dry_read"):
        if not (ck.get(k) or {}).get("passes"):
            bad.append(f"the {k} check has not passed")
    lim = limits()
    if lim["runner_line"] not in RUNNER.read_text():
        bad.append("the runner's limits are not the price record's")
    if lim["usd_max"] > MAX_USD:
        bad.append(f"the maximum ${lim['usd_max']} is over ${MAX_USD}")
    if json.loads(PRICE.read_text()) != price():
        bad.append("the price record differs")
    for f in (GPC / "outputs/c2_n_train/inputs/train.jsonl", GPC / "outputs/c2_train_inputs/dpo_3b_retain.jsonl"):
        if not f.exists():
            bad.append(f"{f.name} is missing (the sync list)")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("price", "real", "dry_train", "freeze", "preflight", "limits"):
        g.add_argument("--" + f.replace("_", "-"), action="store_true")
    g.add_argument("--dry-read", type=Path)
    g.add_argument("--merge-local", type=Path)
    a = ap.parse_args()
    if a.price:
        PRICE.write_text(json.dumps(price(), indent=1) + "\n")
        print(">> d4 price:", json.dumps(price()))
    elif a.real:
        r = real()
        merge(real=r)
        print(">> d4 real:", json.dumps(r))
    elif a.dry_train:
        r = dry_train()
        merge(dry_train=r)
        print(">> d4 dry train:", json.dumps(r))
    elif a.dry_read:
        r = dry_read(a.dry_read)
        merge(dry_read=r)
        print(">> d4 dry read:", json.dumps(r))
    elif a.merge_local:
        st = json.loads((a.merge_local / "start_check.json").read_text())
        py = (a.merge_local / "pytest.txt").read_text()
        rec = merge(start_check=st, container_pytest={"summary": py.strip().splitlines()[-1],
                                                      "passes": " passed" in py and "failed" not in py})
        print(">> d4 merged:", rec["start_check"]["passes"], rec["container_pytest"])
    elif a.freeze:
        print(">> d4 frozen:", len(freeze()["sha256"]), "files")
    elif a.limits:
        print(json.dumps(limits()))
    else:
        bad = preflight()
        print(">> d4 preflight:", "ok" if not bad else bad)
        raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
