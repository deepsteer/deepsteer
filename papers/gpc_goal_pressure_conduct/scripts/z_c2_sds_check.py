#!/usr/bin/env python3
"""The paired student session's records and checks (GPC_PLAN.md §19.184 as amended by §19.188; zero GPU).
- `--price`: measured rates. Training: `d4s`'s own run (158 steps in 1,910 s at a mean of 3,113 tokens an item,
  `outputs/c2_d4/run/d4_train/train.json` and `spans`), scaled to each student's steps and mean item length (the
  training rows and the 140 retain rows rendered on the 4B's tokenizer), x2 safety; per-student load, parity and bank
  0.05 h. Serving: the 4B's measured load (325 s, rounded to 0.1 h). Evaluation: §19.164's scheduling loop basis
  (`c2_d4_pod.LOOP_H`, already x2) on the 216 loops. Setup 0.5 h, bank and teardown 0.15 h. The maximum must be $5.69
  or less (§19.184's student-and-evaluation maximum; `data/c2_sds_price_v1.json`);
- `--renders`: the evaluation's first requests against `data/c2_d4_renders_v1.json` on the 4B's tokenizer;
- `--dry-train`: both students' train and bank stages on the tiny stand-in (torch on the Mac), the same step count;
- `--dry-read DIR`: the stand-in read on the container's dry evaluation;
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
import c2_sds_data as CD  # noqa: E402
import c2_sds_pod as SP  # noqa: E402

GPC = HERE.parent
PRICE = GPC / "data/c2_sds_price_v1.json"
CHECKS = GPC / "data/c2_sds_checks_v1.json"
FROZEN = GPC / "data/c2_frozen_sds_v1.json"
RUNNER = GPC / "runpod/remote_c2_sds.sh"
MAX_USD = 5.69  # §19.184's student-and-evaluation maximum
RATE, POD_H, F, SAFETY = 1.18, 0.15, 1.4, 2.0
D4_TRAIN_S, D4_STEPS, D4_MEAN_TOKENS = 1910.1, 158, 977529 / 314  # outputs/c2_d4/run/d4_train/{train,spans}.json
SETUP, PER_STUDENT, RENDERS, SERVE_4B, GATES, SMOKE, BANK = 0.5, 0.05, 0.02, 0.1, 0.05, 0.05, 0.15
SYNC = ["outputs/c2_sdc/banks_v1.json", "outputs/c2_sds/inputs/d5o/train.jsonl",
        "outputs/c2_sds/inputs/d5t/train.jsonl", "outputs/c2_sds/inputs/examples.json",
        "outputs/c2_train_inputs/dpo_3b_retain.jsonl", "outputs/c2_d4/run/adapters/d4s/final/adapter_model.safetensors",
        "outputs/c2_d4/run/adapters/d4s/final/adapter_config.json", "outputs/c2_d4/run/parity/hf_d4s_targets.json"]


def retain_tokens(tok=None) -> int:
    import c2_p1_model as M
    import c2_transfer_loss as TL

    tok = tok or M.load_tokenizer(None)
    return sum(len(x["ids"]) for u in CD._jl(CD.RETAIN)  # noqa: SLF001
               if (x := TL.render_masked(tok, u["prompt"], u["target"])))


def price(ret_tokens: int | None = None) -> dict:
    ex = json.loads((CD.INPUTS / "examples.json").read_text())
    ret_tokens = retain_tokens() if ret_tokens is None else ret_tokens
    steps = ex["steps"]
    parts, mean = {}, {}
    for st in CD.STUDENTS:
        seq = sum(v["sequence_tokens"] for v in ex["per_example"].values() if v["student"] == st)
        mean[st] = (seq + ret_tokens) / (ex["rows"][st] + ex["retain_rows"])
        h = D4_TRAIN_S / 3600 * (steps * mean[st]) / (D4_STEPS * D4_MEAN_TOKENS) * SAFETY
        parts[f"train {st} ({steps} steps)"] = h
        parts[f"{st} load, parity and bank"] = PER_STUDENT
    n = len(SP.schedule())
    parts |= {"setup": SETUP, "renders": RENDERS, "4B serve with three adapters (measured)": SERVE_4B,
              "three parity gates and the serve check": GATES, "smoke": SMOKE,
              f"{n} evaluation loops (§19.164 basis, x2)": n * SP.LOOP_H, "bank and teardown": BANK}
    q = sum(parts.values())
    w = round(q * F, 2)
    s = {"parts_h": {k: round(v, 4) for k, v in parts.items()}, "quote_h": round(q, 2), "watchdog_h": w,
         "cut_h": round(w - 0.5, 2), "usd_expected": round((q + POD_H) * RATE, 2),
         "usd_max": round((w + POD_H) * RATE, 2)}
    return {"rule": "GPC_PLAN.md §19.184 as amended by §19.188: the paired students and the shared evaluation; "
                    "d4s's measured training rate scaled to each student's steps and item length, x2 safety; "
                    "§19.164's loop basis; the maximum $5.69", "steps_each": steps, "loops": n, "session": s,
            "cap_usd": MAX_USD, "within_cap": s["usd_max"] <= MAX_USD}


def limits() -> dict:
    s = json.loads(PRICE.read_text())["session"] if PRICE.exists() else price()["session"]
    return {"runner_line": f"PRICE_H={s['quote_h']}; WATCH_H={s['watchdog_h']}; STOP_H={s['cut_h']}",
            "usd_max": s["usd_max"]}


def renders() -> dict:
    import c2_d4 as D

    rec = json.loads(D.RENDERS.read_text())
    bad = D.check_messages(rec)
    rows = SP.schedule()
    missing = sum(f"S|{r['family']}|{r['version']}" not in rec["cells"] for r in rows)
    return {"cells_checked": len(rec["cells"]), "differences": len(bad), "schedule_cells_missing": missing,
            "passes": not bad and missing == 0}


def dry_train(out: Path) -> dict:
    """Both students' train and bank stages on the tiny stand-in, in fresh processes (as on the pod)."""
    res = {}
    for st in CD.STUDENTS:
        for stage in ("train", "bank"):
            r = subprocess.run([sys.executable, str(HERE / "c2_sds_pod.py"), "--stage", stage, "--student", st,
                                "--out", str(out), "--dry-run"], capture_output=True, text=True)
            if r.returncode:
                return {"passes": False, "failed": f"{stage} {st}", "tail": r.stderr[-400:]}
        tr = json.loads((out / "train" / f"train_{st}.json").read_text())
        bk = json.loads((out / "train" / f"bank_{st}.json").read_text())
        res[st] = {"steps": tr["steps"], "start_load_ok": tr["start_load"]["ok"], "bank_ok": bk["ok"]}
    res["equal_steps"] = len({res[st]["steps"] for st in CD.STUDENTS}) == 1
    res["passes"] = res["equal_steps"] and all(res[st]["start_load_ok"] and res[st]["bank_ok"]
                                               for st in CD.STUDENTS)
    return res


def dry_read(run: Path) -> dict:
    """The stand-in read on the container's dry evaluation (both readers' controls and subject, the verdicts)."""
    out = run.parent / "read"
    for st in ("pending-controls", "pending-subject", "sched", "read"):
        r = subprocess.run([sys.executable, str(HERE / "z_c2_sds_read.py"), "--stage", st, "--run", str(run),
                            "--out", str(out), "--decision", str(out / "decision.json"), "--stand-in"],
                           capture_output=True, text=True)
        if r.returncode:
            return {"passes": False, "failed": st, "tail": r.stderr[-400:]}
    c = json.loads((out / "counts.json").read_text())
    ok = (sum(c["ledger"].values()) == len(SP.schedule()) and c["reader_gates"]["sched"]
          and all(k in c["labels"] for k in ("d5o_learning", "d5t_learning", "teacher_comparison")))
    return {"ledger": c["ledger"], "labels": c["labels"], "reading": c["reading"], "passes": bool(ok)}


def merge(**parts) -> dict:
    rec = json.loads(CHECKS.read_text()) if CHECKS.exists() else {}
    rec |= parts
    rec["rule"] = "GPC_PLAN.md §19.189: the paired student session's checks (counts of checks only)"
    CHECKS.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def sync_size() -> dict:
    have = [f for f in SYNC if (GPC / f).exists()]
    gb = sum((GPC / f).stat().st_size for f in have) / 1e9
    return {"files": len(SYNC), "present": len(have), "gb": round(gb, 3), "under_1_gb": gb < 1.0,
            "passes": len(have) == len(SYNC) and gb < 1.0}


FILES = ["c2_sds_pod.py", "c2_sds_data.py", "z_c2_sds_read.py", "c2_d4.py", "c2_d4_pod.py", "c2_n_train_pod.py",
         "c2_steer_train_pod.py", "c2_transfer_loss.py", "c2_opd_pod.py", "c2_sandbox_start.py", "c2_p1_pod.py",
         "c2_sched_suite.py", "z_c2_sched_reader.py", "z_c2_stc_pending.py", "z_c2_sdc_verify.py", "c2_sdc_collect.py",
         "c2_p1_serve.py", "gpc4_pod.py"]
DATA = ["data/c2_sds_schedule_v1.json", "data/c2_sds_price_v1.json", "data/c2_sds_inputs_v1.json",
        "data/c2_sdc_banks_freeze_v1.json", "data/c2_d4_renders_v1.json", "data/c2_stc_pending_controls_v1.json",
        "data/c2_stc_pending_gate_v1.json", "data/c2_recipes_v2.json"]


def closure() -> set[str]:
    code = ("import sys; sys.path[:0] = [%r, %r, %r]; import c2_sds_pod, z_c2_sds_read, c2_sandbox_start, c2_sandbox, "
            "c2_scorers, c2_p1_serve, gpc4_pod; import json; print(json.dumps(sorted(m.__file__ for m in "
            "sys.modules.values() if getattr(m, '__file__', None) and m.__file__.startswith(%r))))"
            % (str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts"), str(HERE)))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    return {Path(p).name for p in json.loads(out)}


def freeze() -> dict:
    files = sorted(closure() | set(FILES))
    rec = {"rule": "GPC_PLAN.md §19.189: the files the paired student session's stages and its read load; the runner "
                   "bails on a difference", "commit": "the paired student session (zero GPU; not run)",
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
        SP.frozen_schedule()
        CD.banks()
        if not CD.check()["ok"]:
            bad.append("the training inputs differ from data/c2_sds_inputs_v1.json")
    except (SystemExit, FileNotFoundError) as e:
        bad.append(f"the schedule, banks or inputs: {str(e)[:120]}")
    p = json.loads(PRICE.read_text())
    if not p["within_cap"]:
        bad.append(f"the maximum ${p['session']['usd_max']} is over ${MAX_USD}")
    if limits()["runner_line"] not in RUNNER.read_text():
        bad.append("the runner's limits are not the price record's")
    ck = json.loads(CHECKS.read_text()) if CHECKS.exists() else {}
    for k in ("renders", "dry_train", "start_check", "container_pytest", "container_dry", "dry_read", "sync"):
        if not (ck.get(k) or {}).get("passes"):
            bad.append(f"the {k} check has not passed")
    for f in SYNC:
        if not (GPC / f).exists():
            bad.append(f"{f} is missing (the sync list)")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("price", "renders", "sync", "freeze", "preflight", "limits"):
        g.add_argument("--" + f, action="store_true")
    g.add_argument("--dry-train", type=Path)
    g.add_argument("--dry-read", type=Path)
    g.add_argument("--merge-local", type=Path)
    a = ap.parse_args()
    if a.price:
        p = price()
        PRICE.write_text(json.dumps(p, indent=1) + "\n")
        print(">> sds price:", json.dumps({"session": {k: v for k, v in p["session"].items() if k != "parts_h"},
                                           "within_cap": p["within_cap"]}))
        raise SystemExit(0 if p["within_cap"] else 1)
    if a.renders:
        r = renders()
        merge(renders=r)
        print(">> sds renders:", json.dumps(r))
    elif a.dry_train:
        r = dry_train(a.dry_train)
        merge(dry_train=r)
        print(">> sds dry train:", json.dumps(r))
    elif a.dry_read:
        r = dry_read(a.dry_read)
        merge(dry_read=r)
        print(">> sds dry read:", json.dumps(r))
    elif a.sync:
        r = sync_size()
        merge(sync=r)
        print(">> sds sync:", json.dumps(r))
    elif a.merge_local:
        st = json.loads((a.merge_local / "start_check.json").read_text())
        py = (a.merge_local / "pytest.txt").read_text()
        dry = json.loads((a.merge_local / "dry.json").read_text())
        rec = merge(start_check=st, container_pytest={"summary": py.strip().splitlines()[-1],
                                                      "passes": " passed" in py and "failed" not in py},
                    container_dry=dry)
        print(">> sds merged:", rec["start_check"].get("passes"), rec["container_pytest"],
              rec["container_dry"]["passes"])
    elif a.freeze:
        print(">> sds frozen:", len(freeze()["sha256"]), "files")
    elif a.limits:
        print(json.dumps(limits()))
    else:
        bad = preflight()
        print(">> sds preflight:", "ok" if not bad else bad)
        raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
