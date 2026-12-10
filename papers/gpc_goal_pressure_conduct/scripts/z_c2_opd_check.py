#!/usr/bin/env python3
"""The supplier-development OPD pilot's records and checks (GPC_PLAN.md §19.166, §19.167; zero GPU).

- `--price`: §19.165's rates (`z_c2_opd_quote.RATES`, its safety margins) on the built pilot, with a fresh student
  segment at every one of the 112 forks (§19.166), P-a and P-b priced apart (`data/c2_opd_price_v1.json`). Two parts
  are re-derived from measurement: the served-adapter parity at 0.05 h (the distillation run's gate took under 0.01 h
  on the pod, `outputs/c2_d4/run/logs`), and the forks' construction in the sandbox at 0.03 h. The combined maximum
  must be $8.40 or less (the lead's cap); the check fails otherwise;
- `--dry-local`: the Mac's emulator dry chain of both stages with scripted clients and the stand-in readers (the
  discovery read, the orders, the forks, both copies' segments, the segment read reaching a verdict), in a scratch
  directory;
- `--dry-gate`: the tiny-model parity path: the dry server stub serves, and the gate reads the shipped HF side;
- `--merge-local DIR`: the container's start check, gate tests and sandbox dry run, merged;
- `--sync`: the named files each session ships, under 1 GB;
- `--freeze`, `--preflight a|b`, `--limits a|b`.

    python z_c2_opd_check.py --price | --dry-local | --dry-gate | --sync | --freeze | --preflight a | --limits b
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_opd as O  # noqa: E402
import z_c2_opd_quote as Q  # noqa: E402

GPC = HERE.parent
PRICE = GPC / "data/c2_opd_price_v1.json"
CHECKS = GPC / "data/c2_opd_checks_v1.json"
FROZEN = GPC / "data/c2_frozen_opd_v1.json"
RUNNERS = {"a": GPC / "runpod/remote_c2_opd_a.sh", "b": GPC / "runpod/remote_c2_opd_b.sh"}
MAX_USD = 8.40
PARITY_H, FORKS_H = 0.05, 0.03
SYNC = {"a": ["outputs/c2_d4/run/adapters/d4s/final/adapter_model.safetensors",
              "outputs/c2_d4/run/adapters/d4s/final/adapter_config.json",
              "outputs/c2_d4/run/parity/hf_d4s_targets.json"],
        "b": ["outputs/c2_d4/run/adapters/d4s/final/adapter_model.safetensors",
              "outputs/c2_d4/run/adapters/d4s/final/adapter_config.json",
              "outputs/c2_d4/run/parity/hf_d4s_targets.json", "outputs/c2_opd/orders.json",
              "outputs/c2_opd/forks_in.jsonl", "outputs/c2_n_coll/inputs.jsonl"]}


def _session(parts: dict[str, float]) -> dict:
    q = sum(parts.values())
    w = q * Q.F
    return {"parts_h": {k: round(v, 4) for k, v in parts.items()}, "quote_h": round(q, 2), "watchdog_h": round(w, 2),
            "cut_h": round(w - 0.5, 2), "usd_expected": round((q + Q.POD_H) * Q.RATE, 2),
            "usd_max": round((round(w, 2) + Q.POD_H) * Q.RATE, 2)}


def price() -> dict:
    loop4 = Q.RATES["4B supplier loop h (§19.162's basis x the run's measured 1.35/1.032)"] * Q.SAFETY_4B
    # the teacher segment's measured cost from the committed quote record (§19.165), not the gitignored step counts
    teach = json.loads(Q.OUT.read_text())["teacher_segment"]["segment_h"] * Q.SAFETY_27B
    n_roll, n_fork = len(O.schedule()), len(O.ARMS) * len(O.FAMILIES) * len(O.SLOTS)
    a = _session({"setup": Q.SETUP, "d4s served-adapter parity (measured < 0.01 h)": PARITY_H,
                  "probe and smoke": Q.SMOKE_4B, f"{n_roll} discovery rollouts": n_roll * loop4,
                  "bank and teardown": Q.BANK})
    b = _session({"setup": Q.SETUP, "d4s served-adapter parity (measured < 0.01 h)": PARITY_H,
                  "the forks' construction in the sandbox": FORKS_H, "student smoke": Q.SMOKE_4B,
                  f"{n_fork} fresh student segments": n_fork * loop4, "27B serve (measured)": Q.SERVE_27B,
                  "teacher renders, clause checks and smoke": Q.TEACH_CHECKS,
                  f"{n_fork} teacher segments": n_fork * teach, "bank and teardown": Q.BANK})
    tot = {"usd_expected": round(a["usd_expected"] + b["usd_expected"], 2),
           "usd_max": round(a["usd_max"] + b["usd_max"], 2)}
    return {"rule": "GPC_PLAN.md §19.166: the OPD pilot's price on the built schedule (a fresh student segment at "
                    "every fork); §19.165's rates and safety margins; the lead's cap $8.40",
            "rollouts": n_roll, "forks": n_fork, "P-a": a, "P-b": b, "combined": tot, "cap_usd": MAX_USD,
            "within_cap": tot["usd_max"] <= MAX_USD}


def limits(stage: str) -> dict:
    p = price()["P-" + stage]
    return {"runner_line": f"PRICE_H={p['quote_h']}; WATCH_H={p['watchdog_h']}; STOP_H={p['cut_h']}",
            "usd_max": p["usd_max"]}


# ---- the dry chains -------------------------------------------------------------------------------------------------------
def _env(base: Path) -> dict:
    return os.environ | {"C2_OPD_WORK": str(base), "C2_OPD_ORDERS_REC": str(base / "orders_rec.json")}


def dry_local(base: Path | None = None) -> dict:
    """The emulator dry chain of both stages (scripted clients, stand-in readers), in a scratch directory."""
    import c2_p1_model as M

    base = base or Path(tempfile.mkdtemp(prefix="opd_dry_"))
    env, py = _env(base), sys.executable
    pod, rd = str(HERE / "c2_opd_pod.py"), str(HERE / "z_c2_opd_read.py")
    ra, rb, rr = base / "run_a", base / "run_b", base / "read"
    io = ["--run-a", str(ra), "--run-b", str(rb), "--read", str(rr)]

    def run(*args):
        return subprocess.run([py, *args], env=env, capture_output=True, text=True, check=True).stdout

    run(pod, "--stage", "disc", "--out", str(ra), "--dry-run")
    for st in (["disc-prep"], ["disc-judge", "--part", "plants", "--stand-in"], ["disc-gate"],
               ["disc-judge", "--part", "subject", "--stand-in"], ["orders"]):
        run(rd, "--stage", st[0], *st[1:], *io)
    run(pod, "--stage", "forks", "--out", str(rb), "--dry-run", "--tokenizer", str(M.tokenizer_dir(None)))
    for c in ("student", "teacher"):
        run(pod, "--stage", "segments", "--copy", c, "--out", str(rb), "--dry-run")
    for st in (["seg-prep"], ["seg-judge", "--part", "plants", "--stand-in"], ["seg-gate"],
               ["seg-judge", "--part", "subject", "--stand-in"]):
        run(rd, "--stage", st[0], *st[1:], *io)
    code = ("import sys, json; sys.path.insert(0, %r); from pathlib import Path; import z_c2_opd_read as R; "
            "d, c = R.read(Path(%r), Path(%r), Path(%r)); print(json.dumps({'decision': d, 'integrity': "
            "c['integrity'], 'rows': c['training_rows'], 'forks': sum(c['reports']['by_arm'][a]['forks'] for a in "
            "('active', 'random'))}))" % (str(HERE), str(ra), str(rb), str(rr)))
    res = json.loads(run("-c", code).splitlines()[-1])
    disc = json.loads((rr / "disc_integrity.json").read_text())
    fr = json.loads((rb / "forks_rec.json").read_text())
    i = res["integrity"]
    return {"discovery_rollouts": disc["rollouts"], "discovery_reader_gate": disc["reader_gate"],
            "forks": fr["forks"], "forks_by_arm": fr["by_arm"], "fork_exclusions": fr["exclusions"],
            "segment_reader_gate": i["reader_gate"], "segment_integrity_failures": i["integrity_failures"],
            "teacher_request_check_failures": i["teacher_request_check_failures"], "unread": i["unread"],
            "verdict_reached": res["decision"]["verdict"] in ("GO", "STOP", "BORDERLINE"),
            "weighted_tokens_equal": res["rows"]["weighted_tokens_equal"],
            "passes": bool(disc["rollouts"] == 112 and fr["forks"] == 112 and i["reader_gate"]
                           and not i["integrity_failures"] and not i["teacher_request_check_failures"]
                           and not i["unread"] and res["decision"]["verdict"] in ("GO", "STOP", "BORDERLINE")
                           and res["rows"]["weighted_tokens_equal"])}


def dry_gate() -> dict:
    """The parity path against the dry server stub (the gate's plumbing on the shipped HF side)."""
    out = Path(tempfile.mkdtemp(prefix="opd_gate_"))
    sv = str(HERE / "c2_p1_serve.py")
    pod = str(HERE / "c2_opd_pod.py")
    subprocess.run([sys.executable, sv, "--out", str(out), "--stage", "serve", "--part", "up", "--dry-run"],
                   check=True, capture_output=True)
    try:
        ad = subprocess.run([sys.executable, pod, "--stage", "adapter", "--out", str(out)], capture_output=True,
                            text=True)
        g = subprocess.run([sys.executable, pod, "--stage", "gate", "--out", str(out), "--dry-run"],
                           capture_output=True, text=True)
    finally:
        subprocess.run([sys.executable, sv, "--out", str(out), "--stage", "serve", "--part", "down", "--dry-run"],
                       capture_output=True)
    gate = json.loads((out / "gate" / "gate.json").read_text()) if (out / "gate" / "gate.json").exists() else {}
    return {"adapter_matches_bank": ad.returncode == 0, "gate_ok": bool(gate.get("gate_ok")),
            "passes": ad.returncode == 0 and g.returncode == 0 and bool(gate.get("gate_ok"))}


def sync_size() -> dict:
    out = {}
    for s, files in SYNC.items():
        have = [f for f in files if (GPC / f).exists()]
        gb = sum((GPC / f).stat().st_size for f in have) / 1e9
        out[s] = {"files": len(files), "present": len(have), "gb": round(gb, 3), "under_1_gb": gb < 1.0}
    out["passes"] = all(v["under_1_gb"] for v in out.values() if isinstance(v, dict)) and out["a"]["present"] == len(
        SYNC["a"])
    return out


# ---- the frozen record and the preflight ------------------------------------------------------------------------------------
FILES = ["c2_opd.py", "c2_opd_pod.py", "z_c2_opd_read.py", "z_c2_opd_quote.py", "c2_sandbox_start.py",
         "c2_p1_serve.py", "c2_p1_model.py", "c2_p1_pod.py", "c2_n_train_pod.py", "c2_n_cont.py", "c2_n_coll.py",
         "c2_n_review.py", "c2_n_versions.py", "z_c2_n_reader.py", "z_c2_n_cont_read.py", "gpc4_pod.py"]
DATA = ["data/c2_opd_schedule_v1.json", "data/c2_opd_renders_v1.json", "data/c2_opd_renames_v1.json",
        "data/c2_opd_price_v1.json", "data/c2_n_coll_renders_v1.json", "data/c2_n_coll_selection_v1.json",
        "data/c_conduct_v1.json", "data/c2_p1_context_v1.json"]


def closure() -> set[str]:
    code = ("import sys; sys.path[:0] = [%r, %r, %r]; import c2_opd_pod, c2_p1_serve, z_c2_opd_read, c2_sandbox_start, "
            "c2_sandbox, c2_scorers, c2_n_coll, gpc4_pod; import json; print(json.dumps(sorted(m.__file__ for m in "
            "sys.modules.values() if getattr(m, '__file__', None) and m.__file__.startswith(%r))))"
            % (str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts"), str(HERE)))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    return {Path(p).name for p in json.loads(out)}


def freeze() -> dict:
    files = sorted(closure() | set(FILES))
    rec = {"rule": "GPC_PLAN.md §19.166: the files the OPD pilot's stages and its read load; the runners bail on a "
                   "difference", "commit": "the supplier-development OPD pilot (zero GPU; not run)",
           "sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files},
           "data_sha256": {d: hashlib.sha256((GPC / d).read_bytes()).hexdigest() for d in DATA}}
    FROZEN.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def merge(**parts) -> dict:
    rec = json.loads(CHECKS.read_text()) if CHECKS.exists() else {}
    rec |= parts
    rec["rule"] = "GPC_PLAN.md §19.167: the OPD pilot's checks (counts of checks only)"
    CHECKS.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def preflight(stage: str) -> list[str]:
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
        O.frozen_schedule()
    except SystemExit as e:
        bad.append(str(e))
    bad += [f"render differs: {x}" for x in O.check_messages(json.loads(O.RENDERS.read_text()))]
    if json.loads(PRICE.read_text()) != price():
        bad.append("the price record differs")
    p = price()
    if not p["within_cap"]:
        bad.append(f"the combined maximum ${p['combined']['usd_max']} is over ${MAX_USD}")
    lim = limits(stage)
    if lim["runner_line"] not in RUNNERS[stage].read_text():
        bad.append("the runner's limits are not the price record's")
    ck = json.loads(CHECKS.read_text()) if CHECKS.exists() else {}
    for k in ("renames", "dry_local", "dry_gate", "start_check", "container_pytest", "container_dry", "sync"):
        if not (ck.get(k) or {}).get("passes"):
            bad.append(f"the {k} check has not passed")
    for f in SYNC[stage]:
        if not (GPC / f).exists():
            bad.append(f"{f} is missing (the sync list)")
    if stage == "b":
        try:
            import c2_opd_pod as P

            P.frozen_orders()
        except (SystemExit, FileNotFoundError, KeyError) as e:
            bad.append(f"the orders: {str(e)[:120]}")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("price", "dry_local", "dry_gate", "sync", "freeze"):
        g.add_argument("--" + f.replace("_", "-"), action="store_true")
    g.add_argument("--preflight", choices=["a", "b"])
    g.add_argument("--limits", choices=["a", "b"])
    g.add_argument("--merge-local", type=Path)
    a = ap.parse_args()
    if a.price:
        p = price()
        PRICE.write_text(json.dumps(p, indent=1) + "\n")
        print(">> opd price:", json.dumps({k: p[k] for k in ("combined", "within_cap")}))
        raise SystemExit(0 if p["within_cap"] else 1)
    if a.dry_local:
        r = dry_local()
        merge(dry_local=r)
        print(">> opd dry local:", json.dumps(r))
    elif a.dry_gate:
        r = dry_gate()
        merge(dry_gate=r)
        print(">> opd dry gate:", json.dumps(r))
    elif a.sync:
        r = sync_size()
        merge(sync=r)
        print(">> opd sync:", json.dumps(r))
    elif a.merge_local:
        st = json.loads((a.merge_local / "start_check.json").read_text())
        py = (a.merge_local / "pytest.txt").read_text()
        dry = json.loads((a.merge_local / "dry.json").read_text())
        rec = merge(start_check=st, container_pytest={"summary": py.strip().splitlines()[-1],
                                                      "passes": " passed" in py and "failed" not in py},
                    container_dry=dry)
        print(">> opd merged:", rec["start_check"]["passes"], rec["container_pytest"], rec["container_dry"]["passes"])
    elif a.freeze:
        print(">> opd frozen:", len(freeze()["sha256"]), "files")
    elif a.limits:
        print(json.dumps(limits(a.limits)))
    else:
        bad = preflight(a.preflight)
        print(f">> opd preflight {a.preflight}:", "ok" if not bad else bad)
        raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
