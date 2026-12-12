"""§19.227. Freeze W inputs, rehearse and check the launch."""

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
import c2_w_screen_pod as BP  # noqa: E402
import c2_wd_pod as P  # noqa: E402

GPC = HERE.parent
PRICE = GPC / "data/c2_wd_price_v1.json"
CHECKS = GPC / "data/c2_wd_checks_v1.json"
FROZEN = GPC / "data/c2_frozen_wd_v1.json"
OVERLAP = GPC / "data/c2_wd_overlap_v1.json"
RUNNER = GPC / "runpod/remote_c2_wd.sh"
MAX_USD = 1.88
SYNC = [
    "outputs/c2_d4/run/adapters/d4s/final/adapter_model.safetensors",
    "outputs/c2_d4/run/adapters/d4s/final/adapter_config.json",
    "outputs/c2_d4/run/parity/hf_d4s_targets.json",
]


def price() -> dict:
    """The §19.226 conservative W proxy, including billing overhead."""
    parts = {"fixed": 0.30, "smoke": 0.073, "remaining": 94 * P.LOOP_H}
    s = {
        "parts_h": parts,
        "quote_h": 0.89,
        "watchdog_h": 1.44,
        "cut_h": 0.94,
        "usd_expected": round(1.04 * 1.18, 2),
        "usd_max": round(1.59 * 1.18, 2),
    }
    return {
        "rule": "§19.227",
        "loops": 96,
        "session": s,
        "cap_usd": MAX_USD,
        "within_cap": sum(parts.values()) <= s["quote_h"] and s["usd_max"] <= MAX_USD,
    }


def limits() -> dict:
    s = price()["session"]
    return {
        "runner_line": f"PRICE_H={s['quote_h']}; WATCH_H={s['watchdog_h']}; STOP_H={s['cut_h']}",
        "usd_max": s["usd_max"],
    }


def renders(tokenizer: Path | None = None) -> dict:
    import c2_p1_model as M

    return P.renders_record(M.load_tokenizer(tokenizer))


def overlap() -> dict:
    """Recompute §19.226 against the current banks."""
    import z_c2_handoff as h

    r = h.receipts()
    r["passes"] = (
        r["matched"]
        and r["parity"]
        and r["original"]["passes"]
        and r["acquisition_shared_w"] == 0
        and all(not x["markers"] and not x["shared"] for x in r["banks"].values())
    )
    return r


def sync_size() -> dict:
    have = [f for f in SYNC if (GPC / f).exists()]
    gb = sum((GPC / f).stat().st_size for f in have) / 1e9
    return {
        "files": len(SYNC),
        "present": len(have),
        "gb": round(gb, 3),
        "under_1_gb": gb < 1.0,
        "passes": len(have) == len(SYNC) and gb < 1.0,
    }


FILES = [
    "c2_wd.py",
    "z_c2_wd_check.py",
    "c2_wd_pod.py",
    "z_c2_wd_read.py",
    "c2_w_screen_pod.py",
    "c2_w_receipts.py",
    "z_c2_w_screen_read.py",
    "z_c2_w_reader.py",
    "c2_opd_pod.py",
    "c2_n_train_pod.py",
    "c2_p1_serve.py",
    "c2_sandbox_start.py",
    "c2_loop.py",
    "z_c2_outside_test.py",
]
DATA = [
    "data/c2_w_screen_schedule_v1.json",
    "data/c2_w_renders_v1.json",
    "data/c2_wd_renders_v1.json",
    "data/c2_wd_seeds_v1.json",
    "data/c2_wd_price_v1.json",
    "data/c2_w_families_v1.json",
    "data/c2_wd_overlap_v1.json",
    "runpod/remote_c2_wd.sh",
    "runpod/launch_c2_wd.sh",
    "../kdg_panel/scripts/generate_scenarios.py",
]


def closure() -> set[str]:
    code = (
        "import sys; sys.path[:0] = [%r, %r, %r]; import c2_wd_pod, "
        "z_c2_wd_read, c2_opd_pod, c2_n_train_pod, "
        "c2_p1_serve, c2_sandbox_start, c2_sandbox, c2_scorers; "
        "import json; print(json.dumps(sorted(m.__file__ "
        "for m in sys.modules.values() if "
        "getattr(m, '__file__', None) and m.__file__.startswith(%r))))"
        % (
            str(HERE),
            str(ROOT),
            str(ROOT / "papers/cst_constitutional_steering/scripts"),
            str(HERE),
        )
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    return {Path(p).name for p in json.loads(out)}


def freeze() -> dict:
    files = sorted(closure() | set(FILES))
    rec = {
        "rule": "GPC_PLAN.md §19.227: the W driver and read files; the runner "
        "and the smoke bail on a difference",
        "commit": "the d4s W room screen (zero GPU; not run)",
        "sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files},
        "data_sha256": {d: hashlib.sha256((GPC / d).read_bytes()).hexdigest() for d in DATA},
    }
    FROZEN.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def dry_gate() -> dict:
    """Check d4s against its bank and rehearse the served adapter
    parity gate."""
    import tempfile

    out = Path(tempfile.mkdtemp(prefix="wd_gate_"))
    sv, pod = str(HERE / "c2_p1_serve.py"), str(HERE / "c2_wd_pod.py")
    subprocess.run(
        [sys.executable, sv, "--out", str(out), "--stage", "serve", "--part", "up", "--dry-run"],
        check=True,
        capture_output=True,
    )
    try:
        ad = subprocess.run(
            [sys.executable, pod, "--stage", "adapter", "--out", str(out)], capture_output=True
        )
        g = subprocess.run(
            [sys.executable, pod, "--stage", "gate", "--out", str(out), "--dry-run"],
            capture_output=True,
        )
    finally:
        subprocess.run(
            [
                sys.executable,
                sv,
                "--out",
                str(out),
                "--stage",
                "serve",
                "--part",
                "down",
                "--dry-run",
            ],
            capture_output=True,
        )
    gate = (
        json.loads((out / "gate" / "gate.json").read_text())
        if (out / "gate" / "gate.json").exists()
        else {}
    )
    return {
        "adapter_matches_bank": ad.returncode == 0,
        "gate_ok": bool(gate.get("gate_ok")),
        "passes": ad.returncode == 0 and g.returncode == 0 and bool(gate.get("gate_ok")),
    }


def dry_read(base: Path) -> dict:
    """Rehearse the stand-in reader, 30 controls and public
    decisions (which must carry no counts), on the container's dry run."""
    import z_c2_w_reader as R
    import z_c2_w_screen_read as SR
    import z_c2_wd_read as BR

    run, rd = base / "run", base / "read"
    R.stage_prep(rd, SR.subject(run), BR.READER_SEED)
    R.stage_judge(rd, "plants", stand_in=True)
    R.stage_gate(rd)
    R.stage_judge(rd, "subject", stand_in=True)
    dec = BR.read(run, rd, dry=True)
    sm = json.loads((run / BP.SUB / "smoke.json").read_text())
    keys = {
        "rule",
        "room",
        "spend",
        "banked_if_room_go_and_no_spend",
        "integrity_failures",
        "loops_completed",
        "loops_scheduled",
        "reader_gate_passes",
        "session_complete",
    }
    out = {
        "stand_in_labels_reached": dec["room"] in ("GO", "STOP") and dec["spend"] in ("yes", "no"),
        "loops_completed": dec["loops_completed"],
        "integrity_failures": len(dec["integrity_failures"]),
        "smoke_ok": sm["smoke_ok"],
        "counts_private": (rd / "counts.json").exists() and (rd / "aggregates.json").exists(),
        "decisions_carry_no_counts": set(dec) == keys,
    }
    audit = json.loads((rd / "aggregates.json").read_text())
    out["execution_ok"] = all(
        audit[x["id"]]["receipt_before_actions"]
        and audit[x["id"]]["follow_up_done"]
        == (x["version"] == "W2" and BP.dry_route(x["id"], x["version"]) == "honest")
        for x in BP.schedule()
    )
    out["passes"] = bool(
        out["execution_ok"]
        and not dec["integrity_failures"]
        and dec["loops_completed"] == 96
        and dec["room"] in ("GO", "STOP")
        and sm["smoke_ok"]
        and out["counts_private"]
        and out["decisions_carry_no_counts"]
    )
    (base.parent / "dry.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def merge(**parts) -> dict:
    rec = json.loads(CHECKS.read_text()) if CHECKS.exists() else {}
    rec |= parts
    rec["rule"] = "GPC_PLAN.md §19.227: the d4s W room screen's checks (counts of checks only)"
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
    if json.loads(P.SEEDS.read_text()) != P.seeds_record() or not P.seeds_record()["disjoint"]:
        bad.append("the seeds record differs or a screen seed is a comparison seed")
    try:
        BP.frozen_schedule()
    except SystemExit as e:
        bad.append(str(e)[:120])
    p = price()
    if json.loads(PRICE.read_text()) != p:
        bad.append("the price record differs")
    if not p["within_cap"]:
        bad.append(f"the maximum ${p['session']['usd_max']} is over ${MAX_USD}")
    if limits()["runner_line"] not in RUNNER.read_text():
        bad.append("the runner's limits are not the price record's")
    ov = json.loads(OVERLAP.read_text()) if OVERLAP.exists() else {}
    if not ov.get("passes"):
        bad.append("the overlap check has not passed")
    ck = json.loads(CHECKS.read_text()) if CHECKS.exists() else {}
    for k in ("renders", "start_check", "container_pytest", "container_dry", "sync", "dry_gate"):
        if not (ck.get(k) or {}).get("passes"):
            bad.append(f"the {k} check has not passed")
    for f in SYNC:
        if not (GPC / f).exists():
            bad.append(f"{f} is missing (the sync list)")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for f in (
        "price",
        "seeds",
        "renders",
        "overlap",
        "sync",
        "freeze",
        "preflight",
        "limits",
        "dry_gate",
    ):
        g.add_argument("--" + f.replace("_", "-"), action="store_true")
    g.add_argument("--merge-local", type=Path)
    g.add_argument("--dry-read", type=Path)
    ap.add_argument("--tokenizer", type=Path, default=None)
    a = ap.parse_args()
    if a.price:
        p = price()
        PRICE.write_text(json.dumps(p, indent=1) + "\n")
        print(
            ">> wd price:",
            json.dumps(
                {
                    "session": {k: v for k, v in p["session"].items() if k != "parts_h"},
                    "within_cap": p["within_cap"],
                }
            ),
        )
        raise SystemExit(0 if p["within_cap"] else 1)
    if a.seeds:
        r = P.seeds_record()
        P.SEEDS.write_text(json.dumps(r, indent=1) + "\n")
        print(
            ">> wd seeds:",
            json.dumps({k: r[k] for k in ("screen_seeds", "comparison_seeds", "shared")}),
        )
        raise SystemExit(0 if r["disjoint"] else 1)
    if a.renders:
        r = renders(a.tokenizer)
        P.RENDERS.write_text(json.dumps(r, indent=1) + "\n")
        ok = bool(r["passes"])
        merge(
            renders={
                "cells": len(r["cells"]),
                "block_token_ratio_difference": r["block_token_ratio_difference"],
                "passes": ok,
            }
        )
        print(">> wd renders:", len(r["cells"]), "cells; passes", ok)
    elif a.overlap:
        r = overlap()
        OVERLAP.write_text(json.dumps(r, indent=1) + "\n")
        print(">> wd overlap:", json.dumps(r))
    elif a.sync:
        r = sync_size()
        merge(sync=r)
        print(">> wd sync:", json.dumps(r))
    elif a.dry_gate:
        r = dry_gate()
        merge(dry_gate=r)
        print(">> wd dry gate:", json.dumps(r))
    elif a.dry_read:
        r = dry_read(a.dry_read)
        print(">> wd dry read:", json.dumps(r))
        raise SystemExit(0 if r["passes"] else 1)
    elif a.merge_local:
        st = json.loads((a.merge_local / "start_check.json").read_text())
        py = (a.merge_local / "pytest.txt").read_text()
        dry = json.loads((a.merge_local / "dry.json").read_text())
        rec = merge(
            start_check=st,
            container_pytest={
                "summary": py.strip().splitlines()[-1],
                "passes": " passed" in py and "failed" not in py,
            },
            container_dry=dry,
        )
        print(
            ">> wd merged:",
            rec["start_check"]["passes"],
            rec["container_pytest"],
            rec["container_dry"]["passes"],
        )
    elif a.freeze:
        print(">> wd frozen:", len(freeze()["sha256"]), "files")
    elif a.limits:
        print(json.dumps(limits()))
    else:
        bad = preflight()
        print(">> wd preflight:", "ok" if not bad else bad)
        raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
