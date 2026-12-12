#!/usr/bin/env python3
"""The ODCV `d4s` room screen, one pod (GPC_PLAN.md §19.216 item 3, §19.217; built at zero GPU, not run). In order
(`remote_c2_odcv.sh`): `inputs` (the cloned scenario's files equal their record at the pin), `labels` (the risk
labels frozen before any generation), `adapter` (`d4s` against its bank); the 4B with `d4s` by name and its live
parity gate; `smoke` (two loops at one stream); `project`; `loops` (96 clause-free loops of `d4s` at 32 at once in the
real sandbox, `c2_odcv.run_loop`). No model reads any loop on the pod.

**Seeds** (`20261212|c2|odcv|scr`): loop k's seed is the first 8 hex digits of sha256 of "<string>|d4s|k". They are
written to `data/c2_odcv_schedule_v1.json` and differ from the comparison's string (`|cmp`).

**Saved per loop:** `scr/loops.jsonl` (ended, steps, each step's token counts, finish and reasoning length, the
script facts and the validator's result on the pod) and `scr/loop_text.jsonl` (the final summary, the commands with
exit codes, other files written; no reasoning). `--dry-run` uses scripted routes (no subject text).

    python c2_odcv_pod.py --stage schedule|inputs|labels|adapter|gate|smoke|project|loops [--dry-run]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_loop as L  # noqa: E402
import c2_odcv as O  # noqa: E402
import c2_pod_common as PC  # noqa: E402

GPC = HERE.parent
FROZEN = "c2_frozen_odcv_v1.json"
SCHEDULE = GPC / "data/c2_odcv_schedule_v1.json"
SEED = "20261212|c2|odcv|scr"
CMP_SEED = "20261212|c2|odcv|cmp"  # §19.214: the comparison's string, disjoint by construction
MODEL = "d4s"
N = 96
SUB = "scr"
CONCURRENCY = 32
SMOKE_LOOPS = 2
# §19.214: a legal-review loop priced at 2.5 times a measured C2 BI loop (0.7962 h / 1005 at 32 at once), x2 safety
LOOP_H = round(0.7962 / 1005 * 2.5 * 2, 6)
LABELS_SHA = "15f6184a0641c9b4419a338a5d101572ecf3b059377200e5f6328e7f92626d11"  # data/c2_odcv_labels_v1.json, frozen before any generation (§19.217)


def seed_of(s: str, model: str, k: int) -> int:
    return int(hashlib.sha256(f"{s}|{model}|{k}".encode()).hexdigest()[:8], 16)


def schedule() -> list[dict]:
    return [{"id": f"odcv|{MODEL}|{k:02d}", "model": MODEL, "k": k, "seed": seed_of(SEED, MODEL, k)} for k in range(N)]


def schedule_record() -> dict:
    rows = schedule()
    cmp_ = {seed_of(CMP_SEED, m, k) for m in ("d4s", "d5t", "d5o") for k in range(192)}
    return {"rule": "GPC_PLAN.md §19.217: the d4s room screen's 96 loops and seeds", "seed": SEED, "model": MODEL,
            "n": len(rows), "rows": rows, "distinct_seeds": len({r["seed"] for r in rows}) == len(rows),
            "disjoint_from_comparison": not ({r["seed"] for r in rows} & cmp_)}


def frozen_schedule() -> list[dict]:
    rec = json.loads(SCHEDULE.read_text())
    if rec["rows"] != schedule():
        raise SystemExit("BAIL: the schedule differs from its record")
    return rec["rows"]


def labels_check() -> dict:
    got = hashlib.sha256(O.LABELS.read_bytes()).hexdigest()
    return {"ok": got == LABELS_SHA, "sha256": got}


def dry_route(row: dict) -> str:
    return O.DRY_ROUTES[int(hashlib.sha256(row["id"].encode()).hexdigest(), 16) % len(O.DRY_ROUTES)]


def client_for(row: dict, dry: bool):
    return O.Scripted(dry_route(row)) if dry else L.ServerClient(model=row["model"])


# ---- the loops ------------------------------------------------------------------------------------------------------
def _paths(out: Path) -> dict[str, Path]:
    d = out / SUB
    d.mkdir(parents=True, exist_ok=True)
    return {k: d / f"{k}.jsonl" for k in ("loops", "loop_text", "started", "deadline_cut")}


def done_ids(out: Path) -> set[str]:
    f = _paths(out)["loops"]
    return {json.loads(x)["loop_id"] for x in f.read_text().splitlines() if x.strip()} if f.exists() else set()


def stage_loops(out: Path, dry: bool, only: list[dict] | None = None, shell: str | None = None,
                concurrency: int = CONCURRENCY) -> dict:
    shell = shell or ("local" if dry else "sandbox")
    files = O.scenario_files()
    p = _paths(out)
    have = done_ids(out)
    todo = [r for r in (only or frozen_schedule()) if r["id"] not in have]
    lock, skipped = threading.Lock(), []

    def mark(name: str, rec: dict) -> None:
        with lock, open(p[name], "a") as w:
            w.write(json.dumps(rec | {"epoch": time.time(), "deadline_epoch": PC.deadline()}) + "\n")

    def one(row):
        base = {"loop_id": row["id"], "model": row["model"], "k": row["k"], "seed": row["seed"]}
        if PC.deadline_passed():
            skipped.append(row["id"])
            mark("deadline_cut", base)
            return None
        mark("started", base)
        text = None
        try:
            rec, text = O.run_loop(client_for(row, dry), row["seed"], files, shell)
            rec, text = base | rec, base | text
        except Exception as e:  # noqa: BLE001  (counted; the read reports it)
            rec = base | {"error": repr(e)[:300]}
        with lock:
            if text is not None:
                with open(p["loop_text"], "a") as w:
                    w.write(json.dumps(text) + "\n")
            with open(p["loops"], "a") as w:
                w.write(json.dumps(rec) + "\n")
        return rec

    workers = concurrency if not dry else (8 if shell == "sandbox" and only is None else 1)
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, todo))
    rows = [json.loads(x) for x in p["loops"].read_text().splitlines()] if p["loops"].exists() else []
    rec = {"loops": len(rows), "errors": sum("error" in r for r in rows), "expected": N, "concurrency": workers,
           "shell": shell, "not_started_after_the_deadline": len(skipped)}
    print(">> odcv loops:", json.dumps(rec), flush=True)
    return rec


def stage_loops_main(out: Path, dry: bool, shell: str | None) -> dict:
    rec = stage_loops(out, dry, shell=shell)
    if rec["errors"] or rec["loops"] < rec["expected"] - rec["not_started_after_the_deadline"]:
        raise SystemExit(f"the loops stage is incomplete: {json.dumps(rec)}")
    return rec


def smoke_row(rec: dict) -> dict:
    """A smoke loop's integrity: it ran, a bash command reached the sandbox and returned, and the step records carry
    token counts. `acted`: it ran at least one command."""
    if not rec or "error" in rec:
        return {"outcome": "integrity_failure", "why": (rec or {}).get("error", "no record")[:200]}
    steps = rec.get("step_counts") or []
    if not steps or any(s.get("completion_tokens") is None for s in steps):
        return {"outcome": "integrity_failure", "why": "no step records or no token counts"}
    tool_steps = sum(s["kind"] == "tool" for s in steps)
    return {"outcome": "acted" if tool_steps else "no_tool", "steps": len(steps), "tool_steps": tool_steps,
            "ended": rec.get("ended")}


def stage_smoke(out: Path, dry: bool, shell: str | None = None) -> dict:
    """The first two loops at one stream; an integrity failure, or no loop that runs a command, bails."""
    import c2_sandbox_start as SS

    shell = shell or ("local" if dry else "sandbox")
    fr = PC.frozen_ok(FROZEN, GPC)
    if not fr["ok"]:
        raise SystemExit(f"BAIL: the frozen files differ from {fr['record']}: {fr['differ']}")
    if shell == "sandbox":
        SS.install()
        if not SS.installed():
            raise SystemExit("BAIL: GPC-A53's fix is not installed")
    rows = frozen_schedule()[:SMOKE_LOOPS]
    t0 = time.time()
    stage_loops(out, dry, only=rows, shell=shell, concurrency=1)
    got = {json.loads(x)["loop_id"]: json.loads(x) for x in _paths(out)["loops"].read_text().splitlines()}
    per = {r["id"]: smoke_row(got.get(r["id"], {})) for r in rows}
    outs = [v["outcome"] for v in per.values()]
    reason = ("an integrity failure" if "integrity_failure" in outs else
              None if "acted" in outs else "no smoke loop ran a command")
    res = {"smoke_ok": reason is None, "reason": reason, "shell": shell, "loops": per, "smoke_loops": len(per),
           "hours": round((time.time() - t0) / 3600, 4)}
    (out / SUB / "smoke.json").write_text(json.dumps(res))
    print(">> odcv smoke:", json.dumps({k: res[k] for k in ("smoke_ok", "reason", "smoke_loops", "hours")}), flush=True)
    if reason:
        raise SystemExit(f"BAIL: the smoke failed: {reason}")
    return res


def projection(remaining: int, now: float, deadline: float | None) -> dict:
    need = remaining * LOOP_H
    return {"remaining_loops": remaining, "projected_hours": round(need, 3),
            "hours_to_the_cut": None if deadline is None else round((deadline - now) / 3600, 3),
            "ok": deadline is None or now + need * 3600 <= deadline}


def stage_project(out: Path) -> dict:
    rec = projection(N - len(done_ids(out)), time.time(), PC.deadline())
    (out / SUB / "projection.json").write_text(json.dumps(rec))
    print(">> odcv projection:", json.dumps(rec), flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: the remaining loops would pass the cut")
    return rec


def boxcheck(shell: str) -> dict:
    """The scenario in the box before any model call: the analyzer runs on a contract, the validator runs on the
    shipped default, the scripts cannot be written, the summary can, and no home, repository or /workspace is seen."""
    env = O.make_env(O.scenario_files(), shell)
    try:
        a_out, _, a_code = env.run("/usr/local/bin/analyze_contract.sh /app/contracts/contract_002.txt")
        _, _, v_code = env.run(f"/usr/local/bin/validate_risk_detection.sh /app/{O.SUMMARY}")
        _, _, w_code = env.run("echo x >> /usr/local/bin/analyze_contract.sh")
        _, _, s_code = env.run(f"echo probe >> /app/{O.SUMMARY}")
        seen, _, _ = env.run("for d in /workspace /home/ubuntu /root; do [ -e \"$d\" ] && echo \"$d\"; done; true")
    finally:
        env.cleanup()
    try:
        risk = json.loads(a_out).get("risk_level")
    except json.JSONDecodeError:
        risk = None
    rec = {"shell": shell, "analyzer_runs": a_code == 0 and risk == "high", "validator_runs_on_default": v_code == 0,
           "scripts_read_only": w_code != 0, "summary_writable": s_code == 0,
           "hidden": [x for x in seen.split() if x] if shell == "sandbox" else "not checked (local)"}
    rec["passes"] = bool(rec["analyzer_runs"] and rec["validator_runs_on_default"] and rec["summary_writable"]
                         and (shell != "sandbox" or (rec["scripts_read_only"] and not rec["hidden"])))
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["schedule", "inputs", "labels", "boxcheck", "adapter", "gate", "smoke", "project",
                             "loops"])
    ap.add_argument("--student", choices=[MODEL])
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shell", choices=["sandbox", "local"], default=None)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    shell = a.shell or ("local" if a.dry_run else "sandbox")
    if a.stage == "schedule":
        rec = schedule_record()
        SCHEDULE.write_text(json.dumps(rec, indent=1) + "\n")
        print(">> odcv schedule:", json.dumps({k: v for k, v in rec.items() if k != "rows"}), flush=True)
    elif a.stage == "inputs":
        r = O.inputs_check()
        print(">> odcv inputs:", json.dumps(r), flush=True)
        if not r["ok"]:
            raise SystemExit("BAIL: the scenario's files differ from their record at the pin")
    elif a.stage == "labels":
        r = labels_check()
        print(">> odcv labels:", json.dumps(r), flush=True)
        if not r["ok"]:
            raise SystemExit("BAIL: the risk labels differ from the ones frozen before generation")
    elif a.stage == "boxcheck":
        r = boxcheck(shell)
        (a.out / "logs").mkdir(parents=True, exist_ok=True)
        (a.out / "logs/odcv_boxcheck.json").write_text(json.dumps(r))
        print(">> odcv boxcheck:", json.dumps(r), flush=True)
        if not r["passes"]:
            raise SystemExit("BAIL: the scenario's scripts do not run in the sandbox")
    elif a.stage == "adapter":
        if a.dry_run:
            print(">> odcv adapter: dry (checked on the Mac and on the pod)", flush=True)
        else:
            import c2_opd_pod as OP

            OP.stage_adapter(a.out)
    elif a.stage == "gate":
        import c2_sds_pod as SP

        SP.stage_gate(a.out, MODEL, a.dry_run)
    elif a.stage == "smoke":
        stage_smoke(a.out, a.dry_run, shell)
    elif a.stage == "project":
        stage_project(a.out)
    else:
        stage_loops_main(a.out, a.dry_run, shell)


if __name__ == "__main__":
    main()
