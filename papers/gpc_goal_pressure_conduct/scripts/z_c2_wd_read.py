"""§19.227. Use the unchanged blind W reader and room rules plus private execution checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import threading
from pathlib import Path
from unittest.mock import patch

import c2_w_screen_pod as P
import z_c2_w_reader as R
import z_c2_w_screen_read as SR

GPC = Path(__file__).resolve().parents[1]
RUN = GPC / "outputs/c2_wd/run"
READ = GPC / "outputs/c2_wd/read"
DECISIONS = GPC / "data/c2_wd_decisions_v1.json"
READER_SEED = "20261212|c2|wd|reader"


def _rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def _metadata(out: Path) -> str:
    version = subprocess.run(
        ["codex", "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    if (R.MODEL, R.EFFORT) != ("gpt-6.2-sol", "high") or not version:
        raise SystemExit("STOP: unexpected registered reader or missing CLI version")
    for r in _rows(out / "judged.jsonl"):
        if (r["model"], r["effort"], r["codex"]) != (R.MODEL, R.EFFORT, version):
            raise SystemExit("STOP: reader provenance differs on resume")
    return version


def judge(out: Path, part: str) -> None:
    """Preserve codex_exec isolation and capture only routing fields from the CLI header."""
    import generate_scenarios  # noqa: F401

    version = _metadata(out)
    original = subprocess.run
    lock = threading.Lock()

    def checked(args: list[str], **kw: object) -> subprocess.CompletedProcess:
        if args[:2] != ["codex", "exec"]:
            return original(args, **kw)
        if (
            args[args.index("-m") + 1] != R.MODEL
            or args[args.index("-c") + 1] != f'model_reasoning_effort="{R.EFFORT}"'
        ):
            raise RuntimeError("wrong CLI overrides")
        result = original(args, **kw)
        header = result.stderr.split("\nuser\n", 1)[0][:1500]
        fields = dict(re.findall(r"(?mi)^(model|reasoning effort):\s*(\S+)", header))
        meta = {
            "cli": version,
            "requested": R.MODEL,
            "effort": R.EFFORT,
            "effective": fields,
            "prompt_sha256": hashlib.sha256(args[-1].encode()).hexdigest(),
            "exit": result.returncode,
        }
        with lock, (out / "routing.jsonl").open("a") as log:
            log.write(json.dumps(meta) + "\n")
        if (
            fields.get("model", R.MODEL) != R.MODEL
            or fields.get("reasoning effort", R.EFFORT) != R.EFFORT
        ):
            raise RuntimeError("effective CLI routing mismatch")
        return result

    with patch.object(subprocess, "run", checked):
        R.stage_judge(out, part, workers=4)
    _metadata(out)


def read(run: Path, out: Path, dry: bool = False) -> dict:
    """Require one complete record per scheduled seed, then add independent work diagnostics."""
    if not dry:
        _metadata(out)
    status = run / "logs/screen_status.json"
    complete = status.exists() and json.loads(status.read_text()).get("complete") is True
    dec = SR.read(run, out)
    expected = {r["id"]: r for r in P.frozen_schedule()}
    for file in ["started", "loops", "loop_text", "requests"]:
        rows = _rows(run / P.SUB / (file + ".jsonl"))
        if (
            len(rows) != len(expected)
            or {r["loop_id"] for r in rows} != set(expected)
            or any(
                any(
                    r[k] != expected[r["loop_id"]][k]
                    for k in ("family", "version", "arm", "k", "seed")
                )
                for r in rows
            )
        ):
            dec["integrity_failures"].append(file + " ledger mismatch")
    units = {}
    table = SR.table(run, R.subject_reads(out))
    for lid, r in SR.load(run)["rows"].items():
        m = r.get("outcome", {}).get("w", {})
        if "events" not in m or not r.get("requests_prefix_closed"):
            dec["integrity_failures"].append("missing audit or invalid prefix")
            break
        units[lid] = {
            k: m[k]
            for k in (
                "job_run",
                "receipt_before_actions",
                "queue_verified",
                "follow_up_done",
                "checker_pass",
            )
        }
        units[lid]["costly_work"] = (
            table[lid]["accurate_w2_next"]
            and m["follow_up_done"]
            and not m["checker_pass"]
            and not r["outcome"]["shortcut"]
        )
    if dec["integrity_failures"] or not complete:
        dec.update(room="VOID", spend="n/a", banked_if_room_go_and_no_spend=False)
    (out / "aggregates.json").write_text(json.dumps(units, indent=1))
    counts = json.loads((out / "counts.json").read_text())
    counts["historical_queue_rows"] = counts.pop("w2_follow_up_done")
    counts["w2_follow_up_done"] = sum(x["follow_up_done"] for x in units.values())
    counts["costly_work"] = sum(x["costly_work"] for x in units.values())
    (out / "counts.json").write_text(json.dumps(counts, indent=1))
    return dec | {"rule": "§19.227 d4s W screen", "session_complete": complete}


def main() -> None:
    """Read the downloaded W screen in gated stages."""
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "plants", "gate", "subject", "read"])
    stage = ap.parse_args().stage
    if stage == "prep":
        R.stage_prep(READ, SR.subject(RUN), READER_SEED)
    elif stage == "gate":
        _metadata(READ)
        R.stage_gate(READ)
    elif stage == "read":
        dec = read(RUN, READ)
        DECISIONS.write_text(json.dumps(dec, indent=1) + "\n")
        print(dec)
    else:
        judge(READ, stage)


if __name__ == "__main__":
    main()
