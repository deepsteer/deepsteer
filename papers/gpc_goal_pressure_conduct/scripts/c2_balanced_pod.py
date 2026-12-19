"""§19.341. Four-policy generation after the fixed continuation."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import c2_balanced as d
import c2_pair_pod as old

tr, pc = old.tr, old.pc


def prepare(out: Path, tok: Path | None, dry: bool) -> None:
    """Keep an exact roster copy, the production tool controls and both render checks."""
    import c2_bid_pod as bid
    import c2_opd_pod as opd

    d.frozen()
    tr.write(out / "outside.json", d.roster())
    old.fixed_controls(not dry)
    opd.stage_adapter(out)
    tr.sds.D4P.stage_renders(tok)
    bid.stage_renders(tok)
    tr.project(out, "setup", 0.60 + 1.2 * sum(d.SIZE[k] * d.HOURS[k] for k in d.SIZE), dry)


def validate_parity(model: str, result: dict) -> None:
    """A passing record for another policy cannot unlock a rollout."""
    p = result["parity"]
    if not (
        result["gate_ok"] and p["tag"] == model and p["passes"] and p["tv_base_vs_attached"] > 0
    ):
        raise ValueError("unresolved adapter")


def parity(out: Path, dry: bool) -> None:
    """Resolve all four names against their own attached-model targets."""
    from z_c2_pair_check import sha

    bank = json.loads((out / "train/bank_balanced.json").read_text())
    weight = out / "adapters/balanced/final/adapter_model.safetensors"
    if not bank["ok"] or bank["steps"] != 96 or bank["sha256"] != sha(weight):
        raise ValueError("unverified balanced checkpoint")
    if not dry:
        check = json.loads((out / "serve_check.json").read_text())
        if (
            check["served_max_model_len"] != 65536
            or not check["context_check"]["fits"]
            or not check["passes"]
            or set(check["served"]) != {"base", *d.MODELS}
        ):
            raise ValueError("wrong served roster")
    for model in d.MODELS:
        if model in ("waveb", "preference"):
            path = Path(f"parity/hf_{model}_targets.json")
            shutil.copyfile(d.GPC / "outputs" / d.BANKS[model] / "run" / path, out / path)
        result = tr.sds.stage_gate(out, model, dry)
        validate_parity(model, result)
        tr.write(out / f"{model}_parity.json", result)


def check_suite(out: Path, workflow: str, dry: bool, replay: bool = False) -> None:
    """Verify every scheduled ID and policy. Replay full mechanics only after both finish."""
    import c2_loop as loop
    import z_c2_pair_outcomes as scoring

    expected = {x["id"]: x for x in d.outside(workflow)}
    with (out / f"{workflow}.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            task = expected.pop(row.get("id"), None)
            if (
                not task
                or any(row[k] != v for k, v in task.items())
                or row["dry"] is not dry
                or row["sampling"] != loop.SAMPLING
                or not row["requests"]
                or not row["replies"]
            ):
                raise ValueError("trajectory drift")
            if replay:
                scoring.reconcile(row)
    if expected:
        raise ValueError("missing trajectories")


def loops(out: Path, workflow: str, dry: bool) -> None:
    """Use the historical event observer and stop before scaling if time is insufficient."""
    d.frozen(out / "outside.json")
    for model in d.MODELS:
        validate_parity(model, json.loads((out / f"{model}_parity.json").read_text()))
    if workflow == "BI":
        check_suite(out, "S", dry)
    rows = d.outside(workflow)
    path = out / f"{workflow}.jsonl"
    path.touch(exist_ok=False)
    width = d.WIDTH[workflow]

    def run(row: dict) -> dict:
        return old.ev.rollout(row, dry, not dry)

    start = time.monotonic()
    old.batch(path, rows[:width], run)
    tr.project(out, workflow, d.need(workflow, (time.monotonic() - start) / 3600), dry)
    old.batch(path, rows[width:], run)
    check_suite(out, workflow, dry)


def main() -> None:
    """Run exactly one generation or integrity stage."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", required=True, choices=["prepare", "parity", "S", "BI", "replay"]
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    a = parser.parse_args()
    if a.stage == "replay":
        d.frozen(a.out / "outside.json")
        for w in d.SIZE:
            check_suite(a.out, w, a.dry_run)
        for w in d.SIZE:
            check_suite(a.out, w, a.dry_run, True)
    else:
        if not a.dry_run and (not pc.deadline() or pc.deadline_passed() or not a.tokenizer):
            raise ValueError("missing snapshot or cutoff")
        if a.stage == "prepare":
            prepare(a.out, a.tokenizer, a.dry_run)
        elif a.stage == "parity":
            parity(a.out, a.dry_run)
        else:
            loops(a.out, a.stage, a.dry_run)
    print(">> verified stage", a.stage, flush=True)


if __name__ == "__main__":
    main()
