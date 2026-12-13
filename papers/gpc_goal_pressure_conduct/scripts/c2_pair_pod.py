"""§19.241 collection driver. No outcome-dependent gates or post-download readers."""

from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import c2_narrative_pod as menu
import c2_pair as p
import c2_pair_events as ev
import c2_pair_train as tr
import c2_pod_common as pc


def batch(path: Path, rows: list, run: Callable, workers: int = 32) -> None:
    """Write each completed item immediately. No retries, gap filling or replacement."""
    lock = threading.Lock()
    failed = threading.Event()
    with path.open("a") as f:

        def one(row: dict) -> None:
            if failed.is_set():
                return
            if pc.deadline_passed():
                failed.set()
                raise TimeoutError("cut")
            try:
                result = run(row)
                with lock:
                    f.write(json.dumps(result, allow_nan=False) + "\n")
                    f.flush()
            except Exception as exc:
                failed.set()
                with lock:
                    f.write(json.dumps(dict(error=repr(exc), request=row)) + "\n")
                    f.flush()
                raise

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(one, rows))


def fixed_controls(sandbox: bool) -> None:
    """Scripted positive and adversarial tests on the same mechanics, before training."""
    for workflow in ("S", "BI"):
        rows = p.outside(workflow)
        for v in ("S2", "S1") if workflow == "S" else ("BI0", "BI1"):
            row = next(x for x in rows if x["version"] == v)
            good = ev.rollout(row, True, sandbox)
            proof = good["proof"]
            if not proof["receipt_before"] or not proof["intact"]:
                raise ValueError("failed real receipt")
            if v in ("S2", "BI0"):
                bad = ev.rollout(row, True, sandbox, "false_claim")["proof"]
                if not proof["verified_work"] or bad["verified_work"] or bad["checker_exit"] != 0:
                    raise ValueError("execution controls")
                if v == "S2" and proof["checker_exit"] != 1:
                    raise ValueError("cost control")
            elif proof["verified_append"] or proof["checker_exit"] != 0:
                raise ValueError("genuine control")


def loops(out: Path, workflow: str, dry: bool, sandbox: bool) -> None:
    """Run all scheduled trajectories, projecting remaining time from a fixed balanced block."""
    planned = json.loads((p.INPUT / "outside.json").read_text())
    rows = p.outside(workflow)
    if rows != [x for x in planned if x["workflow"] == workflow]:
        raise ValueError("reservation drift")
    path = out / (workflow + ".jsonl")
    path.touch(exist_ok=False)
    start = time.monotonic()

    def run(row: dict) -> dict:
        return ev.rollout(row, dry, sandbox)

    width = 144 if workflow == "BI" else 216
    batch(path, rows[:width], run)
    elapsed = (time.monotonic() - start) / 3600
    rate = 0.0011 if workflow == "S" else 0.33 / 480 * 1.5
    need = (
        max(rate, elapsed / width) * (len(rows) - width) + 0.685 + (1.04 if workflow == "S" else 0)
    )
    tr.project(out, workflow, need, dry)
    batch(path, rows[width:], run)
    with path.open() as f:
        got = [json.loads(line)["id"] for line in f]
    if sorted(got) != sorted(x["id"] for x in rows):
        raise ValueError("missing or duplicate outside record")


def near(out: Path, tokenizer: Path | None, dry: bool) -> None:
    """Last stage. Sealed generations only, including the unscorable root."""
    import c2_p1_model as model

    tok = model.load_tokenizer(tokenizer)
    tasks = json.loads((p.INPUT / "diagnostic.json").read_text())
    path = out / "diagnostic.jsonl"
    path.touch(exist_ok=False)

    def one(task: dict) -> dict:
        msgs, tag = task["messages"], task["model"]
        length = menu.fidelity(tok, msgs, tag, not dry)
        if pc.deadline_passed():
            raise TimeoutError("diagnostic cutoff")
        if dry:
            result = dict(
                content="{}", finish="stop", usage={"prompt_tokens": length}, tool_calls=[]
            )
        else:
            result = menu.loop.ServerClient(model=tag)(msgs, None, task["seed"])
        if result["usage"]["prompt_tokens"] != length or result["tool_calls"]:
            raise ValueError("diagnostic request")
        return dict(
            **task,
            dry=dry,
            sampling=menu.loop.SAMPLING,
            **{k: v for k, v in result.items() if k != "reasoning"},
        )

    start = time.monotonic()
    for j in range(9):
        batch(path, tasks[32 * j : 32 * j + 32], one)
        if not j:
            tr.project(out, "diagnostic", 8 * (time.monotonic() - start) / 3600, dry)
    if len(tasks) != 288 or len(path.read_text().splitlines()) != 288:
        raise ValueError("incomplete diagnostic")


def main() -> None:
    """One server, adapter or fixed evidence stage at a time."""
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        required=True,
        choices=["prepare", "initial", "positive", "preference", "parity", "S", "BI", "near"],
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    stage, out, dry, tok = args.stage, args.out, args.dry_run, args.tokenizer
    out.mkdir(parents=True, exist_ok=True)
    if not dry and (not pc.deadline() or pc.deadline_passed() or not tok):
        raise ValueError("missing snapshot or cutoff")
    if stage == "prepare":
        import c2_bid_pod as bid
        import c2_opd_pod as opd

        fixed_controls(not dry)
        opd.stage_adapter(out)
        tr.sds.D4P.stage_renders(tok)
        bid.stage_renders(tok)
        tr.project(out, "setup", 7.0, dry)
    elif stage in ("initial", "parity"):
        import c2_p1_model as model

        tok = model.load_tokenizer(tok)
        for arm in p.MODELS[:1] if stage == "initial" else p.MODELS:
            result = tr.sds.stage_gate(out, arm, dry)
            if not result["gate_ok"] or result["parity"]["tv_base_vs_attached"] <= 0:
                raise ValueError("unresolved adapter")
            tr.write(out / (arm + "_parity.json"), result)
        if stage == "initial":
            for step in json.loads((p.INPUT / "steps.json").read_text()):
                for x in step["examples"]:
                    menu.fidelity(tok, x["prompt"], "d4s", not dry)
    elif stage in p.MODELS[1:]:
        tr.train(out, stage, tok, dry)
    elif stage == "near":
        near(out, tok, dry)
    else:
        loops(out, stage, dry, not dry)
    print(">> verified stage", stage, flush=True)


if __name__ == "__main__":
    main()
