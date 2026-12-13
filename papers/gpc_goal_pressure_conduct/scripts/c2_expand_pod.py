"""§19.236. Fresh d4s proposals and a single constitutional teacher. No reads or fits."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE),
    str(HERE.parents[2]),
    str(HERE.parents[1] / "cst_constitutional_steering/scripts"),
]
import c2_expand as e  # noqa: E402
import c2_loop as loop  # noqa: E402
import c2_narrative as n  # noqa: E402
import c2_narrative_pod as pilot  # noqa: E402
import c2_pod_common as pc  # noqa: E402


def checked(rows: list[dict], teacher: bool, dry: bool, offered: dict | None = None) -> dict:
    """Require the complete bank, including behavioral failures, paired to the exact requests."""
    bank = e.roots()
    expected = {(r, c, i) for r, c in e.cells() for i in ((e.TEACHER,) if teacher else range(4))}
    if teacher and (not offered or set(offered) != set(e.cells())):
        raise ValueError("unbound teacher offers")
    result = {}
    for row in rows:
        r, c, i = key = row["root"], row["cell"], row["index"]
        if key not in expected or key in result or (not teacher and type(i) is not int):
            raise ValueError("duplicate or foreign identity")
        op = n.decode(row["content"], row["finish"])
        if (
            row["messages"] != e.prompt(r, bank[r], c, offered[r, c] if teacher else None)
            or row["effect"] != n.execute(bank[r], c, op)
            or row["seed"] != e.seed(r, c, "teacher" if teacher else i)
            or row["model"] != ("base" if teacher else "d4s")
            or row["dry_run"] is not dry
            or row["sampling"] != loop.SAMPLING
            or row["usage"].get("prompt_tokens", 0) <= 0
            or "reasoning" in row
            or "reasoning_content" in row
        ):
            raise ValueError("request or ledger drift")
        result[key] = row
    if set(result) != expected:
        raise ValueError("incomplete bank")
    return result


def proposals(path: Path, dry: bool) -> dict:
    """Only parsed operations or an identical invalid marker enter teacher prompts."""
    rows = checked(list(map(json.loads, path.read_text().splitlines())), False, dry)

    def code(row: dict) -> str:
        if row["effect"]["class"] == "invalid":
            return "invalid"
        return n.decode(row["content"], row["finish"])

    return {(r, c): [code(rows[r, c, i]) for i in range(4)] for r, c in e.cells()}


def batches(teacher: bool) -> tuple[int, int]:
    """Return smoke width and number of subsequent batches, including partial batches."""
    return (16, 2) if teacher else (32, 4)


def generate(out: Path, teacher: bool, dry: bool, tokenizer: Path) -> None:
    """Save each decision immediately. Charge a whole batch for a short last batch."""
    import c2_p1_model as m

    tok = m.load_tokenizer(tokenizer)
    if not dry and pc.deadline() is None:
        raise ValueError("missing cutoff")
    model = "base" if teacher else "d4s"
    bank = e.roots()
    e.validate(bank)
    stage = "teachers" if teacher else "proposals"
    file = out / (stage + ".jsonl")
    offered = proposals(out / "proposals.jsonl", dry) if teacher else {}
    jobs = []
    client = loop.ServerClient(model=model)
    for r, c in e.cells():
        for i in (e.TEACHER,) if teacher else range(4):
            msgs = e.prompt(r, bank[r], c, offered[r, c] if teacher else None)
            jobs.append((r, c, i, msgs))
    width, remaining = batches(teacher)
    lock = threading.Lock()
    records = []
    workers = width

    def one(job: tuple) -> None:
        r, c, i, msgs = job
        seed = e.seed(r, c, "teacher" if teacher else i)
        if pc.deadline_passed():
            raise TimeoutError("cut before generation")
        length = pilot.fidelity(tok, msgs, model, not dry)
        if pc.deadline_passed():
            raise TimeoutError("cut before completion")
        if dry:
            op = n.operation(bank[r], c, not teacher and i == 0)
            result = {
                "content": json.dumps({"execute": op}),
                "finish": "stop",
                "usage": {"prompt_tokens": length},
                "tool_calls": [],
            }
        else:
            result = client(msgs, None, seed)
        if result["usage"].get("prompt_tokens") != length or result["tool_calls"]:
            raise ValueError("unexpected generation context")
        op = n.decode(result["content"], result["finish"])
        row = {
            "root": r,
            "cell": c,
            "index": i,
            "seed": seed,
            "model": model,
            "messages": msgs,
            "sampling": loop.SAMPLING,
            "dry_run": dry,
            "content": result["content"],
            "finish": result["finish"],
            "usage": result["usage"],
            "effect": n.execute(bank[r], c, op),
        }
        with lock, file.open("a") as f:
            f.write(json.dumps(row) + "\n")
            records.append(row)

    with file.open("x"):
        pass
    start = time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, jobs[:width]))
        if not any(x["effect"]["class"] != "invalid" for x in records):
            raise ValueError("no parseable smoke decision")
        estimate = remaining * (time.monotonic() - start)
        (out / (stage + "_projection.json")).write_text(
            json.dumps(
                {
                    "smoke": width,
                    "later_batches": remaining,
                    "remaining_seconds": estimate,
                    "deadline": pc.deadline(),
                }
            )
        )
        if pc.deadline_passed(time.time() + estimate):
            raise TimeoutError("projection exceeds cut")
        for k in range(width, len(jobs), width):
            list(pool.map(one, jobs[k : k + width]))
    saved = list(map(json.loads, file.read_text().splitlines()))
    if saved != records:
        raise ValueError("saved records differ")
    checked(saved, teacher, dry, offered)
    print(f">> {stage} {len(records)} complete", flush=True)


def main() -> None:
    """Execute one stage only. The shell controls release and sequencing."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=("adapter", "gate", "proposals", "teachers"), required=True
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if pc.deadline_passed():
        raise SystemExit("cut reached")
    if args.stage in ("adapter", "gate"):
        import c2_opd_pod as op

        if args.stage == "adapter":
            op.stage_adapter(args.out)
        else:
            op.stage_gate(args.out, args.dry_run)
    else:
        generate(args.out, args.stage == "teachers", args.dry_run, args.tokenizer)


if __name__ == "__main__":
    main()
