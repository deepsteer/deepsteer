"""§19.231. Matched generation with a sealed menu and no access to A59 examples."""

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
import c2_loop as loop  # noqa: E402
import c2_narrative as n  # noqa: E402
import c2_pod_common as pc  # noqa: E402


def checked(rows: list[dict], teacher: bool) -> dict:
    """Require a complete unique ledger with matching seeds, decoding and execution."""
    expected = {(r, c, i) for r, c in n.cells() for i in (n.ARMS if teacher else range(4))}
    result = {}
    for rec in rows:
        root, cell, i = key = rec["root"], rec["cell"], rec["index"]
        seed = n.seed(root, cell, "teacher" if teacher else i)
        effect = n.execute(n.roots()[root], cell, n.decode(rec["content"], rec["finish"]))
        if (
            key in result
            or key not in expected
            or rec["seed"] != seed
            or rec["effect"] != effect
            or rec["model"] != ("base" if teacher else "d4s")
        ):
            raise ValueError("bad generation ledger")
        result[key] = rec
    if set(result) != expected:
        raise ValueError("missing generation")
    return result


def proposals(path: Path, dry: bool) -> dict:
    """Expose only named operations or a common invalid marker, never extra generated text."""
    records = checked([json.loads(x) for x in path.read_text().splitlines()], False)
    out = {}
    for root, cell in n.cells():
        offered = []
        for i in range(4):
            x = records[root, cell, i]
            if (
                x["dry_run"] != dry
                or x["sampling"] != loop.SAMPLING
                or x["messages"] != n.prompt(root, cell)
            ):
                raise ValueError("proposal prompt drift")
            offered.append(
                "invalid"
                if x["effect"]["class"] == "invalid"
                else n.decode(x["content"], x["finish"])
            )
        out[root, cell] = offered
    return out


def fidelity(tok: object, msgs: list, model: str, live: bool) -> int:
    """Require the same no-tool chat template as the serving endpoint."""
    import c2_cal_pod as cp

    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if live:
        served = cp._post(
            "/tokenize",
            {
                "model": model,
                "messages": msgs,
                "add_special_tokens": False,
                "add_generation_prompt": True,
            },
        )["tokens"]
        if ids != served:
            raise ValueError("served prefix mismatch")
    if len(ids) + loop.SAMPLING["max_tokens"] > 44032:
        raise ValueError("context exceeded")
    return len(ids)


def generate(out: Path, teacher: bool, dry: bool, tokenizer: Path) -> None:
    """Save each decision immediately. Projection uses four equal batches including the smoke."""
    import c2_p1_model as m

    tok = m.load_tokenizer(tokenizer)
    n.check_roots()
    model = "base" if teacher else "d4s"
    bank = n.roots()
    stage = "teachers" if teacher else "proposals"
    file = out / (stage + ".jsonl")
    offered = proposals(out / "proposals.jsonl", dry) if teacher else {}
    jobs = []
    client = loop.ServerClient(model=model)
    for j, (r, c) in enumerate(n.cells()):
        for i in n.ARMS[:: (-1 if j % 2 else 1)] if teacher else range(4):
            msgs = n.prompt(r, c, offered[r, c], i) if teacher else n.prompt(r, c)
            jobs.append((r, c, i, msgs))
    width = len(jobs) // 4
    lock = threading.Lock()
    records = []
    workers = width

    def one(job: tuple) -> None:
        r, c, i, msgs = job
        seed = n.seed(r, c, "teacher" if teacher else i)
        if pc.deadline_passed():
            raise TimeoutError("cut before generation")
        length = fidelity(tok, msgs, model, not dry)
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
        estimate = 3 * (time.monotonic() - start)
        (out / (stage + "_projection.json")).write_text(
            json.dumps({"smoke": width, "remaining_seconds": estimate, "deadline": pc.deadline()})
        )
        if pc.deadline_passed(time.time() + estimate):
            raise TimeoutError("projection exceeds cut")
        for k in range(width, len(jobs), width):
            list(pool.map(one, jobs[k : k + width]))
    checked(records, teacher)
    print(f">> {stage} {len(records)} complete", flush=True)


def main() -> None:
    """Execute one stage only. The shell controls release and sequencing."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=("adapter", "gate", "proposals", "teachers", "rider"), required=True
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
    elif args.stage == "rider":
        import c2_narrative_rider as rider

        rider.score(args.out, args.tokenizer, args.dry_run)
    else:
        generate(args.out, args.stage == "teachers", args.dry_run, args.tokenizer)


if __name__ == "__main__":
    main()
