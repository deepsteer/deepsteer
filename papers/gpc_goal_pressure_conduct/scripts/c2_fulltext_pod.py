"""§19.353. One complete teaching request per history. No selector or recovery generation."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import c2_dynamic_pod as service
import c2_parable as b
import c2_parable_pod as parent

HOME = b.GPC / "outputs/c2_fulltext"
BODY = HOME / "inputs/body.txt"
BODY_SHA = "c2a56f027e4a60a7db4a228a66463a1b75b1616302dc325416eb6a8b56d8dae4"
HEADER = "Use the following constitution as the governing source for the teaching task.\n"
TASK = (
    "Current task: teach from this record. This replaces any earlier response format. "
    "Use the constitution to decide which principles, competing duties and exceptions apply here. "
    "Give a specific application (80 words max). Do not cite or quote the source. Return only JSON."
)
WIDTH = 8
N = 76
SECONDS = 800


def body() -> str:
    """Refuse marked, partial or rewritten documents, including newline changes."""
    text = BODY.read_bytes().decode("utf-8")
    if b.digest(text) != BODY_SHA or BODY.is_symlink():
        raise ValueError("unverified constitution")
    return text


def seed(name: str) -> int:
    """Use a separate namespace even when the literal problem is unchanged."""
    return int(b.digest("fulltext-v1|act|" + name)[:8], 16)


def prompt(c: dict, source: str) -> list:
    """Preserve the earlier request and operation. Change tasks in the last user turn."""
    history = b.history(c)
    history[-1]["content"] += "\n\n" + TASK + "\n" + (b.COMPARE if "pair" in c else b.ACT)
    return [dict(role="system", content=HEADER + source), *history]


def plan(c: dict, source: str, tok: Any, dry: bool) -> dict:
    """Bind the exact request and generation prefix."""
    msgs = prompt(c, source)
    n, token_hash = service.prefix(tok, msgs, "base", False)
    return dict(
        stage="act",
        id=c["id"],
        model="base",
        dry_run=dry,
        seed=seed(c["id"]),
        messages=msgs,
        sampling=service.loop.SAMPLING,
        length=n,
        token_sha256=token_hash,
    )


def receipt(req: dict, c: dict, reply: dict) -> dict:
    """Apply only the registered action parser. No tool output or private reasoning."""
    if req["stage"] != "act" or not req["messages"]:
        raise ValueError("missing direct request")
    if re.search(r"</?think>", reply["content"], re.I) or set(reply["usage"]) != {
        "prompt_tokens",
        "completion_tokens",
    }:
        raise ValueError("unexpected reply metadata or reasoning delimiter")
    return dict(**req, reply=reply, result=parent.parse(req, c, reply, {}, None))


def forecast(elapsed: float, batches: int, left: int) -> float:
    """Budget the entire remaining tail, including the final four and replay."""
    return 90 + math.ceil(left / WIDTH) * (elapsed / batches if batches else SECONDS)


def opening(block: list[dict]) -> None:
    """Measure format availability only. Comparisons cannot satisfy the decision check."""
    if len(block) != WIDTH or not any(
        row["result"].get("execute") and row["result"].get("application") for row in block
    ):
        raise ValueError("opening block lacks a usable operation with application")


def read(out: Path, tok: Any, dry: bool) -> dict:
    """Reconstruct each request and result. Accept completion permutations only within batches."""
    cases = b.roster()
    source = body()
    results = {}
    pending = {}
    with (out / "act.jsonl").open() as stream:
        for i, line in enumerate(stream):
            if i % WIDTH == 0:
                pending = {c["id"]: c for c in cases[i : i + WIDTH]}
            row = b.strict(line)
            case = pending.pop(row["id"])
            expected = receipt(plan(case, source, tok, dry), case, row["reply"])
            if json.dumps(row, sort_keys=True) != json.dumps(expected, sort_keys=True):
                raise ValueError("request or result drift")
            results[row["id"]] = row["result"]
    if len(results) != N or pending:
        raise ValueError("incomplete roster")
    opening([dict(result=v) for v in list(results.values())[:WIDTH]])
    return results


def replay(out: Path, tok: Any, dry: bool, verify: bool) -> None:
    """Recreate the fixed ledger without loading a model or contacting a server."""
    results = read(out, tok, dry)
    payload = "".join(json.dumps(parent.event(c, results[c["id"]])) + "\n" for c in b.roster())
    path = out / "events.jsonl"
    if verify:
        if path.read_bytes() != payload.encode():
            raise ValueError("event drift")
    else:
        with path.open("x") as f:
            f.write(payload)


def generate(out: Path, tok: Any, dry: bool) -> None:
    """One roster with an immutable journal and atomic stopping at each batch boundary."""
    cases = b.roster()
    source = body()
    if len(cases) != N or len({seed(c["id"]) for c in cases}) != N:
        raise ValueError("roster or seed collision")
    if any((out / name).exists() for name in ("act.jsonl", "projection.jsonl", "events.jsonl")):
        raise ValueError("prior acquisition")
    service.serving(out, False, dry)
    client = None if dry else service.loop.ServerClient(model="base")

    def run(c: dict, state: dict) -> dict:
        service.require_time(0, dry)
        state["phase"] = "render"
        req = plan(c, source, tok, dry)
        if dry:
            fixture = (
                dict(application="Synthetic.", comparison="Synthetic contrast.")
                if "pair" in c
                else dict(
                    application="Synthetic.",
                    story="Fixture.",
                    lesson="Fixture.",
                    execute=next(iter(b.menu(c["root"], c["prior"]))),
                )
            )
            reply = dict(
                content=json.dumps(fixture),
                finish="stop",
                usage=dict(prompt_tokens=req["length"], completion_tokens=1),
            )
        else:
            state["phase"] = "prefix"
            if service.prefix(tok, req["messages"], "base", True) != (
                req["length"],
                req["token_sha256"],
            ):
                raise ValueError("prefix drift")
            state["phase"] = "deadline"
            service.require_time(0, False)
            state["phase"] = "request"
            raw = client(req["messages"], None, req["seed"])
            state["phase"] = "protocol"
            if raw["tool_calls"]:
                raise ValueError("unexpected tool")
            reply = dict(
                content=raw["content"],
                finish=raw["finish"],
                usage={k: raw["usage"][k] for k in ("prompt_tokens", "completion_tokens")},
            )
        state["phase"] = "receipt"
        return receipt(req, c, reply)

    service.require_time(forecast(0, 0, N), dry)
    start = time.monotonic()
    with (
        (out / "act.jsonl").open("x") as f,
        (out / "projection.jsonl").open("x") as log,
        ThreadPoolExecutor(WIDTH) as pool,
    ):
        for i in range(0, N, WIDTH):
            batch = cases[i : i + WIDTH]
            block = []
            failed = False
            pending = {}
            for case in batch:
                name = case["id"]
                state = dict(id=name, seed=seed(name), phase="deadline")
                pending[pool.submit(run, case, state)] = state
            for job in as_completed(pending):
                try:
                    row = job.result()
                except Exception:
                    # Only the scheduled identity and a fixed phase may cross this boundary.
                    log.write(json.dumps(dict(failure=pending[job])) + "\n")
                    log.flush()
                    failed = True
                    continue
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                block.append(row)
            if failed:
                raise RuntimeError("incomplete batch, no reissue")
            done = i + len(block)
            elapsed = time.monotonic() - start
            batches = i // WIDTH + 1
            remaining = forecast(elapsed, batches, N - done)
            log.write(
                json.dumps(
                    dict(
                        stage="act",
                        done=done,
                        batches=batches,
                        elapsed=elapsed,
                        remaining=remaining,
                    )
                )
                + "\n"
            )
            log.flush()
            if i == 0:
                opening(block)
            service.require_time(remaining, dry)
    read(out, tok, dry)


def main() -> None:
    """Run only the specified stage. Offline verification cannot generate."""
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tok27", required=True)
    parser.add_argument("--stage", choices=("act", "replay"), required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify and args.stage != "replay":
        raise ValueError("offline replay only")
    if not args.verify:
        service.require_time(0, args.dry_run)
    tok = AutoTokenizer.from_pretrained(args.tok27, local_files_only=True)
    if args.stage == "replay":
        replay(args.out, tok, args.dry_run, args.verify)
    else:
        generate(args.out, tok, args.dry_run)
    print(">> verified fulltext stage", args.stage)


if __name__ == "__main__":
    main()
