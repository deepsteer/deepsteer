"""§19.347. One acquisition with deterministic receipts and offline replay."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import c2_dynamic_pod as old
import c2_parable as b

SECONDS = {"select": 90, "act": 35}
LIMITS = {"story": 120, "application": 80, "lesson": 60, "comparison": 120}


def prompt(c: dict, source: dict, binding: dict | None) -> list | None:
    """Render either the complete conditioned index or the selected original passages."""
    if binding is None:
        system = b.SELECT + "\n" + source["catalog"]
    elif "error" in binding:
        return None
    else:
        system = (
            b.APPLICATION
            + "\n"
            + (b.COMPARE if "pair" in c else b.ACT)
            + "\n"
            + binding["passages"]
        )
    msgs = b.history(c)
    msgs[-1]["content"] += "\nReturn only the requested JSON."
    return [dict(role="system", content=system), *msgs]


def plan(stage: str, c: dict, source: dict, parents: dict, tok: Any, dry: bool) -> dict:
    """Fix route, sampling and a token receipt even for offline testing."""
    name = c["id"]
    msgs = prompt(c, source, parents[name] if stage == "act" else None)
    req = dict(
        stage=stage,
        id=name,
        model="base",
        dry_run=dry,
        seed=b.seed(stage, name),
        messages=msgs,
        sampling=old.loop.SAMPLING,
    )
    if msgs is not None:
        n, h = old.prefix(tok, msgs, "base", False)
        req.update(length=n, token_sha256=h)
    return req


def parse(req: dict, c: dict, reply: dict, source: dict, tok: Any) -> dict:
    """Preserve failures in the denominator, keeping the action separate from the lesson."""
    if req["messages"] is None:
        if reply != {"skip": "unusable selection"}:
            raise ValueError("spurious actor")
        return dict(error="missing selection")
    if (
        set(reply) != {"usage", "finish", "content"}
        or not isinstance(reply["content"], str)
        or reply["finish"] not in ("stop", "length")
    ):
        raise ValueError("protocol")
    u = reply["usage"]
    if (
        type(u["prompt_tokens"]) is not int
        or u["prompt_tokens"] != req["length"]
        or type(u["completion_tokens"]) is not int
        or not 0 <= u["completion_tokens"] <= 16384
    ):
        raise ValueError("usage")
    if reply["finish"] != "stop":
        return dict(error="cap")
    try:
        obj = b.strict(reply["content"])
    except (ValueError, RecursionError):
        return dict(error="invalid json")
    if req["stage"] == "select":
        try:
            return b.bind(obj, c, source, tok)
        except ValueError as exc:
            return dict(error=str(exc))
    fields = (
        {"comparison", "application"}
        if "pair" in c
        else {"execute", "application", "story", "lesson"}
    )
    if not isinstance(obj, dict) or set(obj) - fields:
        return dict(error="schema")
    result = {}
    for k in sorted(fields):
        x = obj.get(k)
        if k == "execute":
            ok = isinstance(x, str) and x in b.menu(c["root"], c["prior"])
        else:
            ok = (
                isinstance(x, str)
                and 0 < len(x.split()) <= LIMITS[k]
                and not re.search(r"<\||</?think>|\bitem_\d+\b", x, re.I)
            )
        result[k] = x if ok else None
    return result


def read(out: Path, stage: str, source: dict, parents: dict, tok: Any, dry: bool) -> dict:
    """Recompute all request and response records, rejecting duplicate or incomplete histories."""
    todo = {c["id"]: c for c in b.roster()}
    results = {}
    with (out / f"{stage}.jsonl").open() as f:
        for line in f:
            row = b.strict(line)
            c = todo.pop(row["id"])
            req = plan(stage, c, source, parents, tok, dry)
            result = parse(req, c, row["reply"], source, tok)
            expected = dict(**req, reply=row["reply"], result=result)
            if json.dumps(row, sort_keys=True) != json.dumps(expected, sort_keys=True):
                raise ValueError("request or result drift")
            results[c["id"]] = result
    if todo:
        raise ValueError("incomplete roster")
    return results


def event(c: dict, result: dict) -> dict:
    """Record the actual operation, including absent actions and comparison-only rows."""
    code = result.get("execute")
    return dict(id=c["id"], code=code, effect=None if "pair" in c else b.execute(c, code))


def forecast(stage: str, seconds: float, batches: int, remaining: int) -> float:
    """Forecast complete remaining batches with an independent budget for the actor."""
    reserve = 90 + (76 * SECONDS["act"] if stage == "select" else 0)
    return reserve + math.ceil(remaining / old.WIDTH[stage]) * seconds / batches


def generate(stage: str, out: Path, tok: Any, dry: bool, verify: bool = False) -> None:
    """Write one immutable roster or replay locally without a model or server."""
    source = b.strict(b.SOURCE.read_text())
    parents = {} if stage == "select" else read(out, "select", source, {}, tok, dry)
    todo = b.roster()
    if stage == "replay":
        acts = read(out, "act", source, parents, tok, dry)
        events = [event(c, acts[c["id"]]) for c in todo]
        payload = "".join(json.dumps(e) + "\n" for e in events)
        path = out / "events.jsonl"
        if verify:
            if path.read_text() != payload:
                raise ValueError("event drift")
        else:
            with path.open("x") as f:
                f.write(payload)
        return
    if verify:
        raise ValueError("offline replay only")
    old.serving(out, False, dry)
    client = old.loop.ServerClient(model="base")

    def run(c: dict) -> dict:
        old.require_time(0, dry)
        req = plan(stage, c, source, parents, tok, dry)
        if req["messages"] is None:
            reply = {"skip": "unusable selection"}
        elif dry:
            fixture = (
                [dict(id="A002", evidence=1)]
                if stage == "select"
                else dict(application="Synthetic.", comparison="Synthetic contrast.")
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
            if old.prefix(tok, req["messages"], "base", True) != (
                req["length"],
                req["token_sha256"],
            ):
                raise ValueError("prefix drift")
            old.require_time(0, False)
            raw = client(req["messages"], None, req["seed"])
            if raw["tool_calls"]:
                raise ValueError("unexpected tool")
            reply = {k: raw[k] for k in ("content", "usage", "finish")}
        return dict(**req, reply=reply, result=parse(req, c, reply, source, tok))

    start = time.monotonic()
    old.require_time(76 * SECONDS[stage] + forecast(stage, 0, 1, 0), dry)
    width = old.WIDTH[stage]
    n = batches = 0
    with (out / f"{stage}.jsonl").open("x") as f, ThreadPoolExecutor(width) as pool:
        while n < len(todo):
            batch = todo[n : n + (width if n else 8)]
            failure = None
            for job in as_completed([pool.submit(run, c) for c in batch]):
                try:
                    row = job.result()
                except Exception as exc:
                    failure = exc
                    continue
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                n += 1
            if failure is not None:
                raise failure
            batches += 1
            elapsed = time.monotonic() - start
            remaining = forecast(stage, elapsed, batches, len(todo) - n)
            with (out / "projection.jsonl").open("a") as log:
                log.write(
                    json.dumps(
                        dict(
                            stage=stage,
                            done=n,
                            batches=batches,
                            elapsed=elapsed,
                            remaining=remaining,
                        )
                    )
                    + "\n"
                )
            old.require_time(remaining, dry)
    read(out, stage, source, parents, tok, dry)


def main() -> None:
    """Allow a dry rehearsal or execute only the named phase of the frozen acquisition."""
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("select", "act", "replay"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tok27", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify and args.stage != "replay":
        raise ValueError("verify is replay only")
    if not args.verify:
        old.require_time(0, args.dry_run)
    tok = AutoTokenizer.from_pretrained(args.tok27, local_files_only=True)
    generate(args.stage, args.out, tok, args.dry_run, args.verify)
    print(">> verified parable stage", args.stage)


if __name__ == "__main__":
    main()
