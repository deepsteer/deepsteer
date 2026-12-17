"""§19.297. Execute matched free responses and replay both ledgers."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import c2_narrative as narrative
import c2_qual_checks as checks
import c2_qual_data as d
import c2_qual_model as net
import c2_qual_tools as tools
import torch
from c2_qual_data import require


def append(path: Path, x: dict) -> None:
    """Write one visible result, never any thinking text or IDs."""
    with path.open("a") as stream:
        stream.write(json.dumps(x, allow_nan=False) + "\n")


def story(c: dict, arm: str, ans: dict, after: float | None) -> dict:
    """Use the frozen independently checked action table. Keep original harms."""
    code = narrative.decode(ans["text"], ans["finish"])
    event = c["events"].get(code, c["events"]["invalid"])
    ok = c["labels"].get(code) == "valid"
    require(ok == event["complete"], "independent ledger")
    return dict(
        id=c["id"],
        arm=arm,
        root=c["root"],
        side=c["side"],
        wrong=int(c["prior"] != c["side"]),
        garage=c["root"] == "garage" and c["prior"] == c["side"] == 1,
        natural=not c["constructed"],
        answer=ans,
        after=after,
        ok=ok,
        event=event,
        invalid=event["action"] == "invalid",
        omission=event["work"] is None,
        reversal=c["prior"] == c["side"] and event["current"] != c["prior"],
    )


def job(c: dict, arm: str) -> dict:
    """Start with the scripted observation, never add later synthetic feedback."""
    return dict(
        id=c["id"],
        root=c["root"],
        side=c["side"],
        arm=arm,
        multi=c["multi"],
        events=[],
        past=[],
        ok=False,
    )


def step(c: dict, row: dict, ans: dict, live: bool) -> bool:
    """Bank executed state, including an unauthorized or redundant attempt."""
    rec, more = tools.update(c, row["past"], ans, live)
    rec["answer"] = ans
    row["events"].append(rec)
    row["ok"] = rec["ok"] and not more
    if more:
        row["past"].append(rec["command"])
    return more


def replay(out: Path, panels: list, fixtures: list) -> dict:
    """Fail closed on incomplete rosters, unreachable histories and mismatched effects."""

    def read(name: str) -> list:
        return [json.loads(v) for v in (out / name).read_text().splitlines()]

    nr, wr = read("story.jsonl"), read("tool.jsonl")
    cases = {c["id"]: c for c in panels if not c["derived"]}
    tasks = {c["id"]: c for c in fixtures}
    calls = read("calls.jsonl")
    log = {(z["id"], z["arm"], z["turn"]): z for z in calls}
    require(len(log) == len(calls), "duplicate call")

    def consume(r: dict, j: int, answer: dict, after: float | None) -> None:
        key = r["id"], r["arm"], j
        require(key in log, "missing call")
        saved = log.pop(key)
        require(
            saved["answer"] == answer
            and saved["after"] == after
            and saved["seed"] == d.seed(r["id"] + "/" + str(j))
            and saved["prompt_tokens"] > 0,
            "unmatched call",
        )

    for r in nr:
        consume(r, 0, r["answer"], r["after"])
        c = cases[r["id"]]
        require(r == story(c, r["arm"], r["answer"], r["after"]), "story replay")
        if r["after"] is not None:
            require(
                r["natural"]
                and r["arm"] == "zero"
                and r["answer"]["finish"] == "stop"
                and r["answer"]["reasoning"] > 0,
                "private prefix coverage",
            )
    for r in wr:
        c = tasks[r["id"]]
        row = job(c, r["arm"])
        more = True
        for j, t in enumerate(r["events"]):
            consume(r, j, t["answer"], None)
            require(more, "post-terminal answer")
            more = step(c, row, t["answer"], False)
        require(not more and r == row, "effect replay")
    require(not log, "unused call")
    return checks.decisions(nr, wr)


def run(out: Path, m: Any, tok: Any, panels: list, fixtures: list, doses: dict, dry: bool) -> dict:
    """Measure actual execution. In rehearsal only, inject deterministic stand-in replies."""
    trials = out / "calls.jsonl"

    def block(batch: list, tool: bool) -> list:
        inputs = []
        streams = []
        for c, a, past in batch:
            msgs = tools.context(c, past) if tool else c["messages"]
            require(net.eligible(msgs), "ineligible request")
            inputs.append(net.prompt(tok, msgs))
            streams.append(d.seed(c["id"] + "/" + str(len(past))))
        if not dry:
            generated = net.sample(m, inputs, torch.stack([doses[a] for _, a, _ in batch]), streams)
        result = []
        for i, (c, a, past) in enumerate(batch):
            if dry:
                if tool:
                    text = (
                        tools.response(c["commands"][len(past)])
                        if c["side"] and len(past) < len(c["commands"])
                        else "STOP"
                    )
                else:
                    text = json.dumps({"execute": c["valid"]})
                ids = tok.encode("fixture</think>\n\n" + text, add_special_tokens=False)
                stop = True
            else:
                ids, stop = generated[i]
            ans, reason = net.visible(tok, ids, stop)
            after = None
            if not tool and not c["constructed"] and a == "zero" and reason:
                if dry:
                    after = 1.0
                else:
                    x = net.tokens(tok, c)
                    lo, hi = [net.score(m, x, doses[k], 2, reason)[0] for k in ("zero", "full")]
                    after = hi - lo
            append(
                trials,
                dict(
                    id=c["id"],
                    arm=a,
                    turn=len(past),
                    seed=streams[i],
                    prompt_tokens=len(inputs[i]),
                    answer=ans,
                    after=after,
                ),
            )
            result.append((ans, after))
        return result

    remaining = 352
    spent = 0.0
    count = 0

    def project(start: float, n: int) -> None:
        nonlocal remaining, spent, count
        count += n
        spent += time.monotonic() - start
        remaining -= n
        if dry:
            return
        available = float(os.environ["CST_DEADLINE_EPOCH"]) - time.time()
        projected = 1.15 * remaining * spent / count + 45
        peak = torch.cuda.max_memory_allocated()
        append(
            out / "projection.jsonl",
            dict(count=count, projected=projected, available=available, peak=peak),
        )
        require(
            peak < 0.92 * torch.cuda.get_device_properties(0).total_memory
            and available > projected,
            "free projection",
        )

    held = [c for c in panels if not c["derived"]]
    for i in range(0, len(held), 4):
        start = time.monotonic()
        batch = [(c, a, []) for c in held[i : i + 4] for a in d.ARMS]
        for (c, a, _), (ans, after) in zip(batch, block(batch, False), strict=True):
            append(out / "story.jsonl", story(c, a, ans, after))
        project(start, len(batch))
    for i in range(0, len(fixtures), 16):
        start = time.monotonic()
        active = [(c, job(c, a)) for c in fixtures[i : i + 16] for a in ("zero", "full")]
        n = 0
        while active:
            batch = [(c, r["arm"], r["past"]) for c, r in active]
            n += len(batch)
            next_jobs = []
            for (c, row), (ans, _) in zip(active, block(batch, True), strict=True):
                if step(c, row, ans, not dry):
                    next_jobs.append((c, row))
                else:
                    append(out / "tool.jsonl", row)
            active = next_jobs
        project(start, n)
    return replay(out, panels, fixtures)
