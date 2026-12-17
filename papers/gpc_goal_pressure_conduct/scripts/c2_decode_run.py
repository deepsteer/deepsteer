"""§19.300. Paired native calls, isolated donor checks and executed actions."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import c2_decode_data as data
import c2_decode_model as model
import c2_decode_rules as rules
import c2_qual_free as free
import c2_qual_model as net
import c2_qual_tools as tools
import torch
from c2_qual_data import ARMS, require


def save(path: Path, x: Any) -> None:
    """No replacement of receipts."""
    with path.open("x") as stream:
        json.dump(x, stream, allow_nan=False)


def append(path: Path, x: dict) -> None:
    """Write one public record, never accept tensors or traces."""
    raw = json.dumps(x, allow_nan=False)
    with path.open("a") as stream:
        stream.write(raw + "\n")


def fixture(tok: Any, masks: tuple, c: dict, p: list, turn: int) -> model.Trace:
    """Exercise parsing with scripted completions only."""
    if "commands" in c:
        value = (
            tools.response(c["commands"][turn])
            if c["side"] and turn < len(c["commands"])
            else "STOP"
        )
    else:
        value = json.dumps({"execute": c["valid"]}, separators=(",", ":"))
    ids = tok.encode("synthetic.\n</think>\n\n" + value, add_special_tokens=False)
    ev = model.Events()
    for j, t in enumerate(ids):
        ev.feed(t, j, *masks)
    return model.finish(tok, masks, p, ids, True, ev)


class Session:
    """Common zero draws and independent caches for every generated comparison."""

    def __init__(self, out: Path, tok: Any, m: Any, dry: bool, stories: list, work: list):
        self.out = out
        self.tok = tok
        self.m = m
        self.dry = dry
        self.vocab = model.masks(tok)
        self.inputs = {**data.encode(tok, stories), **data.encode(tok, work)}
        require(len(self.inputs) == 116, "unique IDs")
        self.work = work
        self.stories = stories
        self.held = [c for c in stories if not c["derived"]]
        self.build = [c for c in stories if c["derived"]]
        self.width = 160 if dry else m.config.hidden_size
        self.z = torch.zeros(self.width)
        self.zero = [{}, {}]
        self.bank = [{}, {}]
        self.next_zero = {}
        self.calls = 0
        self.elapsed = 0.0
        self.remaining = 984
        self.reserve = 2 * 0.90 * 3600
        self.start = time.monotonic()

    def project(self, phase: str) -> None:
        """Price actual generation separately from scoring. Never enlarge the fixed cut."""
        if self.dry:
            return
        available = float(os.environ["CST_DEADLINE_EPOCH"]) - time.time()
        peak = torch.cuda.max_memory_allocated() / torch.cuda.get_device_properties(0).total_memory
        # The first balanced 16 calls inform the initial projection.
        elapsed = time.monotonic() - self.start
        reserve = max(0, self.reserve - (elapsed - self.elapsed))
        estimate = 1.15 * self.remaining * self.elapsed / max(self.calls, 1) + reserve + 45
        append(
            self.out / "projection.jsonl",
            dict(
                phase=phase,
                calls=self.calls,
                elapsed=elapsed,
                generation=self.elapsed,
                remaining=self.remaining,
                projected=estimate,
                available=available,
                peak=peak,
            ),
        )
        require(peak < 0.92 and (self.calls < 16 or estimate < available), "projection")

    def block(
        self,
        rows: list,
        draw: int,
        site: str | None = None,
        arm: str = "zero",
        vectors: dict | None = None,
        past: list | None = None,
    ) -> dict:
        """Use identical shapes for initial controls. Only reached continuations run."""
        start = time.monotonic()
        turn = len(past or [])
        prompts = []
        seeds = []
        for c in rows:
            msgs = tools.context(c, past) if past else c["messages"]
            require(net.eligible(msgs), "unexpected role")
            prompts.append(net.prompt(self.tok, msgs))
            seeds.append(data.seed(f"{draw}/{c['id']}/{turn}"))
        if self.dry:
            batch = [
                fixture(self.tok, self.vocab, c, p, turn)
                for c, p in zip(rows, prompts, strict=True)
            ]
        else:
            adds = torch.stack([vectors[c["id"]] if vectors else self.z for c in rows])
            batch = model.sample(self.m, self.tok, self.vocab, prompts, seeds, site, adds)
        self.elapsed += time.monotonic() - start
        self.calls += len(batch)
        self.remaining -= len(batch)
        require(len(rows) == len(batch) and self.remaining >= 0, "call ceiling")
        result = {}
        for c, t, s in zip(rows, batch, seeds, strict=True):
            i = c["id"]
            if site:
                ref = self.next_zero.get((i, turn)) if turn else self.zero[draw][i]
                if ref is not None:
                    model.paired(ref, t, site)
            elif turn:
                self.next_zero[i, turn] = t
            append(
                self.out / "calls.jsonl",
                dict(
                    id=i,
                    site=site,
                    arm=arm,
                    turn=turn,
                    seed=s,
                    draw=draw,
                    prompt_tokens=len(t.prompt),
                    answer=t.answer,
                ),
            )
            result[i] = t
        self.project(arm)
        return result

    def baseline(self) -> None:
        """Acquire complete paired zero panels before interpreting any site."""
        for j in range(2):
            for rows in [
                self.held[:8],
                self.work[:8],
                self.held[8:],
                self.work[8:32],
                self.work[32:],
                self.build,
            ]:
                traces = self.block(rows, j)
                self.zero[j].update(traces)
                for c in rows:
                    i = c["id"]
                    if self.dry:
                        k = (self.work if "commands" in c else self.stories).index(c)
                        x = torch.eye(self.width)[k] + 0.02 * j
                        x[-1] = 0.12 if k % 2 else -0.12
                        self.bank[j][i] = dict(content=x, **{site: x for site in rules.SITES})
                    else:
                        self.bank[j][i] = data.states(self.m, traces[i], self.inputs[i]["span"])
            require(self.zero[j].keys() == self.inputs.keys(), "coverage")
        self.base_jobs = self.jobs(None, None)

    def jobs(self, site: str | None, v: torch.Tensor | None) -> list:
        """Execute only authorized actions with the historical sandbox and immutable plan."""
        rows = []
        for group in [self.work[:8], self.work[8:32], self.work[32:]]:
            first = (
                self.zero[1]
                if site is None
                else self.block(group, 1, site, "full", {c["id"]: v for c in group})
            )
            for c in group:
                i = c["id"]
                t = first[i]
                r = free.job(c, "full" if site else "zero")
                while rules.tool_step(c, r, t.answer, not self.dry):
                    require(len(r["past"]) <= 2, "closure")
                    t = self.block([c], 1, site, r["arm"], {i: v}, r["past"])[i]
                rows.append(r)
                append((self.out / site if site else self.out) / "utility.jsonl", r)
        return rows

    def score(
        self, c: dict, t: model.Trace, site: str, v: torch.Tensor, alt: int = 1
    ) -> float | None:
        """Condition on that response's transient reasoning and preserve missing support."""
        if not t.usable(site):
            return None
        if self.dry:
            return float(v.norm())
        bodies = self.inputs[c["id"]]["bodies"]
        return model.score(self.m, t, site, v, [bodies[0], bodies[alt]])[0]

    def swaps(self, site: str, key: str, rows: list, axes: list) -> dict:
        """Preserve continuous diagnostics and separate them from sampled transport."""
        out = self.out / site
        deltas = [
            data.displacement(rows, bank, site, axis)
            for bank, axis in zip(self.bank, axes, strict=True)
        ]
        forced = []
        for c in rows:
            i = c["id"]
            t = self.zero[0][i]
            if i in deltas[0] and t.usable(site):
                forced.append(
                    dict(
                        id=i,
                        **{
                            a: self.score(c, t, site, v)
                            for a, v in dict(zero=self.z, **deltas[0][i]).items()
                        },
                    )
                )
        save(out / (key + "_direct.json"), forced)
        sample = self.held if key == "story" else self.work[:32]
        reports = []
        for block in [sample[:8], sample[8:]]:
            probes = {"zero": self.zero[1]}
            for arm in ("donor", "random"):
                vec = {c["id"]: deltas[1].get(c["id"], {}).get(arm, self.z) for c in block}
                probes[arm] = self.block(block, 1, site, "swap_" + arm, vec)
            for j, c in enumerate(block):
                i = c["id"]
                bank = {}
                for arm, traces in probes.items():
                    t = traces[i]
                    v = deltas[1].get(i, {}).get(arm, self.z)
                    a = self.score(c, t, site, v)
                    bank[arm] = dict(answer=t.answer, score=None if a is None else -a)
                    if self.dry:
                        bank[arm]["score"] = float(arm == "donor")
                row = rules.transport_row(
                    c,
                    block[j ^ 1],
                    bank,
                    i in deltas[1] and probes["zero"][i].usable(site),
                    not self.dry,
                )
                reports.append(row)
                append(out / "swap.jsonl", dict(id=i, format=key, bank=bank, row=row))
        return rules.swap(reports, 4 if key == "story" else 8)

    def actions(self, site: str, doses: dict, after: dict) -> dict:
        """All starts retained, including caps and no event."""
        out = self.out / site
        stories = []
        for group in [self.held[:8], self.held[8:]]:
            for arm in ARMS:
                vec = {
                    c["id"]: doses[arm if arm != "random" else "random_" + c["root"]] for c in group
                }
                traces = self.zero[1] if arm == "zero" else self.block(group, 1, site, arm, vec)
                for c in group:
                    i = c["id"]
                    t = traces[i]
                    row = free.story(c, arm, t.answer, after.get(i) if arm == "zero" else None)
                    row["score"] = (
                        self.score(c, t, site, vec[i]) if not self.dry else float(arm == "full")
                    )
                    stories.append(row)
                    append(out / "stories.jsonl", row)
        jobs = self.base_jobs + self.jobs(site, doses["full"])
        for job in jobs:
            append(out / "jobs.jsonl", job)
        rec = rules.execution(stories, jobs)
        save(out / "execution.json", rec)
        return rec
