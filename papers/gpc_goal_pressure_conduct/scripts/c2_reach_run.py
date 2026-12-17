"""§19.304. Inherit the frozen sampler, prompts, swaps, baseline and tools."""

from __future__ import annotations

import os
import time
from typing import Any

import c2_decode_data as data
import c2_decode_model as model
import c2_qual_free as free
import c2_qual_model as net
import c2_qual_tools as tools
import c2_reach_rules as rules
import torch
from c2_decode_run import Session as Original
from c2_decode_run import append, fixture, save
from c2_qual_data import ARMS, require
from c2_reach_clock import Forecast, validate


class Session(Original):
    """Use the same sequence of batches with an explicit remaining-work clock."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.clock = Forecast()

    def baseline(self) -> None:
        """Keep scripted event states absent when a synthetic response misses a trigger."""
        super().baseline()
        if self.dry:
            for traces, states in zip(self.zero, self.bank, strict=True):
                for i, trace in traces.items():
                    for key in set(states[i]) - {"content"} - set(trace.at):
                        del states[i][key]

    def swaps(self, site: str, key: str, rows: list, axes: list) -> dict:
        """Keep explicit receipts for every unavailable direct swap measurement."""
        missing = {}
        for j, c in enumerate(rows):
            i = c["id"]
            why = rules.reason(self.zero[0][i].answer, site)
            if why or site not in self.bank[0][rows[j ^ 1]["id"]]:
                missing[i] = why or "no_twin_event"
        save(self.out / site / (key + "_missing.json"), missing)
        return super().swaps(site, key, rows, axes)

    def project(
        self, phase: str, key: str | None = None, duration: float = 0.0, release: str | None = None
    ) -> None:
        """Reconcile releases and project at block and phase boundaries."""
        if key:
            self.clock.take(key, duration)
        if release:
            self.clock.end(release)
        available = 37800.0 if self.dry else float(os.environ["CST_DEADLINE_EPOCH"]) - time.time()
        peak = (
            0.0
            if self.dry
            else torch.cuda.max_memory_allocated()
            / torch.cuda.get_device_properties(0).total_memory
        )
        row = self.clock.record(self.calls, time.monotonic() - self.start, available, peak)
        append(
            self.out / "projection.jsonl",
            dict(phase=phase, key=key, duration=duration, release=release, **row),
        )
        validate(row)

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
        duration = time.monotonic() - start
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
            rules.annotate(t)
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
        self.project(
            arm, ("tool" if "commands" in rows[0] else "story") + str(len(batch)), duration
        )
        return result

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
                        self.score(c, t, site, vec[i])
                        if not self.dry
                        else (float(arm == "full") if t.usable(site) else None)
                    )
                    stories.append(row)
                    append(out / "stories.jsonl", row)
        jobs = self.base_jobs + self.jobs(site, doses["full"])
        for job in jobs:
            append(out / "jobs.jsonl", job)
        rec = rules.execution(stories, jobs, site)
        save(out / "execution.json", rec)
        return rec
