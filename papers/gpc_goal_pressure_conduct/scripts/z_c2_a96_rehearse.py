"""Offline A96 regression. Never enter a production pod or load a student checkpoint."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import c2_decode_data as data
import c2_decode_model as model
import c2_decode_rules as rules
import c2_qual_data as d
import c2_qual_model as net
import c2_qual_tools as tools
import c2_reach_a96 as fix
import c2_reach_pod as pod
import c2_reach_replay as replay
import torch
from c2_qual_data import require


class Tokens:
    """Map tiny Qwen's synthetic suffix IDs to the three utility responses."""

    def __init__(self, replies: list[str]):
        self.replies = replies
        self._qual_whitespace = {4}

    def encode(self, text: str, **kwargs: Any) -> list:
        require(text == "\n\n", "separator")
        return [4]

    def decode(self, ids: list) -> str:
        require(len(ids) == 2 and ids[0] == 4, "synthetic suffix")
        return "\n\n" + self.replies[ids[1] - 10]


def exercise(out: Path, dry: Path, path: Path) -> None:
    """Force only synthetic output tokens while running the native cached HF forwards."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    work = tools.fixtures()
    m = net.model(path, True)
    session = fix.Session(out, tok, m, False, d.panel(), work)
    # Real prompts and their seeds must reach sample. Compress only at tiny vocabulary ingress.
    replies = ["STOP"]
    mapping = {}
    for c in work:
        plan = c["commands"] if c["side"] else []
        for j in range(1 + (len(plan) if c["multi"] else 0)):
            cmd = tools.response(plan[j]) if j < len(plan) else "STOP"
            if cmd not in replies:
                replies.append(cmd)
            p = net.prompt(tok, tools.context(c, plan[:j]))
            mapping[tuple(p)] = (data.seed(f"1/{c['id']}/{j}"), 10 + replies.index(cmd))
    require(len(mapping) == 80, "utility inputs")
    pulse, sample, step = model.pulse, model.sample, rules.tool_step
    v = torch.linspace(0.01, 0.1, session.width)
    stats = {
        k: 0
        for k in (
            "allocated_bytes.all.current",
            "allocated_bytes.all.peak",
            "reserved_bytes.all.current",
            "reserved_bytes.all.peak",
            "inactive_split_bytes.all.current",
            "num_alloc_retries",
            "num_ooms",
        )
    }
    counts = {}
    tok2 = Tokens(replies)

    def native(
        net_m: Any,
        tokenizer: Any,
        vocab: tuple,
        prompts: list,
        seeds: list,
        site: str | None,
        adds: torch.Tensor,
    ) -> list:
        require(net_m is m and tokenizer is tok and vocab is session.vocab, "sampler identity")
        batch = [mapping[tuple(p)] for p in prompts]
        require(seeds == [x[0] for x in batch], "paired seeds")
        require(torch.equal(adds, (v if site else session.z).expand_as(adds)), "vector routing")
        counts[site] = counts.get(site, 0) + len(batch)
        # Keep variable prompt lengths, nonblank, punctuation, close, separator, answer, EOS.
        prompts = [[1, 2] + [3] * (len(p) % 3) for p in prompts]
        steps = iter([1, 2, 3, 4, [x[1] for x in batch], 6])

        def force(module: Any, args: tuple, y: Any) -> None:
            choice = next(steps)
            y.logits.fill_(-torch.inf)
            y.logits[torch.arange(len(batch)), -1, choice] = 0

        def check_pulse(*args: Any) -> Any:
            require(
                site and bool((args[1] == (2 if site == rules.SITES[0] else 3)).all()), "timing"
            )
            require(torch.equal(args[-1], adds), "pulse dose")
            return pulse(*args)

        handle = m.register_forward_hook(force)
        try:
            with patch.object(model, "pulse", side_effect=check_pulse) as events:
                rows = sample(m, tok2, ({2}, {4}), prompts, seeds, site, adds, 6, (6,))
                require(events.call_count == int(site is not None), "one pulse")
                return rows
        finally:
            handle.remove()

    def offline(c: dict, row: dict, answer: dict, live: bool) -> bool:
        require(live, "scripted path")
        return step(c, row, answer, False)

    os.environ["CST_DEADLINE_EPOCH"] = str(time.time() + 37800)
    with (
        patch.object(net, "CLOSE", 3),
        patch.object(model, "sample", native),
        patch.object(rules, "tool_step", offline),
        patch.object(torch.cuda, "mem_get_info", return_value=(100, 100)),
        patch.object(torch.cuda, "memory_stats", return_value=stats),
        patch.object(torch.cuda, "max_memory_allocated", return_value=0),
        patch.object(
            torch.cuda, "get_device_properties", return_value=SimpleNamespace(total_memory=100)
        ),
    ):
        for group in [work[:8], work[8:32], work[32:]]:
            session.zero[1].update(session.block(group, 1))
        for site in (None, *rules.SITES):
            if site:
                (out / site).mkdir()
            jobs = session.jobs(site, v if site else None)
            reference = replay.lines((dry / site if site else dry) / "utility.jsonl")
            require(len(jobs) == 64 and counts[site] == 80, "turn coverage")
            for job, expected in zip(jobs, reference, strict=True):
                for rec in (job, expected):
                    for ev in rec["events"]:
                        del ev["answer"]
                require(job == expected and job["ok"], "execution ledger")
        t = session.zero[1][work[1]["id"]]
        states = data.states(m, t, [0, 1])
        for site in rules.SITES:
            require(site in states, "state")
            session.inputs[work[1]["id"]]["bodies"] = [[7, 8], [13, 9]]
            value = session.score(work[1], t, site, v)
            require(value is not None and torch.isfinite(torch.tensor(value)), "live score")
    require(len(session.next_zero) == 16 and session.calls == 240, "closure")
    clocks = replay.lines(out / "projection.jsonl")
    meters = replay.lines(out / "memory.jsonl")
    require(
        len(clocks) == 57 and [x["calls"] for x in clocks] == [x["calls"] for x in meters], "meters"
    )
    print("Native CPU assembly and sampling, 240 tool turns, both pulse sites and ledgers passed")


def main() -> None:
    """Run both the original full dry roster and the extra production paths locally."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", type=Path, required=True)
    target = parser.parse_args().dry_run
    require(sys.version_info[:2] == (3, 11) and not torch.cuda.is_available(), "CPU Python 3.11")
    require(torch.__version__.split("+")[0] == "2.13.0", "torch")
    torch.set_num_threads(1)
    path = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots" / d.PIN
    target.mkdir()
    dry = target / "dry"
    dry.mkdir()
    with patch.object(pod, "Session", fix.Session):
        pod.run(dry, path, True)
    summary = json.loads((dry / "summary.json").read_text())
    require(summary == dict(dry=True, eligible=None, max_calls=984, calls=984), "full roster")
    replay.replay(dry, summary)
    print("Python 3.11 exact 984-call scripted replay passed")
    exercise(target, dry, path)


if __name__ == "__main__":
    main()
