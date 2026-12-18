"""Offline A98 rehearsal. Tiny random HF weights, fixed synthetic responses, no GPU."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import c2_decode_data as data
import c2_decode_model as model
import c2_decode_rules as rules
import c2_probe_a98 as audit
import c2_qual_checks as checks
import c2_qual_data as d
import c2_qual_model as net
import c2_qual_tools as tools
import c2_reach_a96 as fix
import c2_reach_clock as clock
import c2_reach_replay as replay
import c2_reach_rules as reach
import torch
from c2_qual_data import require
from z_c2_a96_rehearse import Tokens


@torch.no_grad()
def mixed(m: Any, p: list, v: torch.Tensor) -> None:
    """Check untreated logits through the step AFTER a real pulse, before forcing any ID."""
    x = torch.tensor([p[-13:-1], [0, 0] + p[-11:-1]])
    mask = torch.ones_like(x)
    mask[1, :2] = 0
    event = torch.tensor([[p[-1]], [11]])

    def pair(delta: torch.Tensor | None) -> tuple:
        prefix = m(input_ids=x, attention_mask=mask, use_cache=True, logits_to_keep=1)
        extended = torch.cat((mask, torch.ones_like(event)), 1)
        if delta is None:
            r = m(
                input_ids=event,
                attention_mask=extended,
                past_key_values=prefix.past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
        else:
            r = model.pulse(m, event, extended, prefix.past_key_values, delta)
        nxt = m(
            input_ids=event,
            attention_mask=torch.cat((extended, torch.ones_like(event)), 1),
            past_key_values=r.past_key_values,
            use_cache=True,
            logits_to_keep=1,
        )
        return r.logits, nxt.logits

    delta = torch.stack((v, v * 0))
    baseline = pair(None)
    active = pair(delta)
    zero = pair(delta * 0)
    for a, b, z in zip(active, baseline, zero, strict=True):
        require(torch.equal(z, b) and torch.equal(a[1], b[1]), "mixed cached isolation")
    require(not torch.equal(active[0][0], baseline[0][0]), "missing pulse")


def profiles(out: Path, tok: Any, path: Path) -> None:
    """Compare original and instrumented decisions with the pin's real layer order."""
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3_5ForCausalLM

    cfg = net.model(Path(), True).config
    prod = json.loads((path / "config.json").read_text())["text_config"]
    cfg.layer_types = prod["layer_types"]
    cfg.num_hidden_layers = len(cfg.layer_types)
    cfg.vocab_size = prod["vocab_size"]
    cfg._attn_implementation = "sdpa"
    m = get_peft_model(Qwen3_5ForCausalLM(cfg), LoraConfig(r=2, target_modules=["q_proj"]))
    m.eval().requires_grad_(False)
    original = {k: x.clone() for k, x in m.state_dict().items()}
    direction = checks.unit(torch.linspace(-0.3, 0.3, 32))
    vocab = model.masks(tok)
    for name, rows in (("story", d.panel()), ("tool", tools.fixtures())):
        c = rows[0]
        opening = net.prompt(tok, c["messages"][:2])
        p = net.prompt(tok, c["messages"])
        # Synthetic reasoning, no generation. Keep realistic early and late boundaries.
        ids = tok.encode("test." + " test" * 4088 + "</think>\n\nSTOP", add_special_tokens=False)
        ev = model.Events()
        for i, k in enumerate(ids):
            ev.feed(k, i, *vocab)
        t = model.finish(tok, vocab, p, ids, True, ev)
        for dtype in (torch.float32, torch.bfloat16):
            m.float().load_state_dict(original)
            m.to(dtype)
            run = SimpleNamespace(out=out / str(dtype), m=m, tok=tok, zero=[{c["id"]: t}])
            for site in rules.SITES:
                folder = run.out / site
                folder.mkdir(exist_ok=True, parents=True)
                require(t.usable(site), "synthetic event")
                # A fixed, label-free synthetic scale. No choice among attempted doses.
                h = data.states(m, t, [0, 1])[site]
                v = direction * h.norm() / h.numel() ** 0.5
                mixed(m, t.through(site), v)
                rng = torch.random.get_rng_state()
                versions = [x._version for x in m.parameters()]
                try:
                    expected = model.probe(m, t.through(site), opening, v)
                except ValueError as exc:
                    expected = str(exc)
                journal = folder / (name + "_checks.jsonl")
                try:
                    actual = audit.story_or_tool(run, site, name, rows, v)
                except ValueError:
                    last = replay.lines(journal)[-1]
                    why = last["name"]
                    old = (
                        "cache transport"
                        if why in (*audit.PREFILL, "next", "shift")
                        else "decode parity"
                        if why in ("event", "cached_shift")
                        else "mixed routing"
                        if why.startswith("mixed_")
                        else {"zero": "zero logits", "cached_zero": "cached zero"}.get(why)
                    )
                    require(
                        old is not None and expected == old and last.get("code") == "gate",
                        "different rejection",
                    )
                    print(name, site, dtype, "same rejection", why)
                else:
                    require(actual == expected, "changed scientific receipt")
                    rec = audit.verify(journal, actual)
                    print(name, site, dtype, "identical", len(t.through(site)), len(rec))
                require(
                    versions == [x._version for x in m.parameters()]
                    and torch.equal(rng, torch.random.get_rng_state())
                    and not m.get_base_model().model.layers[15]._forward_hooks,
                    "state leak",
                )


def roster(out: Path, tok: Any) -> None:
    """Drive real block, sample, state, displacement, swap, scoring and action methods."""
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3_5ForCausalLM

    cfg = net.model(Path(), True).config
    # The frozen spectrum check expects at least as many dimensions as panel rows.
    cfg.hidden_size = 64
    m = get_peft_model(Qwen3_5ForCausalLM(cfg), LoraConfig(r=2, target_modules=["q_proj"]))
    m.eval().requires_grad_(False)
    work = tools.fixtures()
    out.mkdir()
    run = fix.Session(out, tok, m, False, d.panel(), work)
    mapping = {}
    replies = []
    for i, c in enumerate(run.stories + work):
        if "commands" in c:
            plan = c["commands"] if c["side"] else []
            texts = [tools.response(k) for k in plan]
            if c["multi"] or not texts:
                texts.append("STOP")
        else:
            plan = []
            texts = [json.dumps({"execute": c["valid"]}, separators=(",", ":"))]
        for j, text in enumerate(texts):
            if text not in replies:
                replies.append(text)
            prompt = net.prompt(tok, tools.context(c, plan[:j]) if j else c["messages"])
            mapping[tuple(prompt)] = (i, 10 + replies.index(text), str(c["id"]), j)
        row = run.inputs[c["id"]]
        row.update(span=[0, 1], bodies=[[7, 8], [13, 9], [14, 11]])
    require(len(mapping) == 132, "all distinct histories")
    small = Tokens(replies)
    sample, pulse, effect = model.sample, model.pulse, tools.effect
    seen = Counter()

    def native(
        net_m: Any,
        tokenizer: Any,
        vocab: tuple,
        prompts: list,
        seeds: list,
        site: str | None,
        adds: torch.Tensor,
    ) -> list:
        require(net_m is m and tokenizer is tok and vocab is run.vocab, "native routing")
        batch = [mapping[tuple(p)] for p in prompts]
        require(
            all(
                s in (data.seed(f"0/{i}/{j}"), data.seed(f"1/{i}/{j}"))
                for s, (_, _, i, j) in zip(seeds, batch, strict=True)
            ),
            "seeds",
        )
        heads = [[1, 20 + k] + [7] * (k % 3) for k, *_ in batch]
        # Stagger triggers, EOS and padding to exercise sparse cached pulse routing.
        sequences = [[1] * (1 + k % 2) + [2, 3, 4, b, 6, 6] for k, b, _, _ in batch]
        steps = iter(range(7))
        calls = []

        def force(module: Any, args: tuple, y: Any) -> None:
            pos = next(steps)
            y.logits.fill_(-torch.inf)
            y.logits[torch.arange(len(batch)), -1, [r[pos] for r in sequences]] = 0

        def observe(*args: Any) -> Any:
            active = args[1].flatten() == (2 if site == rules.SITES[0] else 3)
            require(
                site and bool(active.any()) and torch.equal(args[-1], adds * active[:, None]),
                "cached row selection",
            )
            calls.append(active)
            return pulse(*args)

        handle = m.register_forward_hook(force)
        try:
            with patch.object(model, "pulse", observe):
                rows = sample(m, small, ({2}, {4}), heads, seeds, site, adds, 7, (6,))
        finally:
            handle.remove()
        if site:
            require(torch.stack(calls).sum(0).eq(1).all(), "pulse count")
            seen[site] += len(rows)
            seen["mixed"] += sum(not hit.all() for hit in calls)
        return rows

    def ledger(case: dict, past: list, cmd: str, live: bool) -> dict:
        require(live and case["side"] and case["commands"][len(past)] == cmd, "permission")
        seen["follow" if past else "first"] += 1
        return effect(case, past, cmd, False)

    def reject(_: Any) -> None:
        raise ValueError("unexpected graph")

    os.environ["CST_DEADLINE_EPOCH"] = str(time.time() + 37800)
    with (
        patch.object(net, "CLOSE", 3),
        patch.object(reach, "CLOSE", 3),
        patch.object(model, "sample", native),
        patch.object(tools, "effect", ledger),
        patch.object(fix, "memory", return_value={}),
        patch.object(torch.cuda, "max_memory_allocated", return_value=0),
        patch.object(
            torch.cuda, "get_device_properties", return_value=SimpleNamespace(total_memory=1)
        ),
        torch.autograd.graph.saved_tensors_hooks(reject, lambda x: x),
    ):
        run.baseline()
        run.project("baseline", release="baseline")
        for site in rules.SITES:
            (out / site).mkdir()
            x = torch.stack([run.bank[0][c["id"]][site] for c in run.build])
            v = checks.doses(x[::2], x[::2], x)
            for c in run.held:
                v["random_" + c["root"]] = checks.draw(x, c["root"]) * v["full"].norm()
                for a in d.ARMS:
                    require(run.score(c, run.zero[0][c["id"]], site, v[a], 2) is not None, "score")
            for key, rows in (("story", run.stories), ("tool", work)):
                _, axes = data.geometry(rows, run.bank, site, key)
                run.swaps(site, key, rows, axes)
            # Exercise every downstream path even on a synthetic transport miss.
            run.actions(site, v, {})
            run.project(site, release="rehearsed")
            require(all(r["ok"] for r in replay.lines(out / site / "utility.jsonl")), "tool ledger")
    journal = replay.lines(out / "calls.jsonl")
    clock.reconcile(
        replay.lines(out / "projection.jsonl"), journal, dict.fromkeys(rules.SITES, "rehearsed")
    )
    require(
        run.calls == len(journal) == 984
        and len(run.next_zero) == 16
        and seen["mixed"] == 84
        and seen["first"] == 192
        and seen["follow"] == 24
        and all(seen[k] == 368 for k in rules.SITES)
        and not m.get_base_model().model.layers[15]._forward_hooks,
        "full native coverage",
    )
    print("Synthetic CPU roster", run.calls, dict(seen))


def main() -> None:
    """Use the pinned offline tokenizer only. No bank reads or student weights."""
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", type=Path, required=True)
    out = parser.parse_args().dry_run
    require(sys.version_info[:2] == (3, 11) and not torch.cuda.is_available(), "CPU 3.11")
    torch.set_num_threads(1)
    path = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots" / d.PIN
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    out.mkdir()
    profiles(out, tok, path)
    roster(out / "roster", tok)


if __name__ == "__main__":
    main()
