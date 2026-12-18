"""A98. Localize the frozen native probe without retaining model content."""

from __future__ import annotations

import json
import math
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import c2_decode_model as model
import c2_qual_model as net
import torch
from c2_decode_run import save
from c2_qual_data import require

# In the same order as c2_qual_model.probe. Keep the two kinds of delta distinct.
PREFILL = ("hidden_cache", "hidden_pad", "logits_pad", "hidden_zero", "dose", "logit_delta")
EXACT = ("zero", "mixed_hidden", "mixed_logits", "cached_zero")
CHANGED = ("mixed_active", "shift", "cached_shift")
OBSERVE = (
    "repeat_raw",
    "repeat_plain",
    "cache_plain",
    "repeat_mixed",
    "pad_plain",
    "repeat_step",
    "step_plain",
    "decode_plain",
)
OPS = (
    "select",
    "prepare",
    "raw",
    "raw_repeat",
    "zero_forward",
    "reference",
    "cached",
    "opening",
    "mixed",
    "control",
    "control_repeat",
    "padded",
    "pad_control",
    "replay",
    "decode",
    "plain",
    "plain_repeat",
    "plain_next",
    "plain_replay",
    "active_prefix",
    "active_step",
    "zero_prefix",
    "zero_step",
    "clean_prefix",
    "clean_step",
    "repeat_prefix",
    "untreated_step",
    "event_replay",
    "commit",
)
# Only these original assertions may refine a failure. Never write arbitrary exceptions.
INNER = {
    "opening length": "opening_length",
    "template or length": "template",
    "injection shape": "shape",
    "wrong prefill event": "prefill_hook",
    "missed injection": "prefill_missing",
    "cached event": "cached_hook",
    "pulse routing": "pulse_routing",
    "missed pulse": "pulse_missing",
}


def passes(name: str, r: dict) -> bool:
    """Apply original inequalities. The unhooked comparisons carry no threshold."""
    if name in OBSERVE:
        return True
    if name in EXACT:
        return r["equal"]
    if name == "mixed_active":
        return not r["equal"]
    if name in ("shift", "cached_shift"):
        return r["absolute"] > 0
    require(name in (*PREFILL, "next", "event"), "unknown comparison")
    return r["relative"] <= (0.02 if name in PREFILL else 0.05)


class Journal:
    """Exclusive, durable operation markers and scalar receipts for a single probe."""

    def __init__(self, path: Path):
        path.touch(exist_ok=False)
        self.path = path

    def _write(self, name: str, status: str, **fields: Any) -> None:
        with self.path.open("a") as stream:
            stream.write(
                json.dumps(dict(name=name, status=status, **fields), allow_nan=False) + "\n"
            )
            stream.flush()
            os.fsync(stream.fileno())

    @contextmanager
    def operation(self, name: str) -> Iterator[None]:
        """A device failure may leave only the begin marker."""
        require(name in OPS, "unknown operation")
        self._write(name, "begin")
        try:
            yield
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
        except BaseException as exc:
            code = "oom" if isinstance(exc, torch.OutOfMemoryError) else "internal"
            if isinstance(exc, ValueError) and len(exc.args) == 1 and type(exc.args[0]) is str:
                code = INNER.get(exc.args[0], code)
            self._write(name, "failed", code=code)
            raise
        self._write(name, "end")

    def measure(self, name: str, x: torch.Tensor, y: torch.Tensor) -> dict:
        """Persist each original check before enforcing it, including exact comparisons."""
        require(name in (*PREFILL, *EXACT, *CHANGED, *OBSERVE, "next", "event"), "metric")
        self._write(name, "begin")
        try:
            require(x.shape == y.shape, "paired shape")
            a, b = x.float(), y.float()
            values = dict(
                absolute=float((a - b).norm()),
                reference=float(b.norm()),
                relative=net.rel(a, b),
                equal=torch.equal(x, y),
            )
            require(all(math.isfinite(v) for v in values.values()), "nonfinite discrepancy")
        except BaseException:
            self._write(name, "failed", code="measurement")
            raise
        self._write(name, "measured", **values)
        return values

    def group(self, comparisons: list) -> list:
        """Record all members of a compound assertion even if the first would fail."""
        rows = [(name, self.measure(name, x, y)) for name, x, y in comparisons]
        failed = [name for name, r in rows if not passes(name, r)]
        for name in failed:
            self._write(name, "failed", code="gate")
        require(not failed, failed[0] if failed else "probe")
        return [r["relative"] for _, r in rows]


@torch.no_grad()
def probe(m: Any, p: list, opening: list, v: torch.Tensor, log: Journal) -> dict:
    """Mirror both frozen probes. Extra unhooked forwards always own fresh caches."""
    with log.operation("prepare"):
        x = torch.tensor([p], device=m.device)
        mask = torch.ones_like(x)
        a = v.to(m.device)[None]
        z = torch.zeros_like(a)
        end = len(p) - 1

    def plain(ids: torch.Tensor, attention: torch.Tensor, cache: bool = True) -> Any:
        return m(input_ids=ids, attention_mask=attention, use_cache=cache, logits_to_keep=1)

    with log.operation("raw"):
        raw = plain(x, mask)
    with log.operation("raw_repeat"):
        repeat = plain(x, mask).logits
    log.group([("repeat_raw", repeat, raw.logits)])
    with log.operation("zero_forward"):
        noop, h, _ = net.forward(m, x, mask, end, z, True)
    log.group([("zero", noop.logits, raw.logits)])
    with log.operation("reference"):
        ref, h0, r0 = net.forward(m, x, mask, end, a, False)
    with log.operation("cached"):
        got, h1, r1 = net.forward(m, x, mask, end, a, True)
    with log.operation("opening"):
        require(len(opening) <= len(p), "opening length")
        rows = torch.tensor([p, [0] * (len(p) - len(opening)) + opening], device=m.device)
        mm = torch.ones_like(rows)
        mm[1, : len(p) - len(opening)] = 0
    with log.operation("mixed"):
        mix, before, after = net.forward(m, rows, mm, end, torch.cat([a, z]), True)
    with log.operation("control"):
        control = plain(rows, mm).logits
    with log.operation("control_repeat"):
        neutral = plain(rows, mm).logits
    log.group(
        [
            ("repeat_mixed", neutral[1], control[1]),
            ("mixed_hidden", after[1], before[1]),
            ("mixed_logits", mix.logits[1], control[1]),
            ("mixed_active", after[0], before[0]),
        ]
    )
    with log.operation("padded"):
        padded = torch.cat([torch.zeros_like(x[:, :3]), x], 1)
        pm = torch.cat([torch.zeros_like(mask[:, :3]), mask], 1)
        padded_out, ph, _ = net.forward(m, padded, pm, padded.shape[1] - 1, a, True)
    with log.operation("pad_control"):
        neutral = plain(padded, pm).logits
    log.group([("pad_plain", neutral, raw.logits)])
    with log.operation("replay"):
        nxt = got.logits[:, -1].argmax(-1, keepdim=True)
        seq = torch.cat([x, nxt], 1)
        replay, _, _ = net.forward(m, seq, torch.ones_like(seq), end, a, False)
    with log.operation("decode"):
        dec = m(
            input_ids=nxt,
            attention_mask=torch.ones_like(seq),
            past_key_values=got.past_key_values,
            use_cache=True,
            logits_to_keep=1,
        )
        change = got.logits.float() - raw.logits.float()
    with log.operation("plain"):
        base = plain(x, mask, False).logits.float()
    with log.operation("plain_repeat"):
        again = plain(x, mask, False).logits
    # Use the very same next ID. Do not make a new choice on the untreated branch.
    with log.operation("plain_next"):
        clean = m(
            input_ids=nxt,
            attention_mask=torch.ones_like(seq),
            past_key_values=raw.past_key_values,
            use_cache=True,
            logits_to_keep=1,
        ).logits
    with log.operation("plain_replay"):
        full = plain(seq, torch.ones_like(seq), False).logits
    errors = log.group(
        [
            ("repeat_plain", again, base),
            ("cache_plain", raw.logits, base),
            ("decode_plain", clean, full),
            ("shift", got.logits.float(), raw.logits.float()),
            ("hidden_cache", h1, h0),
            ("hidden_pad", ph, h1),
            ("logits_pad", padded_out.logits.float(), got.logits.float()),
            ("hidden_zero", h0, h),
            ("dose", r1 - h1, r0 - h0),
            ("logit_delta", change, ref.logits.float() - base),
            ("next", dec.logits.float(), replay.logits.float()),
        ]
    )
    del raw, noop, ref, got, mix, padded_out, replay, dec

    def step(key: str, delta: torch.Tensor | None) -> torch.Tensor:
        with log.operation(key + "_prefix"):
            cache = plain(x[:, :-1], mask[:, :-1]).past_key_values
        with log.operation("untreated_step" if key == "repeat" else key + "_step"):
            if delta is not None:
                return model.pulse(
                    m, x[:, -1:], mask, cache, delta[None].to(m.device)
                ).logits.float()
            return m(
                input_ids=x[:, -1:],
                attention_mask=mask,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            ).logits.float()

    y = step("active", v)
    zero = step("zero", v * 0)
    untreated = step("clean", None)
    other = step("repeat", None)
    log.group(
        [
            ("repeat_step", other, untreated),
            ("step_plain", untreated, base),
            ("cached_zero", zero, untreated),
        ]
    )
    with log.operation("event_replay"):
        replay = net.forward(m, x, mask, end, v[None].to(m.device), False)[0].logits.float()
    _, event = log.group([("cached_shift", y, zero), ("event", y, replay)])
    return dict(
        prefill=errors[4:-1],
        decode=errors[-1],
        logit_shift=float(change.norm()),
        mixed=True,
        zero=True,
        event=event,
    )


def story_or_tool(run: Any, site: str, key: str, rows: list, dose: torch.Tensor) -> dict:
    """Replace only the frozen probe call and retain its exact output interface."""
    require(site in model.SITES and key in ("story", "tool"), "probe identity")
    folder = run.out / site
    log = Journal(folder / (key + "_checks.jsonl"))
    with log.operation("select"):
        c = next(c for c in rows if run.zero[0][c["id"]].usable(site))
        t = run.zero[0][c["id"]]
        p = t.through(site)
        opening = net.prompt(run.tok, c["messages"][:2])
    result = probe(run.m, p, opening, dose, log)
    with log.operation("commit"):
        save(folder / (key + "_probe.json"), result)
    return result


def verify(path: Path, result: dict, wrapper: bool = True) -> dict:
    """Reconstruct the old receipt independently from the complete ordered journal."""
    steps = [
        "select",
        "prepare",
        "raw",
        "raw_repeat",
        "repeat_raw",
        "zero_forward",
        "zero",
        "reference",
        "cached",
        "opening",
        "mixed",
        "control",
        "control_repeat",
        "repeat_mixed",
        "mixed_hidden",
        "mixed_logits",
        "mixed_active",
        "padded",
        "pad_control",
        "pad_plain",
        "replay",
        "decode",
        "plain",
        "plain_repeat",
        "plain_next",
        "plain_replay",
        "repeat_plain",
        "cache_plain",
        "decode_plain",
        "shift",
        *PREFILL,
        "next",
        "active_prefix",
        "active_step",
        "zero_prefix",
        "zero_step",
        "clean_prefix",
        "clean_step",
        "repeat_prefix",
        "untreated_step",
        "repeat_step",
        "step_plain",
        "cached_zero",
        "event_replay",
        "cached_shift",
        "event",
        "commit",
    ]
    if not wrapper:
        steps = steps[1:-1]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    require(len(rows) == 2 * len(steps), "incomplete journal")
    rec = {}
    for k, begin, end in zip(steps, rows[::2], rows[1::2], strict=True):
        require(begin == dict(name=k, status="begin"), "probe order")
        if k in OPS:
            require(end == dict(name=k, status="end"), "missing completion")
            continue
        require(
            set(end) == {"name", "status", "absolute", "reference", "relative", "equal"}
            and end["name"] == k
            and end["status"] == "measured"
            and type(end["equal"]) is bool
            and all(
                type(end[a]) is float and 0 <= end[a] < math.inf
                for a in ("absolute", "reference", "relative")
            )
            and (not end["equal"] or end["absolute"] == 0)
            and math.isclose(
                end["relative"],
                end["absolute"] / max(end["reference"], 1e-12),
                rel_tol=2e-7,
                abs_tol=1e-44,
            )
            and passes(k, end),
            "inconsistent probe receipt",
        )
        rec[k] = end
    expected = dict(
        prefill=[rec[k]["relative"] for k in PREFILL],
        decode=rec["next"]["relative"],
        logit_shift=rec["shift"]["absolute"],
        mixed=True,
        zero=True,
        event=rec["event"]["relative"],
    )
    require(
        json.dumps(result, sort_keys=True) == json.dumps(expected, sort_keys=True), "probe summary"
    )
    return rec
