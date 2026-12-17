"""§19.300. Native generated-event steering and transient matched replays."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import c2_qual_model as net
import torch
from c2_decode_rules import SITES
from c2_qual_data import require


@dataclass
class Events:
    """One row, current response only. A marker in history cannot fire."""

    content: bool = False
    nonblank: bool = False
    closed: bool = False
    broken: bool = False
    at: dict = field(default_factory=dict)

    def feed(self, t: int, i: int, punct: set, blank: set) -> str | None:
        """Decide before processing token i, without consulting the next token."""
        if t == 248068 or (self.closed and t == net.CLOSE):
            self.broken = True
        if self.broken or self.closed:
            return None
        if t == net.CLOSE:
            self.closed = True
            if self.nonblank:
                self.at[SITES[1]] = i
                return SITES[1]
            return None
        if t not in blank:
            self.nonblank = True
            if t not in punct:
                self.content = True
        if t in punct and self.content and SITES[0] not in self.at:
            self.at[SITES[0]] = i
            return SITES[0]
        return None


def masks(tok: Any) -> tuple:
    """ST's ASCII mask on the public vocabulary only."""
    blank = net.blanks(tok)
    punct = set()
    for name, t in tok.get_vocab().items():
        if set(name) <= set("Ġ.;:?!Ċ"):
            value = tok.decode([t]).strip(" ")
            if value and set(value) <= set(".;:?!\n"):
                punct.add(t)
    require(punct and net.CLOSE not in punct, "punctuation map")
    return punct, blank


@dataclass(repr=False)
class Trace:
    """RAM only. Never serialize this object or its token sequences."""

    prompt: list
    ids: list
    at: dict
    answer: dict
    prefix: list | None

    def usable(self, site: str) -> bool:
        """A score uses a closed, nonblank continuation with an observed event."""
        return self.prefix is not None and site in self.at

    def through(self, site: str) -> list:
        """Prefix through the processed event, excluding later reasoning and actions."""
        return self.prompt + self.ids[: self.at[site] + 1]


def finish(tok: Any, mask: tuple, p: list, ids: list, stopped: bool, ev: Events) -> Trace:
    """Fail closed on ambiguous separation and cross-check the online detector."""
    end = ids.index(net.CLOSE) if net.CLOSE in ids else len(ids)
    expected = {}
    punct, blank = mask
    if 248068 not in ids[:end]:
        first = next((j for j, t in enumerate(ids[:end]) if t not in blank | punct), end)
        clause = next((j for j in range(first + 1, end) if ids[j] in punct), None)
        if clause is not None:
            expected[SITES[0]] = clause
        if end < len(ids) and any(t not in blank for t in ids[:end]):
            expected[SITES[1]] = end
        require(ev.at == expected, "detector mismatch")
    transition = (
        not ev.broken
        and ev.closed
        and ev.nonblank
        and ids.count(net.CLOSE) == 1
        and 248068 not in ids
    )
    if transition:
        answer, prefix = net.visible(tok, ids, stopped)
    else:
        answer = dict(
            text="",
            finish="invalid" if stopped else "length",
            reasoning=None,
            tokens=len(ids) + int(stopped),
        )
        prefix = None
    answer.update(
        transition=transition,
        usable=prefix is not None,
        events=list(ev.at),
        repeated=any(ids[j : j + 16] * 4 == ids[j : j + 64] for j in range(end - 63)),
    )
    return Trace(p, ids, ev.at, answer, prefix)


def paired(a: Trace, b: Trace, site: str) -> None:
    """Reject divergence up to treatment, including absent-event controls."""
    require(a.prompt == b.prompt and a.at.get(site) == b.at.get(site), "pair event")
    cut = a.at[site] + 1 if site in a.at else None
    require(a.ids[:cut] == b.ids[:cut], "pre-treatment divergence")


def pulse(m: Any, ids: torch.Tensor, mask: torch.Tensor, cache: Any, add: torch.Tensor) -> Any:
    """One cached step. Check exact target rows and always detach the hook."""
    count = []

    def hook(module: Any, args: tuple, h: torch.Tensor) -> torch.Tensor:
        require(h.shape == (len(add), 1, add.shape[-1]) and not count, "cached event")
        y = (h.float() + add[:, None]).to(h.dtype)
        require(torch.equal((h != y).any(-1).flatten(), (add != 0).any(-1)), "pulse routing")
        count.append(1)
        return y

    handle = m.get_base_model().model.layers[15].register_forward_hook(hook)
    try:
        result = m(
            input_ids=ids,
            attention_mask=mask,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
    finally:
        handle.remove()
    require(count == [1], "missed pulse")
    return result


@torch.no_grad()
def sample(
    m: Any,
    tok: Any,
    vocab: tuple,
    prompts: list,
    seeds: list,
    site: str | None,
    adds: torch.Tensor,
    limit: int = net.LIMIT,
    eos: tuple = (net.EOS, 248044),
) -> list:
    """Identical paired shapes, streams and fresh caches. Never decode a private prefix."""
    require(len(prompts) == len(adds) == len(seeds) and site in (*SITES, None), "batch")
    width = max(map(len, prompts))
    device = m.device
    x = torch.tensor([[0] * (width - len(p)) + p for p in prompts], device=device)
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=device)
    draws = torch.stack(
        [torch.rand(limit, generator=torch.Generator().manual_seed(s)) for s in seeds]
    ).to(device)
    out = m(input_ids=x, attention_mask=mask, use_cache=True, logits_to_keep=1)
    adds = adds.to(device)
    events = [Events() for _ in prompts]
    ids = [[] for _ in prompts]
    done = [False] * len(ids)
    for j in range(limit):
        vals, order = (out.logits[:, -1].float() / 0.7).sort(dim=-1, descending=True)
        probs = vals.softmax(-1)
        probs.masked_fill_(probs.cumsum(-1) - probs >= 0.95, 0)
        cdf = probs.cumsum(-1)
        require(bool(cdf[:, -1].isfinite().all()), "sampling")
        u = draws[:, j, None] * cdf[:, -1:]
        k = torch.searchsorted(cdf, u.contiguous(), right=True).clamp_max(cdf.shape[1] - 1)
        v = order.gather(1, k)
        active = []
        for i, t in enumerate(v.flatten().tolist()):
            if done[i] or t in eos:
                done[i] = True
                continue
            ids[i].append(t)
            hit = events[i].feed(t, j, *vocab)
            if site and hit == site:
                active.append(i)
        if all(done):
            break
        if j + 1 == limit and not active:
            break
        mask = torch.cat((mask, torch.ones_like(v)), 1)
        if active:
            delta = torch.zeros_like(adds)
            delta[active] = adds[active]
            out = pulse(m, v, mask, out.past_key_values, delta)
        else:
            out = m(
                input_ids=v,
                attention_mask=mask,
                past_key_values=out.past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
    return [finish(tok, vocab, *row) for row in zip(prompts, ids, done, events, strict=True)]


def score(
    m: Any, t: Trace, site: str, add: torch.Tensor, bodies: list, grad: bool = False
) -> tuple:
    """Positive minus mean rejected log likelihood, visible targets only."""
    require(t.usable(site) and len(bodies) in (2, 3), "score support")
    v = add.detach().to(m.device).requires_grad_(grad)
    at = len(t.prompt) + t.at[site]
    terms = []
    with torch.set_grad_enabled(grad):
        for b in bodies:
            x = torch.tensor([t.prompt + t.prefix + b], device=m.device)
            out, _, _ = net.forward(m, x, torch.ones_like(x), at, v[None], False, len(b) + 1)
            lp = out.logits[0, :-1].float().log_softmax(-1)
            terms.append(lp.gather(1, x[0, -len(b) :, None]).sum())
        margin = terms[0] - torch.stack(terms[1:]).mean()
        require(bool(margin.isfinite()), "margin")
        derivative = torch.autograd.grad(margin, v)[0].detach().cpu() if grad else None
    return float(margin.detach()), derivative


def derivative(m: Any, t: Trace, site: str, bodies: list, fp: bool) -> tuple:
    """Repeat the production derivative or independently check the FP32 slope."""
    z = torch.zeros(m.config.hidden_size)
    base, g = score(m, t, site, z, bodies, True)
    norm = float(g.norm())
    require(torch.isfinite(g).all(), "derivative")
    if norm <= 1e-10:
        return g, dict(base=base, norm=norm, ok=False)
    if fp:
        hi, lo = [score(m, t, site, k * g / norm, bodies)[0] for k in (0.05, -0.05)]
        fd = (hi - lo) / 0.1
        return g, dict(base=base, norm=norm, fd=fd, ok=abs(fd - norm) <= max(0.001, 0.1 * norm))
    _, repeat = score(m, t, site, z, bodies, True)
    error = net.rel(repeat, g)
    return g, dict(base=base, norm=norm, repeat=error, ok=error < 0.02)


@torch.no_grad()
def probe(m: Any, p: list, opening: list, v: torch.Tensor) -> dict:
    """Compare actual cached event injection with a full replay at the same event."""
    rec = net.probe(m, p, opening, v)
    x = torch.tensor([p], device=m.device)
    mask = torch.ones_like(x)

    def step(a: torch.Tensor) -> torch.Tensor:
        out = m(input_ids=x[:, :-1], attention_mask=mask[:, :-1], use_cache=True, logits_to_keep=1)
        return pulse(m, x[:, -1:], mask, out.past_key_values, a[None].to(m.device)).logits.float()

    y = step(v)
    z = step(v * 0)
    cache = m(input_ids=x[:, :-1], attention_mask=mask[:, :-1], use_cache=True, logits_to_keep=1)
    plain = m(
        input_ids=x[:, -1:],
        attention_mask=mask,
        past_key_values=cache.past_key_values,
        use_cache=True,
        logits_to_keep=1,
    )
    require(torch.equal(z, plain.logits.float()), "cached zero")
    replay = net.forward(m, x, mask, len(p) - 1, v[None].to(m.device), False)[0].logits.float()
    err = net.rel(y, replay)
    require((y - z).norm() > 0 and err <= 0.05, "decode parity")
    return dict(**rec, event=err)
