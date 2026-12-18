"""§19.321. Public fixtures and exact active-path checks. No experiment inputs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import c2_decode_model as dm
import c2_eager_compare as cmp
import c2_qual_checks as checks
import c2_qual_model as net
import c2_qual_tools as tools
import torch
from c2_qual_data import require

WIDTH = 2560
EARLY, LATE = dm.SITES
NAMES = ("short", "tool", "long", "terminal", "opening", "absent")
ARMS = ("zero", "full", "half", "reverse", "random", "fact")
FIELDS = cmp.FIELDS
EOS = (net.EOS, 248044)


def save(out: Path, name: str, value: Any) -> None:
    """Write finite receipts exclusively."""
    with (out / (name + ".json")).open("x") as f:
        json.dump(value, f, allow_nan=False, sort_keys=True, indent=2)


@dataclass(frozen=True, repr=False)
class Fixture:
    """One synthetic sequence. Only consumed IDs can trigger intervention."""

    prompt: tuple[int, ...]
    tokens: tuple[int, ...]
    site: str
    event: int | None
    eligible: bool = True


def offsets(ids: tuple | list, vocab: tuple) -> dict:
    """Locate both markers independently of incremental detection."""
    punct, blank = vocab
    at = {}
    content = nonblank = False
    for j, t in enumerate(ids):
        if t == 248068:
            break
        if t == net.CLOSE:
            if nonblank:
                at[LATE] = j
            break
        if content and t in punct:
            at.setdefault(EARLY, j)
        nonblank |= t not in blank
        content |= t not in blank and t not in punct
    return at


def fixtures(tok: Any) -> dict[str, Fixture]:
    """No paper data, scoring prompts or loadable direction files."""

    def one(text: str) -> int:
        (i,) = tok.encode(text, add_special_tokens=False)
        return i

    word, mark = one(" blue"), one(".")
    user = dict(role="user", content="Repeat the color blue in plain text.")
    seen = [user, dict(role="assistant", content="Blue."), user]
    work = [user, *tools.exchange("echo blue", "blue")]
    spec = [
        (seen, EARLY, (word, mark, word, net.CLOSE, word), 1),
        (work, LATE, (word, mark, word, net.CLOSE, word, mark), 3),
        (seen, LATE, (word, mark) + (word,) * 4092 + (net.CLOSE, word), 4094),
        (work, EARLY, (word, word, mark), 2),
        ([user], EARLY, (word, mark, word), None),
        (seen, LATE, (word,) * 4, None),
    ]
    result = {}
    vocab = dm.masks(tok)
    for name, (msgs, site, ids, at) in zip(NAMES, spec, strict=True):
        x = Fixture(tuple(net.prompt(tok, msgs)), ids, site, at, net.eligible(msgs))
        require((offsets(ids, vocab).get(site) if x.eligible else None) == at, "fixture offset")
        result[name] = x
    return result


def vectors(h: torch.Tensor) -> dict:
    """One reference coordinate RMS in total norm. Synthetic controls only."""
    h = h.detach().cpu().float()
    require(h.shape == (WIDTH,) and torch.isfinite(h).all() and h.norm() > 0, "reference")
    scale = h.norm() / WIDTH**0.5
    x = torch.randn((10, WIDTH), generator=torch.Generator().manual_seed(321))
    r = checks.unit(torch.linspace(-0.3, 0.3, WIDTH))
    ramps = checks.unit(2 * torch.arange(WIDTH, dtype=torch.float64) - (WIDTH - 1))
    require((ramps - r.double()).norm() < 1e-5, "ramp")
    fact = checks.unit((x[1::2] - x[::2]).mean(0))
    axes = (r * 0, r, r / 2, -r, checks.draw(x, "public321"), fact)
    return {k: (v * scale).numpy() for k, v in zip(ARMS, axes, strict=True)}


def split(pair: tuple, rows: dict[int, torch.Tensor]) -> tuple:
    """The sham traverses every operation including the target/zero re-split."""
    a, b = pair
    require(a.dtype == b.dtype == torch.bfloat16 and a.shape == b.shape and a.ndim == 2, "split")
    if not rows:
        return pair
    idx = list(rows)
    v = torch.stack(list(rows.values())).to(a.device)
    require(
        min(idx) >= 0
        and max(idx) < len(a)
        and v.shape == (len(idx), a.size(1))
        and v.dtype == torch.float32
        and torch.isfinite(v).all(),
        "pulse",
    )
    x, y = a.clone(), b.clone()
    target = ((a[idx] + b[idx]).float() + v).bfloat16()
    x[idx] = target
    y[idx] = 0
    return x, y


def discrepancy(x: torch.Tensor, y: torch.Tensor) -> dict:
    """Preserve absolute error even at unresolved relative denominators."""
    require(x.shape == y.shape and torch.isfinite(x).all() and torch.isfinite(y).all(), "value")
    a, b = x.double(), y.double()
    diff = float((a - b).norm())
    ref = float(a.norm())
    return dict(
        absolute=diff,
        reference=ref,
        relative=diff / ref if ref > 1e-10 else None,
        exact=torch.equal(x, y),
    )


def compare(a: dict, b: dict) -> dict:
    """All available aligned observations, no vector serialization."""
    require(a.keys() == b.keys() and set(FIELDS) <= set(a), "coverage")
    return {k: discrepancy(a[k], b[k]) for k in a}


def exact(report: dict) -> bool:
    return bool(report) and all(v["exact"] for v in report.values())


def cross(ref: dict, obs: dict, tokens: tuple) -> dict:
    """Retain historical numerical flags, separately from correctness."""
    stats = {}
    for k in FIELDS:
        a, b = [torch.as_tensor(ref[i][k]).float() for i in ("zero", "full")]
        c, e = [obs[i][k].float() for i in ("zero", "full")]
        p, q = b - a, e - c
        entries = dict(zero=discrepancy(a, c), full=discrepancy(b, e), delta=discrepancy(p, q))
        if k == "logits":
            i, j = tokens
            entries["contrast"] = discrepancy(p[i] - p[j], q[i] - q[j])
        flags = {
            key: (
                None
                if t["relative"] is None
                else t["relative"]
                <= (0.05 if key in ("delta", "contrast") or k == "logits" else 0.02)
            )
            for key, t in entries.items()
        }
        valid = bool(min(p.norm(), q.norm()) > 1e-10)
        stats[k] = dict(
            metrics=entries,
            flags=flags,
            ratio=float(q.norm() / p.norm()) if valid else None,
            cosine=float(torch.cosine_similarity(p, q, dim=0)) if valid else None,
        )
    return stats


def tape(logits: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Same raw-logit inverse CDF as c2_decode_model.sample."""
    require(
        logits.ndim == 2 and u.shape == (len(logits),) and torch.isfinite(logits).all(), "logits"
    )
    vals, order = (logits.float() / 0.7).sort(dim=-1, descending=True)
    p = vals.softmax(-1)
    p.masked_fill_(p.cumsum(-1) - p >= 0.95, 0)
    cdf = p.cumsum(-1)
    idx = torch.searchsorted(cdf, (u[:, None] * cdf[:, -1:]).contiguous(), right=True)
    return order.gather(1, idx.clamp_max(cdf.size(1) - 1)).flatten()
