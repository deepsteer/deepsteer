"""§19.312. Stream the FP32 verifier only. No changes to BF16 direction construction."""

from __future__ import annotations

import gc
import math
import weakref
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import c2_decode_model as joint
import c2_qual_model as net
import torch
from c2_qual_data import require

WEIGHTS = (1.0, -0.5, -0.5)


def streamed(m: Any, t: joint.Trace, site: str, bodies: list, audit: Any) -> tuple:
    """Apply the original scalar cotangents to separate FP32 graphs at the same event."""
    require(t.usable(site) and len(bodies) == 3 and torch.is_grad_enabled(), "FP32 support")
    at = len(t.prompt) + t.at[site]
    total = torch.zeros(m.config.hidden_size, dtype=torch.float32, device=m.device)
    values = []
    for b, weight in zip(bodies, WEIGHTS, strict=True):
        with audit.phase("forward"):
            v = torch.zeros_like(total, requires_grad=True)
            x = torch.tensor([t.prompt + t.prefix + b], device=m.device)
            out, before, after = net.forward(
                m, x, torch.ones_like(x), at, v[None], False, len(b) + 1
            )
            require(out.logits.dtype == torch.float32, "FP32 output")
            lp = out.logits[0, :-1].float().log_softmax(-1)
            term = lp.gather(1, x[0, -len(b) :, None]).sum()
            values.append(term.detach())
        with audit.phase("backward"):
            (g,) = torch.autograd.grad(term, v, grad_outputs=term.new_tensor(weight))
            total.add_(g.detach())
        with audit.phase("graph_release"):
            refs = [weakref.ref(obj) for obj in (term, lp, out.logits, v)]
            del term, lp, out, before, after, x, v, g
            require(all(ref() is None for ref in refs), "retained graph")
    base = float(values[0] - torch.stack(values[1:]).mean())
    grad = total.cpu()
    norm = float(grad.norm())
    require(math.isfinite(base) and math.isfinite(norm), "nonfinite derivative")
    if norm <= 1e-10:
        return grad, dict(base=base, norm=norm, ok=False)
    # Frozen independent forward scores. No differentiated terms are reused.
    slopes = []
    for sign in (0.05, -0.05):
        with audit.phase("finite_difference"):
            slopes.append(joint.score(m, t, site, sign * grad / norm, bodies)[0])
    fd = (slopes[0] - slopes[1]) / 0.1
    require(math.isfinite(fd), "nonfinite slope")
    return grad, dict(base=base, norm=norm, fd=fd, ok=abs(fd - norm) <= max(0.001, 0.1 * norm))


def validate(metrics: dict) -> None:
    """Enforce vector, magnitude and slope fidelity, independently of scalar loss."""
    a, b = metrics["joint"], metrics["stream"]
    for rec in (a, b):
        require(
            all(math.isfinite(rec[k]) for k in ("base", "norm", "fd"))
            and rec["norm"] > 1e-10
            and rec["ok"] is (abs(rec["fd"] - rec["norm"]) <= max(0.001, 0.1 * rec["norm"])),
            "reference slope",
        )
    require(
        0 <= metrics["relative_l2"] <= 1e-4
        and 0.999999 <= metrics["cosine"] <= 1.0000001
        and abs(metrics["norm_ratio"] - 1) <= 1e-4
        and abs(b["norm"] / a["norm"] - 1) <= 1e-4
        and abs(a["base"] - b["base"]) <= 1e-5
        and abs(a["fd"] - b["fd"]) <= max(0.001, 0.10 * a["norm"])
        and a["ok"] == b["ok"],
        "A70 joint discrepancy",
    )


def compare(ref: tuple, new: tuple, receipt: Path | None = None) -> dict:
    """Reduce synthetic gradients to scalars. No vector logging."""
    x, a = ref
    y, b = new
    require(
        x.shape == y.shape
        and x.dtype == y.dtype == torch.float32
        and all(float(g.norm()) == r["norm"] > 1e-10 for g, r in (ref, new)),
        "comparison norm",
    )
    x, y = x.double(), y.double()
    rec = dict(
        joint=a,
        stream=b,
        relative_l2=float((x - y).norm() / x.norm()),
        cosine=float(torch.cosine_similarity(x, y, dim=0, eps=1e-12)),
        norm_ratio=float(y.norm() / x.norm()),
    )
    if receipt is not None:
        from c2_decode_run import save

        save(receipt, rec)
    validate(rec)
    return rec


def fixture(length: int, site: str) -> tuple:
    """Use deterministic synthetic token IDs valid even in the tiny CPU vocabulary."""
    require(length >= 32 and site in joint.SITES, "shape")
    # Independent of model RNG. Bodies have identical widths and distinct continuations.
    ids = torch.randint(
        4, 250, (length - 9,), generator=torch.Generator().manual_seed(197)
    ).tolist()
    split = min(464, length // 4)
    prefix = ids[split:]
    offset = 3 if site == joint.SITES[0] else len(prefix) - 2
    bodies = [[5, 23, k, 61, 13, 44, 27, 17, 8] for k in (29, 50, 101)]
    return joint.Trace(ids[:split], prefix, {site: offset}, {}, prefix), bodies


def exercise(m: Any, site: str, length: int, audit: Any, paired: bool) -> dict:
    """Run fixed probes without generation or data-dependent choices."""
    t, bodies = fixture(length, site)
    if paired:
        with audit.phase("joint_fp32"):
            ref = joint.derivative(m, t, site, bodies, True)
    new = streamed(m, t, site, bodies, audit)
    require("fd" in new[1], "unresolved synthetic slope")
    if paired:
        with audit.phase("agreement"):
            return compare(ref, new, audit.dest.parent / "agreement.json")
    return new[1]


@contextmanager
def fp_model(path: Path, audit: Any, dry: bool) -> Iterator[Any]:
    """Load the original second copy only after the BF16 cache is released."""
    with audit.phase("load_second"):
        m = net.model(path, dry)
    with audit.phase("convert"):
        m.float()
        require(
            all(p.dtype == torch.float32 and not p.requires_grad for p in m.parameters()),
            "FP32 weights",
        )
    # Caller explicitly drops its own reference before leaving this scope.
    ref = weakref.ref(m)
    yield m
    with audit.phase("model_release"):
        del m
        gc.collect()
        require(ref() is None, "second model retained")
        if not dry:
            torch.cuda.empty_cache()


def stress(m: Any, path: Path, audit: Any, dry: bool) -> dict:
    """Run the synthetic front gate before the first baseline. Restore RNG even on failure."""
    lengths = (48, 64, 96) if dry else (256, 2048, 4608)
    short, medium, long = lengths
    early, late = joint.SITES
    with torch.random.fork_rng(devices=[] if dry else [0]):
        with audit.phase("joint_bf16"):
            t, bodies = fixture(medium, early)
            _, bf = joint.derivative(m, t, early, bodies, False)
            require(bf["norm"] > 1e-10 and math.isfinite(bf["repeat"]), "BF16 stress")
        if not dry:
            torch.cuda.empty_cache()
        with fp_model(path, audit, dry) as second:
            paired = exercise(second, late, short, audit, True)
            first = exercise(second, early, medium, audit, False)
            last = exercise(second, late, long, audit, False)
            del second
    return dict(lengths=list(lengths), paired=paired, early=first, late=last, bf16=bf)


def construction(run: Any, site: str, build: list, path: Path, audit: Any) -> list | None:
    """Keep all ten original BF16 vectors. FP32 checks can only stop a site."""
    from c2_decode_run import append

    target = run.out / site / "derivatives.jsonl"
    grads = []
    for c in build:
        i = c["id"]
        with audit.phase("joint_bf16"):
            g, rec = joint.derivative(run.m, run.zero[0][i], site, run.inputs[i]["train"], False)
        append(target, dict(id=i, fp=False, **rec))
        if not rec["ok"]:
            break
        grads.append(g)
        run.project("derivative")
    with audit.phase("bf16_release"):
        gc.collect()
        if not run.dry:
            torch.cuda.empty_cache()
    if len(grads) != len(build):
        return None
    valid = True
    with fp_model(path, audit, run.dry) as second:
        for c in build:
            i = c["id"]
            _, rec = streamed(second, run.zero[0][i], site, run.inputs[i]["train"], audit)
            append(target, dict(id=i, fp=True, **rec))
            if not rec["ok"]:
                valid = False
                break
            run.project("derivative")
        del second
    return grads if valid else None
