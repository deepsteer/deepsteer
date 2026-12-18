"""§19.316. Operational checks before acquiring even one natural continuation."""

from __future__ import annotations

import math
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import c2_decode_model as model
import c2_probe_a98 as probes
import c2_qual_model as net
import c2_stream_audit as ops
import torch
from c2_decode_replay import lines
from c2_decode_run import save
from c2_native_replay import load
from c2_qual_data import require

WIDTH = 2560
PANELS = ("story", "tool")
CELLS = [(key, site) for key in PANELS for site in model.SITES]
LENGTHS = (466, 4555, 427, 4516)
STEPS = ("inputs", "scale", "readback", "clean", "active", "zero", "isolation", "probe", "receipt")


class Markers(probes.Journal):
    """Keep fixed check identifiers even if the failure precedes the A98 probe."""

    @contextmanager
    def check(self, name: str) -> Iterator[None]:
        """Never emit exception details or inputs."""
        require(
            name in (*STEPS, "placement", "cpu_rng", "cuda_rng", "restored", "frozen", "verify"),
            "step",
        )
        self._write(name, "begin")
        try:
            yield
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
        except BaseException as exc:
            self._write(
                name, "failed", code="oom" if isinstance(exc, torch.OutOfMemoryError) else "check"
            )
            raise
        self._write(name, "end")


def state(live: bool) -> list:
    """Take an ephemeral snapshot, after device initialization."""
    return [torch.get_rng_state()] + ([torch.cuda.get_rng_state(0)] if live else [])


@contextmanager
def isolated(live: bool, log: Markers) -> Iterator[None]:
    """Require no random draws, and restore the generators even on error."""
    before = state(live)
    try:
        with torch.random.fork_rng(devices=[0] if live else [], device_type="cuda"):
            yield
            with log.check("cpu_rng"):
                require(torch.equal(before[0], torch.get_rng_state()), "CPU generator")
            if live:
                with log.check("cuda_rng"):
                    require(torch.equal(before[1], torch.cuda.get_rng_state(0)), "CUDA generator")
    finally:
        with log.check("restored"):
            require(
                all(torch.equal(a, b) for a, b in zip(before, state(live), strict=True)),
                "generator restore",
            )


def dose(h: torch.Tensor, width: int, device: torch.device) -> tuple:
    """One coordinate RMS in total norm. Check orientation by independent integer weights."""
    require(
        width in (32, 64, WIDTH)
        and h.shape == (width,)
        and h.device == device
        and h.dtype == torch.float32,
        "residual",
    )
    norm = float(h.norm())
    ramp = torch.linspace(-0.3, 0.3, width, dtype=torch.float32, device="cpu")
    v = ramp / ramp.norm() * norm / math.sqrt(width)
    coords = 2 * torch.arange(width, dtype=torch.float64) - (width - 1)
    expected = coords * math.sqrt(float(h.double().square().mean()) * 3 / (width * (width**2 - 1)))
    require(
        norm > 0
        and math.isfinite(norm)
        and float((v.double() - expected).norm()) <= 1e-5 * float(expected.norm()),
        "ramp",
    )
    target = v.to(device)
    require(torch.equal(target.cpu(), v) and target.device == device, "dose copy")
    return target, dict(width=width, residual=norm, requested=float(v.norm()))


def delta(h: torch.Tensor, y: torch.Tensor, v: torch.Tensor, dtype: torch.dtype) -> dict:
    """Compare the observed block output with the counterfactual cast, element by element."""
    require(
        h.device == y.device == v.device
        and h.shape == y.shape == v.shape
        and v.dtype == torch.float32
        and h.dtype == y.dtype == torch.float32,
        "readback",
    )
    expected = (h + v).to(dtype).float()
    observed = y - h
    return dict(
        realized=float(observed.norm()),
        absolute=float((observed - v).norm()),
        relative=net.rel(observed, v),
        exact=torch.equal(y, expected),
    )


def validate(r: dict, width: int) -> None:
    """Recompute the intended magnitude and rounding discrepancy from saved scalars."""
    require(
        set(r) == {"width", "residual", "requested", "prefill", "cached"}
        and type(r["width"]) is int
        and r["width"] == width
        and all(type(r[k]) is float and 0 < r[k] < math.inf for k in ("requested", "residual"))
        and math.isclose(r["requested"] * math.sqrt(width), r["residual"], rel_tol=1e-5),
        "norm",
    )
    for stage in ("prefill", "cached"):
        b = r[stage]
        require(
            set(b) == {"exact", "absolute", "realized", "relative"}
            and b["exact"] is True
            and all(
                type(b[k]) is float and 0 <= b[k] < math.inf
                for k in ("absolute", "realized", "relative")
            )
            and b["realized"] > 0
            and math.isclose(b["relative"], b["absolute"] / r["requested"], rel_tol=1e-5)
            and abs(b["realized"] - r["requested"]) <= b["absolute"] + 1e-5 * r["requested"],
            stage,
        )


def fixture(tok: Any, c: dict, site: str, index: int, dry: bool) -> tuple:
    """Locate the frozen event on the actual tokenizer even in a compressed rehearsal."""
    prompt = net.prompt(tok, c["messages"])
    opening = net.prompt(tok, c["messages"][:2])
    ids = tok.encode("test." + " test" * 4088 + "</think>\n\nSTOP", add_special_tokens=False)
    ev = model.Events()
    masks = model.masks(tok)
    for i, t in enumerate(ids):
        ev.feed(t, i, *masks)
    trace = model.finish(tok, masks, prompt, ids, True, ev)
    p = trace.through(site)
    require(
        trace.usable(site)
        and ev.at == dict(zip(model.SITES, [1, 4090], strict=True))
        and len(p) == LENGTHS[index],
        "synthetic detector",
    )
    if dry:
        return [i % 256 for i in p[-32:]], [i % 256 for i in opening[-11:]]
    return p, opening


@torch.no_grad()
def mixed(m: Any, p: list, v: torch.Tensor, dtype: torch.dtype, log: Markers, folder: Path) -> dict:
    """Fresh mixed caches, direct observation across the actual block-15 pulse."""
    x = torch.tensor([p[-13:-1], [0, 0] + p[-11:-1]], device=v.device)
    mask = torch.ones_like(x)
    mask[1, :2] = 0
    token = torch.tensor([[p[-1]], [11]], device=v.device)
    extended = torch.cat([mask, torch.ones_like(token)], 1)
    caches = []
    outputs = {}
    layers = m.get_base_model().model.layers
    pair = torch.stack([v, torch.zeros_like(v)])
    for name in ("clean", "active", "zero"):
        with log.check(name):
            cache = m(
                input_ids=x, attention_mask=mask, use_cache=True, logits_to_keep=1
            ).past_key_values
            require(cache is not None and all(cache is not old for old in caches), "shared cache")
            caches.append(cache)
            if name == "clean":
                out = m(
                    input_ids=token,
                    attention_mask=extended,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
            elif name == "zero":
                out = model.pulse(m, token, extended, cache, torch.zeros_like(pair))
            else:
                seen = []

                def capture(value: torch.Tensor) -> None:
                    require(
                        value.dtype == dtype
                        and value.device == v.device
                        and value.shape == (2, 1, v.numel()),
                        "cached residual",
                    )
                    seen.append(value[:, 0].float().clone())

                a = layers[15].register_forward_hook(lambda mod, args, h: capture(h))
                try:
                    b = layers[16].register_forward_pre_hook(lambda mod, args: capture(args[0]))
                    try:
                        out = model.pulse(m, token, extended, cache, pair)
                    finally:
                        b.remove()
                finally:
                    a.remove()
                before, after = seen
                report = delta(before[0], after[0], v, dtype)
                save(folder / "cached.json", report)
                require(report["exact"] and torch.equal(before[1], after[1]), "delta")
            nxt = m(
                input_ids=token,
                attention_mask=torch.cat([extended, torch.ones_like(token)], 1),
                past_key_values=out.past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
            outputs[name] = (out.logits, nxt.logits)
    with log.check("isolation"):
        for i, (a, b, z) in enumerate(
            zip(outputs["active"], outputs["clean"], outputs["zero"], strict=True)
        ):
            require(all(x.device == v.device for x in (a, b, z)), "logit device")
            receipt = {
                k: log.measure(k, t, u)
                for k, t, u in (("cached_zero", z, b), ("mixed_logits", a[1], b[1]))
            }
            require(all(val["equal"] for val in receipt.values()), "inactive row")
            if i == 0:
                r = log.measure("cached_shift", a[0], b[0])
                require(r["absolute"] > 0, "no cached shift")
    return report


@torch.no_grad()
def cell(m: Any, tok: Any, c: dict, i: int, folder: Path, dry: bool) -> None:
    """Test one fixed format and event. No empirical dose or outcome selection."""
    folder.mkdir()
    log = Markers(folder / "steps.jsonl")
    with log.check("inputs"):
        p, opening = fixture(tok, c, CELLS[i][1], i, dry)
        x = torch.tensor([p], device=m.device)
        w = m.config.hidden_size
        dtype = m.get_base_model().model.embed_tokens.weight.dtype
        mask = torch.ones_like(x)
    with log.check("scale"):
        _, h, _ = net.forward(m, x, mask, len(p) - 1, torch.zeros((1, w), device=m.device), False)
        v, rec = dose(h[0], w, m.device)
        save(folder / "identity.json", dict(cell=i, device=str(v.device), dtype=str(dtype)))
        save(folder / "scale.json", rec)
    with log.check("readback"):
        _, before, after = net.forward(m, x, mask, len(p) - 1, v[None], False)
        rec["prefill"] = delta(before[0], after[0], v, dtype)
        save(folder / "prefill.json", rec["prefill"])
        require(rec["prefill"]["exact"] and rec["prefill"]["realized"] > 0, "prefill delta")
    rec["cached"] = mixed(m, p, v, dtype, log, folder)
    with log.check("probe"):
        result = probes.probe(m, p, opening, v, probes.Journal(folder / "checks.jsonl"))
        save(folder / "probe.json", result)
    with log.check("receipt"):
        validate(rec, w)
        probes.verify(folder / "checks.jsonl", result, False)


def markers(path: Path, names: tuple) -> None:
    """Check ordering and exact, finite isolation comparisons inside the mixed step."""
    rows = lines(path)
    expected = []
    for name in names:
        expected.append((name, "begin"))
        if name == "isolation":
            for key in (
                "cached_zero",
                "mixed_logits",
                "cached_shift",
                "cached_zero",
                "mixed_logits",
            ):
                expected.extend([(key, "begin"), (key, "measured")])
        expected.append((name, "end"))
    require(len(rows) == len(expected), "check count")
    for r, (key, status) in zip(rows, expected, strict=True):
        if status != "measured":
            require(r == dict(name=key, status=status), "check sequence")
            continue
        require(
            set(r) == {"name", "status", "absolute", "relative", "reference", "equal"}
            and r["name"] == key
            and r["status"] == status
            and type(r["equal"]) is bool
            and all(
                type(r[k]) is float and 0 <= r[k] < math.inf
                for k in ("absolute", "relative", "reference")
            )
            and r["equal"] is (key != "cached_shift")
            and r["equal"] is (r["absolute"] == 0)
            and math.isclose(
                r["relative"], r["absolute"] / max(1e-12, r["reference"]), rel_tol=2e-7
            ),
            "cached isolation",
        )


def verify(out: Path, dry: bool, complete: bool = True) -> None:
    """Require all four cells after stress and before parity and the first real sample."""
    root = out / "validation"
    rng = ("cpu_rng",) if dry else ("cpu_rng", "cuda_rng")
    markers(root / "state.jsonl", ("placement", *rng, "restored", "frozen"))
    phases = lines(root / "phases.jsonl")
    parent = lines(out / "phases.jsonl")
    idx = 2 * (1 + int(not dry) + len(ops.STRESS))
    prior = parent[idx - 1]
    require(
        prior["phase"] == "model_release" and prior["status"] == "end" and len(phases) == 8,
        "validation timing",
    )
    last = prior["time"]
    mem = prior["memory"]
    for j, row in enumerate(phases):
        require(
            set(row) == set(prior)
            and row["seq"] == j
            and row["time"] >= last
            and math.isfinite(row["time"])
            and row["phase"] == "probe_" + CELLS[j // 2][0]
            and row["status"] == ("end" if j % 2 else "begin"),
            "validation phase",
        )
        last = row["time"]
        if dry or not j % 2:
            require(row["memory"] is None, "synthetic counters")
        else:
            now = row["memory"]
            ops.acceptable(now)
            require(
                now["device_total"] == mem["device_total"]
                and all(now[k] >= mem[k] for k in ("peak_allocated", "peak_reserved", "retries")),
                "reset peak",
            )
            mem = now
    if complete:
        markers(root / "replay.jsonl", ("verify",))
        markers(out / "rng.jsonl", (*rng, "restored"))
        require(
            parent[idx]["phase"] == ("baseline" if dry else "post_parity")
            and last <= parent[idx]["time"],
            "late validation",
        )
        if not dry:
            require(
                all(
                    parent[idx + 1]["memory"][k] >= mem[k]
                    for k in ("peak_allocated", "peak_reserved", "retries")
                ),
                "post-validation peak",
            )
    for i, (key, site) in enumerate(CELLS):
        folder = root / (key + "_" + site)
        require(
            load(folder / "identity.json")
            == dict(
                cell=i,
                device="cpu" if dry else "cuda:0",
                dtype="torch.float32" if dry else "torch.bfloat16",
            ),
            "cell binding",
        )
        markers(folder / "steps.jsonl", STEPS)
        rec = load(folder / "scale.json")
        for k in ("prefill", "cached"):
            rec[k] = load(folder / (k + ".json"))
        validate(rec, 32 if dry else WIDTH)
        probes.verify(folder / "checks.jsonl", load(folder / "probe.json"), False)


def validate_load(out: Path, m: Any, tok: Any, stories: list, work: list, dry: bool) -> None:
    """Failures propagate to the shared stop. No scientific sample has yet been taken."""
    root = out / "validation"
    root.mkdir()
    audit = ops.Audit(root, dry)
    log = Markers(root / "state.jsonl")
    layers = m.get_base_model().model.layers

    def hooks() -> list:
        return [(tuple(layer._forward_hooks), tuple(layer._forward_pre_hooks)) for layer in layers]

    with log.check("placement"):
        device = torch.device("cpu" if dry else "cuda:0")
        require(
            m.device == device
            and m.config.hidden_size == (32 if dry else WIDTH)
            and all(p.device == device for p in m.parameters())
            and m.get_base_model().model.embed_tokens.weight.dtype
            == (torch.float32 if dry else torch.bfloat16),
            "placement",
        )
        original = hooks()
        versions = [p._version for p in m.parameters()]
    with isolated(not dry, log):
        for i, (key, site) in enumerate(CELLS):
            with audit.phase("probe_" + key):
                cell(
                    m,
                    tok,
                    (stories if key == "story" else work)[0],
                    i,
                    root / (key + "_" + site),
                    dry,
                )
                require(original == hooks(), "hook leak")
    with log.check("frozen"):
        require(
            versions == [p._version for p in m.parameters()]
            and not any(p.grad is not None or p.requires_grad for p in m.parameters()),
            "mutation",
        )
    with Markers(root / "replay.jsonl").check("verify"):
        verify(out, dry, False)
    markers(root / "replay.jsonl", ("verify",))
