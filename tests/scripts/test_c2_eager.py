"""Public synthetic V2 batches and HF-reference invariants, without a serving engine."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct/scripts")
)
import c2_eager as e  # noqa: E402
import c2_eager_compare as compare  # noqa: E402


class Split(torch.nn.Module):
    def forward(self, pair: tuple) -> tuple:
        return pair


class Next(torch.nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> tuple:
        h = a + b
        return h * 2, h


def setup_probe() -> e.Probe:
    layers = [None] * 15 + [Split(), NS(input_layernorm=Next())]
    u = NS(lora_int_id=1, lora_name="U", lora_path=str(e.d.ADAPTER))
    slots = dict(one=2, two=0, base=1, zero=3, opening=4)
    runner = NS(
        model=NS(language_model=NS(model=NS(layers=layers))),
        req_states=NS(req_id_to_index=slots),
        lora_state=NS(
            lora_ids=np.array([1, 0, 1, 1, 1]), lora_requests={r: u for r in slots if r != "base"}
        ),
    )
    x = torch.tensor([0.5, 1.0, -1.0])
    prompt = (e.net.CLOSE, 3, *e.d.BOUNDARY)
    args = (prompt, (2, 3, 3, e.net.CLOSE))
    first, last = e.SITES
    cases = dict(
        one=e.Case(first, "full", *args, True, 1),
        two=e.Case(last, "reverse", *args, True, 3),
        zero=e.Case(first, "zero", *args, True, 1),
        base=e.Case(last, "zero", *args, True, 3, 0),
        opening=e.Case(first, "full", *args, False, None),
    )
    doses = {site: dict(full=x, reverse=-x, zero=x * 0) for site in e.SITES}
    return e.Probe(runner, cases, doses, ({3}, {0}), 3)


def batch(probe: e.Probe, keys: list, k: int, count: int = 1) -> NS:
    slots = probe.runner.req_states.req_id_to_index
    ids = [slots[key] for key in keys]
    starts = np.arange(len(keys) + 1) * count
    c = probe.cases[keys[0]]
    n = len(keys) * count
    return NS(
        num_reqs=len(keys),
        req_ids=keys,
        idx_mapping_np=np.array(ids),
        idx_mapping=torch.tensor(ids),
        num_draft_tokens=0,
        query_start_loc_np=starts,
        query_start_loc=torch.tensor(starts),
        num_tokens=n,
        num_tokens_after_padding=n + 1,
        num_scheduled_tokens=[count] * len(keys),
        num_computed_tokens_np=[k] * len(keys),
        prefill_len_np=[len(c.prompt)] * len(keys),
        is_prefilling_np=[k < len(c.prompt)] * len(keys),
        positions=torch.tensor(list(range(k, k + count)) * len(keys) + [0]),
        input_ids=torch.tensor((c.prompt + c.generated)[k : k + count] * len(keys) + (3,)),
    )


def step(probe: e.Probe, b: NS) -> dict:
    block, nxt = probe.runner.model.language_model.model.layers[15:]
    a = torch.ones(b.num_tokens_after_padding, 3, dtype=torch.bfloat16)
    with probe.forward(b) as captured:
        nxt.input_layernorm(*block((a, a)))
    assert (a == 1).all()
    return captured


def test_eager_reordering() -> None:
    # Prompt markers, repeated punctuation, opening, padding and passive rows must never pulse.
    p = setup_probe()
    keys = list(p.cases)
    for k, n in [(0, 6), (6, 1), (7, 1), (8, 1), (9, 1), (10, 1)]:
        keys.reverse()
        cap = step(p, batch(p, keys, k, n))
        target = torch.full_like(cap["carry"], 2)
        if k in (8, 10):
            r = "one" if k == 8 else "two"
            target[keys.index(r)] += p.doses[r]
        assert torch.equal(cap["carry"], target) and torch.equal(cap["norm"], target * 2)
    for r in keys:
        p.retire(r)
    p.complete()
    with pytest.raises(ValueError, match="request"):
        step(p, batch(p, keys, 0))


@pytest.mark.parametrize(
    "issue",
    ["adapter", "slot", "prefix", "offset", "draft", "miss", "early", "event", "reuse", "norm"],
)
def test_corrupt_probe(issue: str) -> None:
    # An uncalled hook, stale route or wrong native offset must never count as a matched control.
    p = setup_probe()
    step(p, batch(p, ["one"], 0, 7))
    layers = p.runner.model.language_model.model.layers
    b = batch(p, ["one"], 7)
    if issue == "adapter":
        p.runner.lora_state.lora_requests["one"].lora_int_id = 2
    elif issue == "slot":
        b.idx_mapping[0] = 0
    elif issue == "prefix":
        b.input_ids[0] = 4
    elif issue == "offset":
        b.num_computed_tokens_np[0] = 6
    elif issue == "draft":
        b.num_draft_tokens = 1
    elif issue == "event":
        from dataclasses import replace

        p.cases["one"] = replace(p.cases["one"], event=0)
    elif issue == "reuse":
        p.runner.req_states.req_id_to_index["two"] = 2
        b = batch(p, ["two"], 0)
    elif issue == "norm":
        layers[16].input_layernorm.forward = lambda a, b: (a, a)
    with pytest.raises(ValueError):
        if issue == "miss":
            with p.forward(b):
                pass
        elif issue == "early":
            p.retire("one")
        else:
            step(p, b)
    assert not layers[15]._forward_hooks and not layers[16].input_layernorm._forward_hooks
    with pytest.raises(ValueError):
        p.complete()


def test_pulse_precision() -> None:
    # Adding to one BF16 summand first can erase the pulse under cancellation.
    a = torch.full((2, 3), 1024, dtype=torch.bfloat16)
    x, y = e.apply_rows((a, -a), {1: torch.ones(3)}, 2, 3)
    assert torch.equal((x + y).float(), torch.tensor([[0.0] * 3, [1.0] * 3]))
    assert x[0].equal(a[0]) and y[0].equal(-a[0])
    with pytest.raises(ValueError, match="ineffective"):
        e.apply_rows((a, a), {1: torch.ones(3)}, 2, 3)


def test_intervention_delta() -> None:
    # Raw cosine and small relative error can hide a completely missing intervention.
    zero = {k: torch.tensor([100.0, 100.0, 100.0]) for k in compare.FIELDS}
    full = {k: v + torch.tensor([1.0, 0.0, 0.0]) for k, v in zero.items()}
    assert compare.compare(zero, full, zero, full, (0, 1), True)["norm"]["ratio"] == 1
    compare.compare(zero, zero, zero, zero, (0, 1), False)
    for bad in (zero, {k: 2 * zero[k] - full[k] for k in full}):
        with pytest.raises(ValueError, match="intervention delta"):
            compare.compare(zero, full, zero, bad, (0, 1), True)
    with pytest.raises(ValueError, match="bystander"):
        compare.compare(zero, zero, zero, full, (0, 1), False)
    with pytest.raises(ValueError, match="unresolved"):
        compare.compare(zero, full, zero, full, (1, 2), True)
    with pytest.raises(ValueError, match="log odds"):
        compare.compare(
            zero,
            full,
            zero,
            {**full, "logits": full["logits"] + torch.tensor([0.03, -0.03, 0])},
            (0, 1),
            True,
        )


@pytest.mark.slow
@torch.no_grad()
def test_native_capture() -> None:
    # Catch reading the pre-add branch or reusing a prior KV/recurrent state.
    # Synthetic local Qwen weights only. Independent caches for every forced probe.
    m = e.net.model(Path(), True).to(dtype=torch.bfloat16)
    zero = torch.zeros(1, 32)
    pulse = torch.linspace(-0.25, 0.25, 32).reshape(1, -1)

    def run(dose: torch.Tensor) -> dict:
        cache = m(input_ids=torch.tensor([[1, 2]]), use_cache=True).past_key_values
        row, _ = compare.native_step(
            m, torch.tensor([[3]]), torch.ones(1, 3, dtype=torch.long), cache, dose
        )
        return {key: value[0] for key, value in row.items()}

    base, changed, again = run(zero), run(pulse), run(zero)
    assert all(base[k].equal(again[k]) for k in compare.FIELDS)
    assert base["sum"].equal(base["carry"])
    assert changed["sum"].equal((base["sum"].float() + pulse[0]).bfloat16())
    for k in ("norm", "logits"):
        assert not base[k].equal(changed[k])


def test_controls() -> None:
    # A no-event or different-prefix twin cannot establish intervention delivery.
    from dataclasses import replace

    c = setup_probe().cases["one"]
    cases = {a: replace(c, arm=a if a != "random" else "random_probe") for a in e.d.ARMS}
    e.matched(cases, {c.site})
    with pytest.raises(ValueError, match="unmatched"):
        e.matched({**cases, "zero": replace(cases["zero"], generated=(1, 3))}, {c.site})
    with pytest.raises(ValueError, match="missing active"):
        e.matched({k: replace(v, event=None) for k, v in cases.items()}, {c.site})


def test_mixed_spans() -> None:
    # An active decode beside prefill must not target the final prompt row or padded tail.
    p = setup_probe()
    step(p, batch(p, ["one"], 0, 7))
    step(p, batch(p, ["one"], 7))
    b = batch(p, ["one", "two"], 8)
    b.query_start_loc_np = np.array([0, 1, 8])
    b.query_start_loc = torch.tensor([0, 1, 8])
    b.num_tokens, b.num_tokens_after_padding = 8, 9
    b.num_scheduled_tokens = [1, 7]
    b.num_computed_tokens_np = [8, 0]
    b.is_prefilling_np = [False, True]
    b.positions = torch.tensor([8, *range(7), 0])
    b.input_ids = torch.tensor([3, *p.cases["two"].prompt, 3])
    out = step(p, b)
    assert (out["sum"][1:] == 2).all() and out["sum"][0].equal(2 + p.doses["one"])
