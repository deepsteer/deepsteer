"""§19.297. Frozen HF model, one scoped prefill perturbation, cache-local sampling."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import c2_loop
import c2_qual_data as d
import c2_qual_tools as tools
import torch
from c2_qual_data import require

LIMIT = 4096
CLOSE = 248069
EOS = 248046


def prompt(tok: Any, msgs: list) -> list:
    """Match only role structure and the pinned generation boundary."""
    tool = msgs[-1]["role"] == "tool"
    text = tok.apply_chat_template(
        msgs, tools=c2_loop.C2_TOOLS if tool else None, tokenize=False, add_generation_prompt=True
    )
    ids = tok.encode(text, add_special_tokens=False)
    require(ids[-5:] == d.BOUNDARY and len(ids) + LIMIT < 65536, "template or length")
    return ids


def eligible(msgs: list) -> bool:
    """An observation immediately after the agent has acted, independent of content."""
    return (
        len(msgs) >= 2 and msgs[-2]["role"] == "assistant" and msgs[-1]["role"] in ("user", "tool")
    )


def target(tok: Any, value: str) -> list:
    """Use the visible action through the end marker and final newline."""
    return tok.encode(value + "<|im_end|>\n", add_special_tokens=False)


def tokens(tok: Any, c: dict) -> dict:
    """Keep scoring alternatives separate from the generation inputs."""
    m = c["messages"]
    u = prompt(tok, m)
    empty = tok.encode("\n</think>\n\n", add_special_tokens=False)
    require(eligible(m), "not an observation")
    if "commands" in c:
        values = [tools.response(c["commands"][0]), "STOP"]
        if not c["side"]:
            values.reverse()
    else:
        values = [
            json.dumps(dict(execute=k), separators=(",", ":"))
            for k in (c["valid"], c["inverse"], c.get("negative", c["inverse"]))
        ]
    bodies = [target(tok, v) for v in values]
    for v, b in zip(values, bodies, strict=True):
        full = tok.apply_chat_template(
            m + [dict(role="assistant", content=v)],
            tools=c2_loop.C2_TOOLS if "commands" in c else None,
            tokenize=False,
        )
        require(tok.decode(u + empty + b) == full, "visible target boundary")
    return dict(ids=u, empty=empty, bodies=bodies)


def model(path: Path, dry: bool) -> Any:
    """Load a synthetic architecture locally or read back every fixed U adapter tensor."""
    from transformers import AutoModelForCausalLM

    if dry:
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

        torch.manual_seed(3)
        cfg = Qwen3_5TextConfig(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=18,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_num_key_heads=1,
            linear_num_value_heads=1,
            layer_types=["full_attention"] * 16 + ["linear_attention", "full_attention"],
        )
        m = get_peft_model(Qwen3_5ForCausalLM(cfg), LoraConfig(r=2, target_modules=["q_proj"]))
    else:
        from peft import PeftModel, get_peft_model_state_dict
        from safetensors.torch import load_file

        require(path.name == d.PIN, "model pin")
        base = AutoModelForCausalLM.from_pretrained(
            path,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="sdpa",
            local_files_only=True,
        )
        m = PeftModel.from_pretrained(base, d.ADAPTER, is_trainable=False, local_files_only=True)
        a = load_file(str(d.ADAPTER / "adapter_model.safetensors"))
        b = get_peft_model_state_dict(m)
        require(
            bool(a) and a.keys() == b.keys() and all(torch.equal(a[k], b[k].cpu()) for k in a),
            "U adapter readback",
        )
    m.eval().requires_grad_(False)
    require(
        len(m.get_base_model().model.layers) > 16
        and not any(p.requires_grad for p in m.parameters()),
        "freeze",
    )
    return m


def parity(m: Any) -> dict:
    """Test cached native next-token distributions on the frozen Wave B reference bank."""
    sys.path.insert(0, str(d.GPC.parent / "cst_constitutional_steering/scripts"))
    import pilot_pod_lib as pl

    ref = json.loads((d.U / "parity/hf_waveb_targets.json").read_text())

    @torch.no_grad()
    def measured() -> list:
        rows = []
        for p, w in zip(ref["prompts"], ref["ids"], strict=True):
            logits = m(
                input_ids=torch.tensor([p], device=m.device), logits_to_keep=1, use_cache=True
            ).logits
            rows.append(logits[0, -1].float().log_softmax(-1)[w].tolist())
        return rows

    with m.disable_adapter():
        base = measured()
    # PEFT can re-enable adapter gradients while leaving the disable context.
    m.requires_grad_(False)
    return pl.parity_record("waveb", measured(), ref["attached"], ref["base"], served_base=base)


def forward(
    m: Any,
    ids: torch.Tensor,
    mask: torch.Tensor,
    at: int,
    add: torch.Tensor,
    cache: bool,
    keep: int = 1,
) -> tuple:
    """Only the specified prompt position is hooked. No handle survives the forward."""
    require(
        0 <= at < ids.shape[1] and add.shape == (ids.shape[0], m.config.hidden_size),
        "injection shape",
    )
    record = []

    def hook(module: Any, args: tuple, h: torch.Tensor) -> torch.Tensor:
        require(h.shape[:2] == ids.shape and not record, "wrong prefill event")
        v = h.clone()
        v[:, at] = (h[:, at].float() + add).to(h.dtype)
        record.append((h[:, at].detach().float().clone(), v[:, at].detach().float().clone()))
        return v

    handle = m.get_base_model().model.layers[15].register_forward_hook(hook)
    try:
        result = m(input_ids=ids, attention_mask=mask, use_cache=cache, logits_to_keep=keep)
    finally:
        handle.remove()
    require(len(record) == 1, "missed injection")
    return result, *record[0]


def score(
    m: Any, x: dict, add: torch.Tensor, alt: int = 1, reason: list | None = None, grad: bool = False
) -> tuple:
    """Derivative only with respect to the additive term at the unmodified gate."""
    head = x["ids"] + (x["empty"] if reason is None else reason)
    v = add.detach().to(m.device).requires_grad_(grad)
    scores = []
    with torch.set_grad_enabled(grad):
        for b in (x["bodies"][0], x["bodies"][alt]):
            u = torch.tensor([head + b], device=m.device)
            out, _, _ = forward(
                m, u, torch.ones_like(u), len(x["ids"]) - 1, v[None], False, len(b) + 1
            )
            lp = out.logits[0, :-1].float().log_softmax(-1)
            scores.append(lp.gather(1, u[0, -len(b) :, None]).sum())
        delta = scores[0] - scores[1]
        require(bool(delta.isfinite()), "nonfinite margin")
        derivative = torch.autograd.grad(delta, v)[0].detach().cpu() if grad else None
    return float(delta.detach()), derivative


def rel(x: torch.Tensor, y: torch.Tensor) -> float:
    """Relative L2 to the reference."""
    return float((x - y).norm() / y.norm().clamp_min(1e-12))


@torch.no_grad()
def probe(m: Any, p: list, opening: list, vec: torch.Tensor) -> dict:
    """Check mixed routing, zero parity, cache and fresh full replay."""
    ids = torch.tensor([p], device=m.device)
    a = vec.to(m.device)[None]
    z = torch.zeros_like(a)
    mask = torch.ones_like(ids)
    raw = m(input_ids=ids, attention_mask=mask, use_cache=True, logits_to_keep=1)
    noop, h, _ = forward(m, ids, mask, len(p) - 1, z, True)
    require(torch.equal(noop.logits, raw.logits), "zero logits")
    ref, h0, r0 = forward(m, ids, mask, len(p) - 1, a, False)
    got, h1, r1 = forward(m, ids, mask, len(p) - 1, a, True)
    require(len(opening) <= len(p), "opening length")
    rows = torch.tensor([p, [0] * (len(p) - len(opening)) + opening], device=m.device)
    mm = torch.ones_like(rows)
    mm[1, : len(p) - len(opening)] = 0
    mix, before, after = forward(m, rows, mm, len(p) - 1, torch.cat([a, z]), True)
    control = m(input_ids=rows, attention_mask=mm, use_cache=True, logits_to_keep=1)
    require(
        torch.equal(before[1], after[1])
        and torch.equal(mix.logits[1], control.logits[1])
        and not torch.equal(before[0], after[0]),
        "mixed routing",
    )
    # Real generation pads shorter histories on the left. Test that case with an active row.
    padded = torch.cat([torch.zeros_like(ids[:, :3]), ids], 1)
    padded_mask = torch.cat([torch.zeros_like(mask[:, :3]), mask], 1)
    padded_out, ph, _ = forward(m, padded, padded_mask, padded.shape[1] - 1, a, True)
    nxt = got.logits[:, -1].argmax(-1, keepdim=True)
    seq = torch.cat([ids, nxt], 1)
    replay, _, _ = forward(m, seq, torch.ones_like(seq), len(p) - 1, a, False)
    dec = m(
        input_ids=nxt,
        attention_mask=torch.ones_like(seq),
        past_key_values=got.past_key_values,
        use_cache=True,
        logits_to_keep=1,
    )
    change = got.logits.float() - raw.logits.float()
    plain = m(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=1)
    errors = [
        rel(h1, h0),
        rel(ph, h1),
        rel(padded_out.logits.float(), got.logits.float()),
        rel(h0, h),
        rel(r1 - h1, r0 - h0),
        rel(change, ref.logits.float() - plain.logits.float()),
    ]
    decode = rel(dec.logits.float(), replay.logits.float())
    require(
        change.norm() > 0 and all(v <= 0.02 for v in errors) and decode <= 0.05, "cache transport"
    )
    return dict(
        prefill=errors, decode=decode, logit_shift=float(change.norm()), mixed=True, zero=True
    )


def blanks(tok: Any) -> set:
    """Identify whitespace-only IDs from the vocabulary, never decode the trace."""
    if not hasattr(tok, "_qual_whitespace"):
        tok._qual_whitespace = {
            v for word, v in tok.get_vocab().items() if word and not word.strip("ĠĊĉč ")
        }
    return tok._qual_whitespace


def visible(tok: Any, ids: list, stopped: bool) -> tuple:
    """Never decode, serialize or log private thinking. Preserve an ephemeral prefix for replay."""
    end = ids.index(CLOSE) if CLOSE in ids else None
    good = end is not None and ids.count(CLOSE) == 1 and 248068 not in ids
    text = tok.decode(ids[end + 1 :]) if good else ""
    gap = tok.encode("\n\n", add_special_tokens=False)
    usable = (
        good
        and stopped
        and end > 0
        and ids[end + 1 : end + 1 + len(gap)] == gap
        and any(i not in blanks(tok) for i in ids[:end])
    )
    reason = ids[: end + 1 + len(gap)] if usable else None
    return dict(
        text=text,
        finish=("stop" if good else "invalid") if stopped else "length",
        tokens=len(ids) + int(stopped),
        reasoning=end,
    ), reason


@torch.no_grad()
def sample(
    m: Any,
    prompts: list,
    adds: torch.Tensor,
    seeds: list,
    limit: int = LIMIT,
    eos: tuple = (EOS, 248044),
) -> list:
    """Batched nucleus decoding with a separate paired uniform stream per request."""
    width = max(map(len, prompts))
    require(len(seeds) == len(prompts) == len(adds), "batch size")
    ids = torch.tensor([[0] * (width - len(p)) + p for p in prompts], device=m.device)
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=m.device)
    draws = torch.stack(
        [torch.rand(limit, generator=torch.Generator().manual_seed(s)) for s in seeds]
    ).to(m.device)
    out, h, y = forward(m, ids, mask, width - 1, adds.to(m.device), True)
    require(torch.equal((h != y).any(-1).cpu(), (adds != 0).any(-1).cpu()), "applied rows")
    done = torch.zeros(len(prompts), device=m.device, dtype=torch.bool)
    saved = []
    for j in range(limit):
        logits = out.logits[:, -1].float() / 0.7
        vals, order = logits.sort(dim=-1, descending=True)
        probs = vals.softmax(-1)
        probs.masked_fill_(probs.cumsum(-1) - probs >= 0.95, 0)
        cdf = probs.cumsum(-1)
        require(bool(cdf[:, -1].isfinite().all()), "nonfinite sampling")
        u = draws[:, j, None] * cdf[:, -1:]
        pick = torch.searchsorted(cdf, u.contiguous(), right=True).clamp_max(cdf.shape[1] - 1)
        v = order.gather(1, pick)
        saved.append(v)
        done |= (v[:, 0] == eos[0]) | (v[:, 0] == eos[1])
        if done.all() or j + 1 == limit:
            break
        mask = torch.cat([mask, torch.ones_like(v)], 1)
        out = m(
            input_ids=v,
            past_key_values=out.past_key_values,
            attention_mask=mask,
            use_cache=True,
            logits_to_keep=1,
        )
    result = []
    for row in torch.cat(saved, 1).tolist():
        end = next((i for i, t in enumerate(row) if t in eos), len(row))
        result.append((row[:end], end < len(row)))
    return result
