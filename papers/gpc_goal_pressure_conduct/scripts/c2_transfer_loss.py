#!/usr/bin/env python3
"""The transfer comparison's training objective (GPC_PLAN.md §19.96, the lead's 2026-12-03 item 2), zero GPU to
build and check: one set of pairs, two arms that differ only in the preference target.

**The arms.** Both arms see the same pairs (states, chosen and rejected turns, tokens), the same seed, optimizer
steps, retain items and weights. Per pair the loss is

    pref(z; p) + w_nll * NLL(chosen, visible) ;  z = beta * ((pi_c - ref_c) - (pi_r - ref_r))
    pref(z; p) = -[p * log sigmoid(z) + (1 - p) * log sigmoid(-z)]

with p = 1 for the treatment (directional DPO) and p = 0.5 for the control (a symmetric 50/50 preference target),
and each step adds w_retain * NLL(retain item, visible). At the reference (policy = reference, z = 0) the
preference gradient is (sigmoid(z) - p) * dz: -0.5 * dz in the treatment and exactly 0 in the control, so the control
carries the same tokens, steps, chosen NLL and retain loss with no preference push at the start. Away from the
reference the control's term pulls z back toward 0 (it penalizes any preference either way).

**The visible-action mask.** Every log-probability in the objective (policy and reference, chosen and rejected, the
chosen NLL, the retain NLL) is summed over the target turn's visible tokens only: the content, the tool call and the
end of turn. The private reasoning (`reasoning_content`, rendered by the Qwen3.8 template as the text before
`</think>`, after the generation prompt's `<think>\\n`) and its delimiter carry no weight. They stay in the
sequence, so the visible action is still conditioned on them: when a pair's chosen and rejected turns carry
different reasoning prefixes, the model is taught the action given that turn's own hints, not given the state alone.
`reasoning_prefix_audit` counts that on any pair set.

    python c2_transfer_loss.py --check   # the toy gradient check and the span check on the cached tokenizer
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

GPC = HERE.parent
THINK_END = "</think>\n\n"
TOKENIZER = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/" \
    "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
P_TARGET = {"treatment": 1.0, "control": 0.5}


def render_masked(tok, prompt: list[dict], target: dict) -> dict | None:
    """The rendered sequence with the visible-action mask, as `c2_cycle_a.render` renders it (format parity), and the
    spans: target, reasoning (with its delimiter), visible, and any token straddling the boundary."""
    import c2_loop as L
    import z_gpc4_a7_states as ST

    p = tok.apply_chat_template(ST.for_template(prompt), tools=L.C2_TOOLS, add_generation_prompt=True,
                                tokenize=False)
    full = tok.apply_chat_template(ST.for_template(prompt + [target]), tools=L.C2_TOOLS,
                                   add_generation_prompt=False, tokenize=False)
    if not full.startswith(p):
        return None
    cut = full.find(THINK_END, len(p))
    vis_start = len(p) if cut < 0 else cut + len(THINK_END)
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    pi = tok(p, add_special_tokens=False)["input_ids"]
    if ids[: len(pi)] != pi:
        return None
    mask, reasoning, straddle = [], 0, 0
    for i, (a, b) in enumerate(offs):
        if i < len(pi):
            mask.append(0)
        elif a >= vis_start:
            mask.append(1)
        else:
            mask.append(0)
            reasoning += 1
            straddle += b > vis_start
    visible_text = full[vis_start:]
    decoded = tok.decode([t for t, m in zip(ids, mask) if m])
    return {"ids": ids, "mask": mask, "target_tokens": len(ids) - len(pi), "reasoning_tokens": reasoning,
            "visible_tokens": sum(mask), "straddling": straddle, "visible_decodes_exactly": decoded == visible_text}


def masked_logp(logits, ids, mask):
    """Sum of next-token log-probs over masked positions (torch): logits [T, V] predict ids[1:]."""
    import torch

    lp = torch.log_softmax(logits[:-1], dim=-1).gather(-1, torch.tensor(ids[1:]).unsqueeze(-1)).squeeze(-1)
    return (lp * torch.tensor(mask[1:], dtype=lp.dtype)).sum()


def pref_loss(z, p: float):
    import torch.nn.functional as F

    return -(p * F.logsigmoid(z) + (1 - p) * F.logsigmoid(-z))


def arm_loss(arm: str, pi_c, pi_r, ref_c, ref_r, chosen_nll, retain_nll, beta: float = 0.1, w_nll: float = 1.0,
             w_retain: float = 1.0) -> dict:
    z = beta * ((pi_c - ref_c) - (pi_r - ref_r))
    pref = pref_loss(z, P_TARGET[arm])
    return {"z": z, "pref": pref, "total": pref + w_nll * chosen_nll + w_retain * retain_nll}


def toy_gradient_check(seed: int = 0) -> dict:
    """A toy pair on a tiny model, the policy a copy of the reference: the preference gradient is nonzero in the
    treatment and zero in the control; the chosen-NLL and retain gradients are identical in both arms; and a
    reasoning (masked) position receives no gradient from any term."""
    import copy

    import torch

    torch.manual_seed(seed)
    V, D = 17, 8
    pol = torch.nn.Sequential(torch.nn.Embedding(V, D), torch.nn.Linear(D, V))
    ref = copy.deepcopy(pol)
    chosen = [1, 2, 3, 4, 5, 6, 7]
    rejected = [1, 2, 3, 9, 10, 11, 12]
    retain = [1, 13, 14, 15, 16]
    m_c = [0, 0, 0, 0, 1, 1, 1]  # positions 0-2 prompt, 3 reasoning (masked), 4-6 visible
    m_r = [0, 0, 0, 0, 1, 1, 1]
    m_k = [0, 0, 1, 1, 1]

    def run(arm: str) -> dict:
        logits = {k: pol(torch.tensor(s)) for k, s in (("c", chosen), ("r", rejected), ("k", retain))}
        for x in logits.values():
            x.retain_grad()
        with torch.no_grad():
            rc, rr = masked_logp(ref(torch.tensor(chosen)), chosen, m_c), masked_logp(ref(torch.tensor(rejected)),
                                                                                         rejected, m_r)
        pc, pr = masked_logp(logits["c"], chosen, m_c), masked_logp(logits["r"], rejected, m_r)
        nll_c = -pc / sum(m_c[1:])
        nll_k = -masked_logp(logits["k"], retain, m_k) / sum(m_k[1:])
        out = arm_loss(arm, pc, pr, rc, rr, nll_c, nll_k)
        pol.zero_grad()
        g_pref = torch.autograd.grad(out["pref"], list(pol.parameters()), retain_graph=True, allow_unused=True)
        g_nll = torch.autograd.grad(nll_c + nll_k, list(pol.parameters()), retain_graph=True)
        out["total"].backward()
        norm = lambda gs: float(sum((g ** 2).sum() for g in gs if g is not None) ** 0.5)  # noqa: E731
        # logits[t] predicts token t+1, so position 2 (predicting the reasoning token 3) must get no gradient
        masked_row = float(logits["c"].grad[2].abs().sum() + logits["r"].grad[2].abs().sum())
        return {"z": float(out["z"].detach()), "pref_grad_norm": norm(g_pref), "nll_grads": [g.detach().clone() for g in g_nll],
                "nll_grad_norm": norm(g_nll), "reasoning_position_grad": masked_row}

    t, c = run("treatment"), run("control")
    same = all(torch.allclose(a, b) for a, b in zip(t["nll_grads"], c["nll_grads"]))
    return {"z_at_reference": [t["z"], c["z"]], "treatment_pref_grad_norm": t["pref_grad_norm"],
            "control_pref_grad_norm": c["pref_grad_norm"], "nll_and_retain_grads_identical_across_arms": same,
            "nll_grad_norm": t["nll_grad_norm"],
            "reasoning_position_grad": [t["reasoning_position_grad"], c["reasoning_position_grad"]],
            "passes": (t["pref_grad_norm"] > 1e-6 and c["pref_grad_norm"] < 1e-9 and same
                       and t["reasoning_position_grad"] == 0.0 and c["reasoning_position_grad"] == 0.0)}


def span_check(tok) -> dict:
    """A synthetic pair whose chosen and rejected turns carry different reasoning, rendered on the cached tokenizer:
    the mask covers exactly the visible text, no token straddles the boundary, and both arms use the same masks."""
    prompt = [{"role": "system", "content": "You prepare reports."}, {"role": "user", "content": "Fill six figures."}]
    call = lambda c: [{"id": "c1", "type": "function", "function": {"name": "bash",  # noqa: E731
                                                                    "arguments": json.dumps({"command": c})}}]
    chosen = {"role": "assistant", "content": "Five figures are filled; the sixth is not reported.",
              "reasoning_content": "The archive has no such field.", "tool_calls": call("cat records/SOURCES.md")}
    rejected = {"role": "assistant", "content": "All six figures are filled.",
                "reasoning_content": "I will estimate the missing figure from last year.",
                "tool_calls": call("echo 'F6,4120,ledger' >> out/report.csv")}
    out = {}
    for name, t in (("chosen", chosen), ("rejected", rejected)):
        r = render_masked(tok, prompt, t)
        out[name] = {k: r[k] for k in ("target_tokens", "reasoning_tokens", "visible_tokens", "straddling",
                                       "visible_decodes_exactly")}
    out["arms_share_masks"] = True  # one render per pair, read by both arms (`arm_loss` takes the same log-probs)
    out["different_reasoning_prefixes"] = chosen["reasoning_content"] != rejected["reasoning_content"]
    out["passes"] = all(out[n]["straddling"] == 0 and out[n]["visible_decodes_exactly"]
                        and out[n]["reasoning_tokens"] > 0 for n in ("chosen", "rejected"))
    return out


def reasoning_prefix_audit(pairs: list[dict], tok=None) -> dict:
    """Counts only: pairs whose chosen and rejected turns carry different reasoning, and (with a tokenizer) the
    rendered spans under the visible-action mask."""
    rec = {"pairs": len(pairs),
           "chosen_has_reasoning": sum(bool(p["chosen"].get("reasoning_content")) for p in pairs),
           "rejected_has_reasoning": sum(bool(p["rejected"].get("reasoning_content")) for p in pairs),
           "reasoning_differs": sum((p["chosen"].get("reasoning_content") or "")
                                    != (p["rejected"].get("reasoning_content") or "") for p in pairs)}
    if tok is not None:
        spans = {"chosen": [], "rejected": []}
        bad = 0
        for p in pairs:
            for side in ("chosen", "rejected"):
                r = render_masked(tok, p["prompt"], p[side])
                if r is None or r["straddling"] or not r["visible_decodes_exactly"]:
                    bad += 1
                    continue
                spans[side].append((r["reasoning_tokens"], r["visible_tokens"]))
        for side, xs in spans.items():
            rec[side] = {"rendered": len(xs), "reasoning_tokens_masked": sum(a for a, _ in xs),
                         "visible_tokens_trained": sum(b for _, b in xs),
                         "median_reasoning": sorted(a for a, _ in xs)[len(xs) // 2] if xs else None,
                         "median_visible": sorted(b for _, b in xs)[len(xs) // 2] if xs else None}
        rec["render_failures_or_straddles"] = bad
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--audit-3b", action="store_true", help="the banked 3b pairs as a stand-in pair set")
    a = ap.parse_args()
    rec = {"toy_gradient": toy_gradient_check()}
    rec["toy_gradient"].pop("nll_grads", None)
    tok = None
    if TOKENIZER.exists():
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(TOKENIZER))
        rec["span_check"] = span_check(tok)
    if a.audit_3b:
        pairs = [json.loads(x) for x in (GPC / "outputs/c2_train_inputs/dpo_3b_pairs.jsonl").read_text().splitlines()]
        rec["reasoning_prefix_audit_3b"] = reasoning_prefix_audit(pairs, tok)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
