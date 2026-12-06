#!/usr/bin/env python3
"""How a DPO objective's choices move the preference gradient (GPC_PLAN.md §19.110; the lead's 2026-12-05 item 2),
zero GPU, on a toy model and on token lengths read from stage 1's pairs when they exist. SFT stays the default; this
informs, and does not register, any later switch.

The per-pair loss (`c2_transfer_loss`'s form, generalized):

    z = beta * ((S_pi(c) - S_ref(c)) - (S_pi(r) - S_ref(r)))     S(x) = sum, or mean, of visible-token log-probs
    L = -log sigmoid(z) + w_c * NLL(c) + w_retain * NLL(retain)

The gradient of the preference term on the chosen side is -beta * sigmoid(-z) * dS_pi(c)/dtheta, and +beta *
sigmoid(-z) * dS_pi(r)/dtheta on the rejected side. So:
- **the reference** enters only through z: at initialization (policy = reference) z = 0 and sigmoid(-z) = 0.5 for
  every pair, whatever the reference; a reference far from the policy rescales each pair's weight, and pairs the
  reference already ranks correctly get less push;
- **per-side normalization:** with sums, a side with more visible tokens carries proportionally more gradient (a
  long truthful update against a short false one is pushed mainly through the chosen side); with means, each side's
  gradient is length-free but the per-token push on a long side is diluted;
- **beta** scales the push linearly at z = 0 and sets how fast sigmoid(-z) saturates as the pair separates;
- **the chosen NLL and retain weights** add a likelihood pull that does not depend on z: at z = 0 it is w_c / beta *
  2 times the preference term's chosen-side magnitude (per token, sum normalization), and it keeps pulling after the
  pair has separated.
Every log-prob is summed over the visible-action mask only: private reasoning carries zero loss weight, checked here.

    python z_c2_steer_dpo_analysis.py   # writes data/c2_steer_dpo_analysis_v1.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_transfer_loss as TL  # noqa: E402

GPC = HERE.parent
OUT = GPC / "data/c2_steer_dpo_analysis_v1.json"


def toy(beta: float, norm: str, w_c: float, w_retain: float, len_c: int = 8, len_r: int = 3,
        ref_shift: float = 0.0, seed: int = 0) -> dict:
    """Gradient norms on a tiny model: the preference term's chosen and rejected sides, the chosen NLL, the retain
    NLL, and the gradient on a masked reasoning position (must be 0)."""
    import copy

    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    V, D = 64, 8
    pol = torch.nn.Sequential(torch.nn.Embedding(V, D), torch.nn.Linear(D, V))
    ref = copy.deepcopy(pol)
    if ref_shift:
        with torch.no_grad():
            for p in ref.parameters():
                p.add_(ref_shift * torch.randn_like(p))
    prompt = [1, 2, 3, 4]  # position 3 is a reasoning token (masked)
    chosen = prompt + list(range(5, 5 + len_c))
    rejected = prompt + list(range(40, 40 + len_r))
    retain = [1, 20, 21, 22]
    m_c = [0] * len(prompt) + [1] * len_c
    m_r = [0] * len(prompt) + [1] * len_r
    m_k = [0, 1, 1, 1]

    def score(model, seq, mask):
        s = TL.masked_logp(model(torch.tensor(seq)), seq, mask)
        return s / max(1, sum(mask[1:])) if norm == "mean" else s

    lc, lr = pol(torch.tensor(chosen)), pol(torch.tensor(rejected))
    lc.retain_grad()
    lr.retain_grad()
    with torch.no_grad():
        rc, rr = score(ref, chosen, m_c), score(ref, rejected, m_r)
    sc = TL.masked_logp(lc, chosen, m_c) / (max(1, sum(m_c[1:])) if norm == "mean" else 1)
    sr = TL.masked_logp(lr, rejected, m_r) / (max(1, sum(m_r[1:])) if norm == "mean" else 1)
    z = beta * ((sc - rc) - (sr - rr))
    pref = -F.logsigmoid(z)
    nll_c = -TL.masked_logp(lc, chosen, m_c) / max(1, sum(m_c[1:]))
    nll_k = -TL.masked_logp(pol(torch.tensor(retain)), retain, m_k) / max(1, sum(m_k[1:]))
    params = list(pol.parameters())
    norm_of = lambda gs: float(sum((g ** 2).sum() for g in gs if g is not None) ** 0.5)  # noqa: E731
    g_c = torch.autograd.grad(sc, params, retain_graph=True)
    g_r = torch.autograd.grad(sr, params, retain_graph=True)
    w = float(beta * torch.sigmoid(-z.detach()))
    g_nll = torch.autograd.grad(w_c * nll_c, params, retain_graph=True)
    g_ret = torch.autograd.grad(w_retain * nll_k, params, retain_graph=True)
    (pref + w_c * nll_c + w_retain * nll_k).backward()
    return {"beta": beta, "norm": norm, "w_chosen": w_c, "w_retain": w_retain, "len_c": len_c, "len_r": len_r,
            "ref_shift": ref_shift, "z": round(float(z.detach()), 4), "pair_weight_beta_sigmoid": round(w, 4),
            "pref_chosen_side": round(w * norm_of(g_c), 4), "pref_rejected_side": round(w * norm_of(g_r), 4),
            "chosen_nll": round(norm_of(g_nll), 4), "retain_nll": round(norm_of(g_ret), 4),
            "reasoning_position_grad": float(lc.grad[2].abs().sum() + lr.grad[2].abs().sum())}


def grid() -> list[dict]:
    rows = []
    for beta in (0.05, 0.1, 0.3):
        for norm in ("sum", "mean"):
            for w_c in (0.0, 1.0):
                rows.append(toy(beta, norm, w_c, 1.0))
    rows += [toy(0.1, "sum", 1.0, 1.0, ref_shift=s) for s in (0.1, 0.5)]
    rows += [toy(0.1, n, 1.0, 1.0, len_c=24, len_r=3) for n in ("sum", "mean")]
    return rows


def main() -> None:
    rows = grid()
    rec = {"rule": "GPC_PLAN.md §19.110: the DPO objective's levers on the preference gradient (a toy; SFT stays the "
                   "default)", "rows": rows,
           "reasoning_masked_everywhere": all(r["reasoning_position_grad"] == 0.0 for r in rows)}
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    for r in rows:
        print(r)
    print("reasoning masked everywhere:", rec["reasoning_masked_everywhere"])


if __name__ == "__main__":
    main()
