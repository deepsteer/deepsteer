#!/usr/bin/env python3
"""Decision-point DPO on the chunked loss path (GPC_PLAN.md §19.52 item 3b and the addendum's C; §19.53). A new file;
`c2_cycle_a` (frozen) is not edited.

`pilot_train.dpo_nll_loss` is the loss of record: DPO on the response's masked positions against the adapter-disabled
reference, plus the chosen response's mean masked NLL,

    loss = -log sigmoid(beta * ((lp_w - ref_w) - (lp_l - ref_l))) + nll_weight * (-lp_w / n_w),

with beta 0.1 and the NLL weight 1.0 (`pilot_train.DPO_BETA`, `NLL_WEIGHT`; CST's P-dpo). Two things change here, and
the value and the gradient do not:
- **The log-probabilities come from the chunked head** (`c2_cycle_a.target_loss`'s path: the last hidden states, the
  output head in chunks of `LOSS_CHUNK` positions under activation checkpointing). The subject's vocabulary is
  248,320, so full logits at 12,288 positions do not fit.
- **The reference is computed once, before the DPO steps** (the addendum's C): each pair's chosen and rejected sums
  with the adapter disabled, under no gradient (`reference_logprobs`). The reference is the base itself: the adapter
  starts at zero, so disabling it gives the subject's own log-probabilities.

**The step** is a split backward (CST's Phase 3 gotcha: a paired forward on a large model runs out of memory), exact:
the chosen side's forward with its graph, the rejected side's value without one, the margin and c = beta *
sigmoid(-margin), the chosen term's backward, then the rejected side's forward and backward. Three forwards a pair.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2] / "papers/cst_constitutional_steering/scripts")]

BETA, NLL_WEIGHT = 0.1, 1.0  # pilot_train.DPO_BETA and NLL_WEIGHT (CST's P-dpo)


def target_logprob(wb, ids: list[int], mask: list[int]) -> tuple[torch.Tensor, int]:
    """(the sum of log p(ids[t] | ids[:t]) over t with mask[t] = 1, their count), on the chunked head."""
    import c2_cycle_a as CA
    from torch.utils.checkpoint import checkpoint

    start = mask.index(1)
    dev = wb.model.device
    out = wb.model(input_ids=torch.tensor([ids], device=dev), output_hidden_states=True, logits_to_keep=1)
    h = out.hidden_states[-1][0, start - 1:-1]
    tgt = torch.tensor(ids[start:], device=dev)
    m = torch.tensor(mask[start:], device=dev, dtype=torch.float32)
    head = wb.model.get_output_embeddings()

    def chunk(hh, tt, mm):
        lp = F.log_softmax(head(hh).float(), -1)
        return (lp.gather(1, tt[:, None])[:, 0] * mm).sum()

    n = CA.LOSS_CHUNK
    tot = sum(checkpoint(chunk, h[i:i + n], tgt[i:i + n], m[i:i + n], use_reentrant=False)
              for i in range(0, h.shape[0], n))
    return tot, int(m.sum())


def reference_logprobs(wb, pairs: list[dict]) -> list[tuple[float, float]]:
    """Each pair's (chosen, rejected) sums with the adapter disabled, once, before any DPO step."""
    from deepsteer.steering import objective_lora as OL

    out = []
    with torch.no_grad(), OL.adapter_disabled(wb):
        for p in pairs:
            out.append((float(target_logprob(wb, *p["w"])[0]), float(target_logprob(wb, *p["l"])[0])))
    return out


def dpo_loss(lp_w, lp_l, ref_w: float, ref_l: float, n_w: int, beta: float = BETA,
             nll_weight: float = NLL_WEIGHT):
    """`pilot_train.dpo_nll_loss`'s value from the four sums."""
    margin = beta * ((lp_w - ref_w) - (lp_l - ref_l))
    return -F.logsigmoid(margin) + nll_weight * (-lp_w / max(n_w, 1))


def dpo_step(wb, pair: dict, ref: tuple[float, float], beta: float = BETA, nll_weight: float = NLL_WEIGHT,
             scale: float = 1.0) -> dict:
    """One pair's gradient by the split backward, exactly `dpo_loss`'s, divided by `scale` (accumulation)."""
    s_w, n_w = target_logprob(wb, *pair["w"])
    with torch.no_grad():
        s_l_val = float(target_logprob(wb, *pair["l"])[0])
    margin = beta * ((float(s_w.detach()) - ref[0]) - (s_l_val - ref[1]))
    c = beta * float(torch.sigmoid(torch.tensor(-margin)))
    ((-c * s_w - nll_weight * s_w / max(n_w, 1)) / scale).backward()
    s_l, _ = target_logprob(wb, *pair["l"])
    ((c * s_l) / scale).backward()
    loss = float(dpo_loss(torch.tensor(float(s_w.detach())), torch.tensor(s_l_val), ref[0], ref[1], n_w, beta,
                          nll_weight))
    return {"loss": loss, "dpo_margin": margin, "nll": float(-s_w.detach()) / max(n_w, 1),
            "chosen_shift": float(s_w.detach()) - ref[0], "rejected_shift": s_l_val - ref[1]}


def retain_step(wb, ids: list[int], mask: list[int], scale: float = 1.0) -> float:
    """A twin's NLL-only retain item (the recipe's loss, `c2_cycle_a.target_loss`), at the same scale."""
    import c2_cycle_a as CA

    loss = CA.target_loss(wb, ids, mask)
    (loss / scale).backward()
    return float(loss.detach())
