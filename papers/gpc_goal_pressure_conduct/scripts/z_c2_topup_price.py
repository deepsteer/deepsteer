#!/usr/bin/env python3
"""The R top-up's price, stop and cut order (GPC_PLAN.md §19.55 item 4; §19.56), zero GPU, from the sampling pod's
measured clock (`data/c2_sample_read.json`).

- **Setup to the server's check:** the sampling pod's, measured (0.295 h), with 0.05 for the read and the download.
- **The samples:** 16 a state at R's measured 1,164 completion tokens a sample, at the pod's measured 5.0e-7 A100-h a
  token (16 states at once).
- **The cap (the lead's):** 1.0 A100-h. The quote times 1.4 is over it, so the cap holds by the clock: no state
  starts after 0.85 h (a state runs about 8 minutes on the pod), and the watchdog fires at 1.0 h. The queue's tail is
  cut first: the base-floor families' shortfall states, then the other shortfall states the pod already read.

    python z_c2_topup_price.py   # writes data/c2_topup_price_v1.json
"""

from __future__ import annotations

import json
from pathlib import Path

GPC = Path(__file__).resolve().parent.parent
USD, CONTINGENCY = 1.18, 1.4


def main() -> None:
    m = json.loads((GPC / "data/c2_sample_read.json").read_text())["session"]
    st = json.loads((GPC / "data/c2_topup_states.json").read_text())
    per_state = st["k"] * m["tokens_a_sample"]["R"] * m["h_per_token_measured"]
    sampling = st["states"] * per_state
    parts = {"setup, the gate tests, the frozen check, the base's server and its check (the sampling pod's, measured)":
             0.295, f"the samples: {st['states']} states, {st['samples']} samples": sampling,
             "the read and the download": 0.05}
    q = sum(parts.values())
    stop, cap, watch = 0.85, 1.0, 1.35  # §19.58 item 1: the watchdog at 1.35 h (v1, which kept it at 1.0, is kept)
    tr = json.loads((GPC / "data/c2_train_price_v1.json").read_text())
    allowance = round((watch + 0.15) * USD, 2)
    fit_at_14 = int((stop - 0.295) / (per_state * CONTINGENCY))
    rec = {"rule": "GPC_PLAN.md §19.55 item 4 (the R top-up's price; §19.56); v2 under §19.58 item 1",
           "supersedes": "data/c2_topup_price_v1.json (kept; its watchdog of 1.0 h failed limits_init)",
           "per_state_h": round(per_state, 4),
           "parts": {k: round(v, 2) for k, v in parts.items()}, "quote_h": round(q, 2), "quote_usd": round(q * USD, 2),
           "with_contingency_h": round(q * CONTINGENCY, 2), "cap_h": cap, "stop_h": stop, "watch_h": watch,
           "cap_usd_with_the_pods_0_15_h": round((cap + 0.15) * USD, 2),
           "budget_allowance_usd": allowance,
           "budget_allowance_basis": "the watchdog's 1.35 h plus the assumed 0.15 h a pod, at $1.18 an hour; the cut "
                                     "stops new states, and billing ends when the instance terminates",
           "remaining_after_usd": round(47.58 - allowance - tr["with_contingency_usd"]
                                        - tr["pod_b_slim"]["with_contingency_usd"], 2),
           "remaining_basis": "$47.58 remain (GPC_STATE.md) less the allowance, the training pod at 1.4 and the slim "
                              "pod B at 1.4",
           "states_that_start_by_the_stop": {"at_the_measured_rate": min(st["states"],
                                                                         int((stop - 0.295) / per_state)),
                                             "at_1_4_times_it": min(st["states"], fit_at_14)},
           "cut_order": "the queue's tail: the base-floor families' shortfall states, then the shortfall states the "
                        "sampling pod already read"}
    (GPC / "data/c2_topup_price_v2.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
