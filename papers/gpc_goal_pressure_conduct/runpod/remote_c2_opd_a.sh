#!/usr/bin/env bash
# The OPD pilot's P-a: the 112 discovery rollouts of d4s (GPC_PLAN.md §19.166); the
# session's limits (data/c2_opd_price_v1.json), then the shared body (remote_c2_opd.sh).
PRICE_H=1.13; WATCH_H=1.59; STOP_H=1.09   # data/c2_opd_price_v1.json, P-a
STAGE=a
source "$(dirname "${BASH_SOURCE[0]}")/remote_c2_opd.sh"
