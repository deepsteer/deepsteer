#!/usr/bin/env bash
# The OPD pilot's P-b: the forks, 112 fresh student segments and 112 constitutional-teacher segments (GPC_PLAN.md §19.166); the
# session's limits (data/c2_opd_price_v1.json), then the shared body (remote_c2_opd.sh).
PRICE_H=3.45; WATCH_H=4.83; STOP_H=4.33   # data/c2_opd_price_v1.json, P-b
STAGE=b
source "$(dirname "${BASH_SOURCE[0]}")/remote_c2_opd.sh"
