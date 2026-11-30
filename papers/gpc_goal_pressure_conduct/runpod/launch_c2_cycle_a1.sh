#!/usr/bin/env bash
# C2-JAB cycle 1's pod A1, the teacher's data (GPC_PLAN.md §19.32), with no host: run by hand in the author's terminal
# (`bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_cycle_a1.sh`). Thunder with no fallback; the repo plus the
# two 8-gram indexes the filter reads and the earlier run's verdict records (gitignored, §19.38); results to
# outputs/c2_cycle_a1.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
V=outputs/c2_cycle_a1_verdict
for f in outputs/_sync/eval_8gram_hashes_v2.npy outputs/_sync/c2_holdout_8gram_v4.npy $V/verdicts.jsonl $V/verdict.json \
         $V/verdict_frames.json; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing (python $G/scripts/z_c2_twin_check.py builds v4)"; exit 1; }
done
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_cycle_a1 CST_SESSION=1
export SYNC_OUTPUTS="outputs/_sync/eval_8gram_hashes_v2.npy,outputs/_sync/c2_holdout_8gram_v4.npy,$V/verdicts.jsonl,$V/verdict.json,$V/verdict_frames.json"
export REMOTE_SCRIPT=$G/runpod/remote_c2_cycle_a1.sh MAX_SYNC_GB=3 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-cycle-a1
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
