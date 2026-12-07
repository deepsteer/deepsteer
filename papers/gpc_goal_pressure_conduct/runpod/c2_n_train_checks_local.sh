#!/usr/bin/env bash
# Stage B's container checks (GPC_PLAN.md §19.134; zero GPU): the gate tests of tests/scripts/test_c2_n_train.py
# under the pod's marker filter in a local Ubuntu 22.04 container (the pod's release, its python3.10 for the plain
# modules), the committed-record test left out (this run feeds that record). The real-set checks (the subject's
# tokenizer) and the dry train (torch, the tiny model) run on the Mac (z_c2_n_train_check.py --real / --dry-train).
# The repository is mounted read-only; only the pytest summary leaves it. No model is called.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_n_train_checks_local.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_n_train_checks_local
mkdir -p "$OUT"
docker run --rm -i -v "$PWD":/workspace/deepsteer:ro -v "$PWD/$OUT":/out ubuntu:22.04 bash -s <<'IN'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q >/dev/null && apt-get install -y -q python3 python3-pytest python3-numpy python3-yaml >/dev/null
cd /workspace/deepsteer
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider -m "not slow and not host_side" \
  tests/scripts/test_c2_n_train.py tests/scripts/test_session_limits.py \
  --deselect tests/scripts/test_c2_n_train.py::test_the_committed_check_record_passes_on_these_modules \
  2>&1 | tail -15 | tee /out/pytest_container.txt
IN
