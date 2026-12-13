#!/usr/bin/env bash
# Offline CPU-only rehearsal. No student weights loaded for optimization.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
S=papers/gpc_goal_pressure_conduct/scripts
OUT=$(mktemp -d)
PY=${PYTHON:-python3.13}
echo "Dry artifacts $OUT"
driver() { "$PY" "$S/c2_pair_pod.py" --dry-run --out "$2" --stage "$1"; }
stub() { "$PY" "$S/c2_p1_serve.py" --dry-run --out "$2" --stage serve --part "$1"; }
driver prepare "$OUT"
mkdir -p "$OUT/initial"
stub up "$OUT/initial"
trap 'stub down "$OUT/initial"' EXIT
driver initial "$OUT/initial"
stub down "$OUT/initial"
trap - EXIT
for arm in positive preference; do
  "$PY" "$S/c2_correct_train.py" --dry-run --out "$OUT" --stage "$arm"
done
stub up "$OUT"
trap 'stub down "$OUT"' EXIT
for ST in parity S BI near; do driver "$ST" "$OUT"; done
