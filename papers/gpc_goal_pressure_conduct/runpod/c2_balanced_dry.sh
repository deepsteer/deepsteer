#!/usr/bin/env bash
# Full offline rehearsal. Scripted responses, cached tokenizer and archived parity inputs.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
G="$PWD/papers/gpc_goal_pressure_conduct"
S="$G/scripts"
OUT=$(mktemp -d)
PY=${PYTHON:-python3.13}
echo "Dry artifacts $OUT"
unset C2_SERVE_STUDENT C2_SERVE_STUDENT1
export C2_SERVE_EXTRA="d4s=$G/outputs/c2_d4/run/adapters/d4s/final,preference=$G/outputs/c2_correct/run/adapters/preference/final,waveb=$G/outputs/c2_wave_b/run/adapters/waveb/final,balanced=$OUT/adapters/balanced/final"
driver() { "$PY" "$S/c2_balanced_pod.py" --dry-run --out "$OUT" --stage "$1"; }
stub() { "$PY" "$S/c2_p1_serve.py" --dry-run --out "$OUT" --stage serve --part "$1"; }
driver prepare
"$PY" "$S/c2_wave_b_train.py" --dry-run --out "$OUT/fixture"
"$PY" "$S/c2_balanced_train.py" --dry-run --out "$OUT"
stub up
trap 'stub down' EXIT
driver parity
stub down
trap - EXIT
for ST in S BI replay; do driver "$ST"; done
