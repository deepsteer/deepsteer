#!/usr/bin/env bash
# Local stand-ins only. Cached tokenizers, existing adapter bank, no provisioning.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
S=papers/gpc_goal_pressure_conduct/scripts
OUT=$(mktemp -d)
PY=${PYTHON:-python3.13}
TOK="$HOME/.cache/huggingface/hub"
T4="$TOK/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
T27="$TOK/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
echo "Dry artifacts $OUT"
driver() { "$PY" "$S/c2_wave_b_pod.py" --dry-run --out "$OUT" "$@"; }
stub() { "$PY" "$S/c2_p1_serve.py" --dry-run --out "$OUT" --stage serve --part "$1"; }
"$PY" "$S/c2_wave_b_train.py" --dry-run --out "$OUT"
test -s "$OUT/adapters/waveb/cpu_resume.json"
trap 'stub down' EXIT
stub up
driver --stage gate
stub down
trap - EXIT
driver --stage proposals --tokenizer "$T4"
driver --stage teachers --tokenizer "$T27"
