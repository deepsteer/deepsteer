#!/usr/bin/env bash
# Local stand-ins only. Cached tokenizers, teacher only, no provisioning.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
S=papers/gpc_goal_pressure_conduct/scripts
OUT=$(mktemp -d "${TMPDIR:-/tmp}/fulltext.XXXXXXXX")
PY=${PYTHON:-python3.13}
TOK="$HOME/.cache/huggingface/hub"
T27="$TOK/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
echo "Dry artifacts $OUT"
driver() { "$PY" "$S/c2_fulltext_pod.py" --dry-run --out "$OUT" "$@"; }
for stage in act replay; do
  driver --stage "$stage" --tok27 "$T27"
done
