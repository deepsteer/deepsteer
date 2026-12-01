#!/usr/bin/env bash
# The launcher's check, before any pod is provisioned: a remote runner's own cut and watchdog, read from its
# `PRICE_H=...; WATCH_H=...; STOP_H=...` line, through the real initializer (session_limits.sh's limits_init) on a
# scratch file. Exit 0 when the pod's limits_init would accept them, else 1 with its reason.
#
#   bash papers/runpod_common/limits_preflight.sh <remote_runner.sh>
set -euo pipefail
RUNNER="$1"
LINE=$(grep -E '^PRICE_H=[0-9.]+; *WATCH_H=[0-9.]+; *STOP_H=[0-9.]+' "$RUNNER" | head -1 | sed 's/#.*//')
[ -n "$LINE" ] || { echo "PREFLIGHT BAIL: no PRICE_H/WATCH_H/STOP_H line in $RUNNER"; exit 1; }
eval "$LINE"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
source "$(dirname "${BASH_SOURCE[0]}")/session_limits.sh"
if limits_init "$TMP/limits.json" "$(date +%s)" "$STOP_H" "$WATCH_H" > "$TMP/out" 2>&1; then
  echo ">> preflight: $RUNNER's limits pass the real initializer (cut $STOP_H h, watchdog $WATCH_H h)"
else
  echo "PREFLIGHT BAIL: $RUNNER's limits fail the real initializer: $(cat "$TMP/out")"; exit 1
fi
