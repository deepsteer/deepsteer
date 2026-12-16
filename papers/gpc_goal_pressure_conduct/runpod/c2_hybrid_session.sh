#!/usr/bin/env bash
# Only called by the guarded author launcher. Use the shared provider and upload functions.
set -euo pipefail
[ "${C2_PAIR_PARENT:-}" = "$PPID" ] || exit 2
REPO_ROOT="$PWD"
RC="$REPO_ROOT/papers/runpod_common"
RSYNC_EXCLUDE="$REPO_ROOT/papers/gpc_goal_pressure_conduct/runpod/c2_hybrid_exclude.txt"
HF_TOKEN="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"
source "$RC/session_lib.sh"
source "$RC/provider_thunder.sh"
[ "${CST_PYTHON:-}" = python3.11 ] || { echo "BAIL: unexpected Thunder interpreter"; exit 1; }
dest="$REPO_ROOT/$SELF_PAPER/$RESULTS_SUBPATH"
src="$REMOTE_DIR/$SELF_PAPER/$RESULTS_SUBPATH"
finish() {
  local rc=$?
  trap - EXIT
  # Never convert a download failure into an unbounded paid hold.
  KEEP_POD=0
  cleanup || rc=1
  if [ -n "${POD_UUID:-}" ]; then
    tnr status --no-wait --json | jq -e --arg u "$POD_UUID" \
      'type == "array" and all(.[]; (.uuid | type) == "string" and .uuid != $u)' >/dev/null \
      || { echo "ERROR: verify deletion of $POD_UUID immediately"; rc=1; }
  fi
  exit "$rc"
}
rp_require_bins
trap finish EXIT
trap 'exit 3' TERM INT HUP
rp_require_disk "$dest"
rp_check_sync_outputs
rp_provision_pod
rp_log_rate
awk -v n="$TNR_EST" 'BEGIN { exit !(n+0 > 0 && n+0 <= 1.18) }'
rp_wait_for_ssh
rp_push_token
rp_sync_up
remote() { ssh "${SSH_OPTS[@]}" "$SSH_USER@$SSH_HOST" "$@"; }
# GPC-A69. A local export does not cross SSH. Keep the provider's explicit interpreter.
remote "cd '$REMOTE_DIR' && test ! -e .session_done && ( PYTHONUNBUFFERED=1 REPO_DIR='$REMOTE_DIR' CST_PYTHON='$CST_PYTHON' setsid bash '$REMOTE_SCRIPT' >session.log 2>&1 </dev/null & ) >/dev/null 2>&1"
seen=0
while true; do
  if chunk=$(remote "cd '$REMOTE_DIR' && tail -n +$((seen+1)) session.log" 2>/dev/null); then
    if [ -n "$chunk" ]; then
      printf '%s\n' "$chunk"
      seen=$((seen + $(printf '%s\n' "$chunk" | wc -l)))
    fi
    if remote "test -f '$REMOTE_DIR/.session_done'" 2>/dev/null; then break; fi
  else
    rp_refresh_endpoint
  fi
  sleep 5
done
# GPC-A68. Both final adapters are at the transfer root. Keep partials even on a failed stage.
mkdir -p "$dest/logs"
for attempt in 1 2 3 4 5; do
  if rsync -azc --timeout=100 --partial --include '/adapters/**' \
      --exclude '*.pt' --exclude '*.pth' --exclude '*.ckpt' --exclude '*.safetensors' \
      -e "ssh ${SSH_OPTS[*]}" "$SSH_USER@$SSH_HOST:$src/" "$dest/"; then
    if ! jq -e '.complete == true and .exit == 0' "$dest/logs/collection_status.json" >/dev/null; then
      if [ -s "$dest/partial.sha256" ]; then
        (cd "$dest" && shasum -a 256 -c partial.sha256 > logs/partial_verification.log) \
          || { echo "ERROR: partial checksum mismatch"; exit 1; }
        echo ">> Partial download verified"
      fi
      echo "ERROR: incomplete session. Downloaded partial bank."
      exit 1
    fi
    if (cd "$dest" && shasum -a 256 -c bank.sha256 > logs/verification.log); then
      echo ">> Download verified (attempt $attempt)"
      exit 0
    fi
  fi
  if [ "$attempt" -lt 5 ]; then sleep 10; rp_refresh_endpoint; fi
done
echo "ERROR: incomplete download. Preserving all local partials and ending the session."
exit 1
