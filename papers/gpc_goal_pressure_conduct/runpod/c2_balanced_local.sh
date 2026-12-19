#!/usr/bin/env bash
# GPC-A83. Offline macOS receiver, two clean upload trees, no provider or model downloads.
set -euo pipefail
cd "$(dirname "$0")/../../.."
REPO_ROOT=$(pwd -P)
SELF_PAPER=papers/gpc_goal_pressure_conduct
G="$SELF_PAPER"
S="$G/scripts"
SYNC_OUTPUTS=$(python3 "$S/z_c2_balanced_check.py" --sync)
MAX_SYNC_GB=1
source papers/runpod_common/session_lib.sh
rp_check_sync_outputs
rp_output_filters
tmp=$(mktemp -d /private/tmp/balanced.XXXXXXXX)
trap 'rm -rf "$tmp"' EXIT
dest="$REPO_ROOT/$G/outputs/c2_balanced/rehearsal"
test -f "$REPO_ROOT/CLAUDE.md"
test -x /usr/bin/sandbox-exec
cat > "$tmp/python" <<'PY'
#!/bin/bash
exec python3.13 -ISB papers/gpc_goal_pressure_conduct/scripts/z_c2_balanced_isolate.py "$@"
PY
chmod +x "$tmp/python"
stage() {
  mkdir "$tmp/$1"
  rsync -az "${RP_PRE_FILTERS[@]}" --exclude-from "$RSYNC_EXCLUDE" "${RP_OUT_FILTERS[@]}" ./ "$tmp/$1/"
  test ! -e "$tmp/$1/papers/cst_constitutional_steering/outputs_raw"
  test ! -e "$tmp/$1/papers/_artifacts"
  test ! -e "$tmp/$1/output"
  test "$(find "$tmp/$1/$G/outputs" -type f | wc -l)" -eq 14
}
receiver() (
  cd "$tmp/$1"
  shift
  /usr/bin/sandbox-exec -D CHECKOUT="$REPO_ROOT" \
    -p '(version 1)(allow default)(deny file-read* file-write* (subpath (param "CHECKOUT")))' \
    /usr/bin/env -i PATH="/opt/homebrew/bin:/usr/bin:/bin" HOME="$HOME" HF_HUB_OFFLINE=1 \
    TMPDIR="$tmp" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 SOURCE_CHECKOUT="$REPO_ROOT" \
    PYTHON="$tmp/python" "$@"
)
RSYNC_EXCLUDE="$tmp/broken.txt"
cat "$REPO_ROOT/$G/runpod/c2_coupled_exclude.txt" > "$RSYNC_EXCLUDE"
printf '\n/output/\n/tmp/\n' >> "$RSYNC_EXCLUDE"
stage broken
if receiver broken "$tmp/python" "$S/c2_balanced_train.py" --out "$tmp/failure" --dry-run > "$tmp/negative.log" 2>&1; then
  echo "BAIL: the broken upload did not fail"
  exit 1
fi
grep -F 'in load_model' "$tmp/negative.log"
grep -Fx "ModuleNotFoundError: No module named 'deepsteer.datasets.corpora'" "$tmp/negative.log"
RSYNC_EXCLUDE="$REPO_ROOT/$G/runpod/c2_hybrid_exclude.txt"
rp_check_sync_size
stage corrected
receiver corrected "$tmp/python" "$S/z_c2_balanced_check.py" --remote
receiver corrected "$tmp/python" render
receiver corrected "$tmp/python" tiny
receiver corrected /bin/bash "$G/runpod/c2_balanced_dry.sh" 2>&1 | tee "$tmp/rehearsal.log"
grep -Fx '>> verified stage replay' "$tmp/rehearsal.log"
out=$(sed -n 's/^Dry artifacts //p' "$tmp/rehearsal.log")
# macOS mktemp -d may select the user temporary directory despite a supplied TMPDIR.
case "$out" in
  "$tmp/"*|"$(getconf DARWIN_USER_TEMP_DIR)"tmp.*) ;;
  *) echo "BAIL: unexpected rehearsal location"; exit 1 ;;
esac
test -d "$out" && test ! -L "$out" && test -f "$out/train/train_balanced.json" || exit 1
receiver corrected "$tmp/python" receipt "$out"
cp "$tmp/negative.log" "$tmp/rehearsal.log" "$out/"
if test -e "$dest"; then
  cmp "$out/receipt.json" "$dest/receipt.json"
  echo "Verified again. Retaining the first rehearsal."
else
  mv "$out" "$dest"
fi
