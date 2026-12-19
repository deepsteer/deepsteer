#!/usr/bin/env bash
# Exact staged tree, offline tokenizers, synthetic arithmetic and mock serving only.
set -euo pipefail
cd "$(dirname "$0")/../../.."
SELF_PAPER=papers/gpc_goal_pressure_conduct
REPO_ROOT=$(pwd -P)
RSYNC_EXCLUDE="$REPO_ROOT/$SELF_PAPER/runpod/c2_hybrid_exclude.txt"
S="$SELF_PAPER/scripts"
SYNC_OUTPUTS=$(python3 "$S/z_c2_layout_check.py" --sync)
MAX_SYNC_GB=1
source papers/runpod_common/session_lib.sh
rp_check_sync_outputs
rp_output_filters
rp_check_sync_size
tmp=$(mktemp -d /private/tmp/decode.XXXXXXXX)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/upload"
rsync -az "${RP_PRE_FILTERS[@]}" --exclude-from "$RSYNC_EXCLUDE" "${RP_OUT_FILTERS[@]}" ./ "$tmp/upload/"
test "$(find "$tmp/upload/$SELF_PAPER/outputs" -type f | wc -l)" -eq 3
py=${A96_PYTHON:?Set A96_PYTHON to the absolute path of the CPU Python 3.11 interpreter}
pure=$("$py" -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
receiver() (
  cd "$tmp/upload"
  /usr/bin/sandbox-exec -D CHECKOUT="$REPO_ROOT" \
    -p '(version 1)(allow default)(deny file-read* file-write* (subpath (param "CHECKOUT")))' \
    /usr/bin/env -i PATH="/opt/homebrew/bin:/usr/bin:/bin" HOME="$HOME" HF_HUB_OFFLINE=1 \
    TMPDIR="$tmp" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 SOURCE_CHECKOUT="$REPO_ROOT" \
    "$py" -ISB -c '
import runpy, sys
sys.path.append(sys.argv.pop(1))
runpy.run_path(sys.argv.pop(1), run_name="__main__")
' "$pure" "$S/z_c2_coupled_isolate.py" "$@"
)
test ! -e "$tmp/upload/output"
receiver "$S/z_c2_layout_check.py" --remote
receiver "$S/z_c2_gdn_wheel.py" --dry-run "${GDN_WHEEL:?Supply the pinned wheel outside the checkout}"
receiver "$S/z_c2_layout_dry.py" --dry-run "$tmp/transition" --wheel "$GDN_WHEEL"
