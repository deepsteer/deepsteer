#!/usr/bin/env bash
# Exact staged tree, offline tokenizers, synthetic Qwen only.
set -euo pipefail
cd "$(dirname "$0")/../../.."
SELF_PAPER=papers/gpc_goal_pressure_conduct
REPO_ROOT=$(pwd -P)
RSYNC_EXCLUDE="$REPO_ROOT/$SELF_PAPER/runpod/c2_hybrid_exclude.txt"
S="$SELF_PAPER/scripts"
SYNC_OUTPUTS=$(python3 "$S/z_c2_decode_check.py" --sync)
MAX_SYNC_GB=1
source papers/runpod_common/session_lib.sh
rp_check_sync_outputs
rp_output_filters
rp_check_sync_size
tmp=$(mktemp -d /private/tmp/decode.XXXXXXXX)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/upload"
rsync -az "${RP_PRE_FILTERS[@]}" --exclude-from "$RSYNC_EXCLUDE" "${RP_OUT_FILTERS[@]}" ./ "$tmp/upload/"
test "$(find "$tmp/upload/$SELF_PAPER/outputs" -type f | wc -l)" -eq 4
cat >"$tmp/python" <<'PY'
#!/bin/bash
exec python3.13 -ISB papers/gpc_goal_pressure_conduct/scripts/z_c2_coupled_isolate.py "$@"
PY
chmod +x "$tmp/python"
receiver() (
  cd "$tmp/upload"
  /usr/bin/sandbox-exec -D CHECKOUT="$REPO_ROOT" \
    -p '(version 1)(allow default)(deny file-read* file-write* (subpath (param "CHECKOUT")))' \
    /usr/bin/env -i PATH="/opt/homebrew/bin:/usr/bin:/bin" HOME="$HOME" HF_HUB_OFFLINE=1 \
    TMPDIR="$tmp" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 SOURCE_CHECKOUT="$REPO_ROOT" \
    PYTHON="$tmp/python" "$@"
)
test ! -e "$tmp/upload/output"
receiver "$tmp/python" "$S/z_c2_decode_check.py" --remote
receiver "$tmp/python" "$S/c2_decode_pod.py" --dry-run "$tmp/dry"
python3.13 - "$tmp/dry" <<'VERIFY'
import sys,json
from pathlib import Path
out=Path(sys.argv[1])
summary=json.loads((out/"summary.json").read_text())
assert summary==dict(dry=True,eligible=None,max_calls=984,calls=984)
for site in ("deliberation","pre-action"):
    site_dir=out/site
    assert json.loads((site_dir/"decision.json").read_text())["stage"]=="rehearsed"
    assert len((site_dir/"swap.jsonl").read_text().splitlines())==64
    assert len((site_dir/"stories.jsonl").read_text().splitlines())==192
    assert len((site_dir/"jobs.jsonl").read_text().splitlines())==128
print("Isolated synthetic driver, 984 starts and full effect replay passed")
VERIFY
