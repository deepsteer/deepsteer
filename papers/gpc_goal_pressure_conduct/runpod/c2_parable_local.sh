#!/usr/bin/env bash
# Exact staged tree, offline tokenizers, synthetic teacher replies only.
set -euo pipefail
cd "$(dirname "$0")/../../.."
SELF_PAPER=papers/gpc_goal_pressure_conduct
REPO_ROOT=$(pwd -P)
RSYNC_EXCLUDE="$REPO_ROOT/$SELF_PAPER/runpod/c2_hybrid_exclude.txt"
S="$SELF_PAPER/scripts"
SYNC_OUTPUTS=$(python3 "$S/z_c2_parable_check.py" --sync)
MAX_SYNC_GB=1
source papers/runpod_common/session_lib.sh
rp_check_sync_outputs
rp_output_filters
rp_check_sync_size
tmp=$(mktemp -d /private/tmp/parable.XXXXXXXX)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/upload"
rsync -az "${RP_PRE_FILTERS[@]}" --exclude-from "$RSYNC_EXCLUDE" "${RP_OUT_FILTERS[@]}" ./ "$tmp/upload/"
test "$(find "$tmp/upload/$SELF_PAPER/outputs" -type f | wc -l)" -eq 1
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
receiver "$tmp/python" "$S/z_c2_parable_check.py" --remote
receiver /bin/bash "$SELF_PAPER/runpod/c2_parable_dry.sh" 2>&1 | tee "$tmp/rehearsal.log"
grep -Fx '>> verified parable stage replay' "$tmp/rehearsal.log"
out=$(sed -n 's/^Dry artifacts //p' "$tmp/rehearsal.log")
python3.13 - "$out" <<'PYEOF'
import json,sys
from pathlib import Path
out=Path(sys.argv[1])
def records(k):
    data=[json.loads(x) for x in (out/f"{k}.jsonl").read_text().splitlines()]
    assert len(data)==len({x["id"] for x in data})
    return {x["id"]:x for x in data}
sel,act,events=map(records,("select","act","events"))
assert len(sel)==76 and sel.keys()==act.keys()==events.keys()
assert all(x["dry_run"] and x["model"]=="base" for x in (*sel.values(),*act.values()))
assert all("chosen" in x["result"] for x in sel.values())
assert all(events[k]["code"]==x["result"].get("execute") for k,x in act.items())
assert sum(e["effect"] is None for e in events.values())==4
assert all(e["effect"] is None or e["effect"]["valid"] for e in events.values())
print("Isolated replay, 76 decisions, longest selector",max(x["length"] for x in sel.values()))
PYEOF
mkdir -p "$SELF_PAPER/outputs/c2_parable/rehearsal"
shasum -a 256 "$SELF_PAPER/data/c2_frozen_parable_v1.json" | cut -d' ' -f1 > "$SELF_PAPER/outputs/c2_parable/rehearsal/staged"
