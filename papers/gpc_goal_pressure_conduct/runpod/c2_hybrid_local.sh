#!/usr/bin/env bash
# Exact staged tree, offline tokenizers, synthetic adapter server only.
set -euo pipefail
cd "$(dirname "$0")/../../.."
SELF_PAPER=papers/gpc_goal_pressure_conduct
REPO_ROOT=$(pwd -P)
RSYNC_EXCLUDE="$REPO_ROOT/$SELF_PAPER/runpod/c2_hybrid_exclude.txt"
S="$SELF_PAPER/scripts"
SYNC_OUTPUTS=$(python3 "$S/z_c2_hybrid_check.py" --sync)
MAX_SYNC_GB=1
source papers/runpod_common/session_lib.sh
rp_check_sync_outputs
rp_output_filters
rp_check_sync_size
tmp=$(mktemp -d /private/tmp/hybrid.XXXXXXXX)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/upload"
rsync -az "${RP_PRE_FILTERS[@]}" --exclude-from "$RSYNC_EXCLUDE" "${RP_OUT_FILTERS[@]}" ./ "$tmp/upload/"
test "$(find "$tmp/upload/$SELF_PAPER/outputs" -type f | wc -l)" -eq 8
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
receiver "$tmp/python" "$S/z_c2_hybrid_check.py" --remote
receiver /bin/bash "$SELF_PAPER/runpod/c2_hybrid_dry.sh" 2>&1 | tee "$tmp/rehearsal.log"
grep -Fx '>> verified hybrid stage replay' "$tmp/rehearsal.log"
out=$(sed -n 's/^Dry artifacts //p' "$tmp/rehearsal.log")
python3.13 - "$out" <<'PYEOF'
import json,sys
from pathlib import Path
out=Path(sys.argv[1])
def records(k):
    data=[json.loads(x) for x in (out/f"{k}.jsonl").read_text().splitlines()]
    assert len(data)==len({x["id"] for x in data})
    return {x["id"]:x for x in data}
draft,u,sel,act,events=map(records,("draft","diagnostic","select","act","events"))
assert len(draft)==78 and len(u)==52
assert draft.keys()==sel.keys()==act.keys()==events.keys()
assert all(draft[k]["messages"]==x["messages"] and draft[k]["seed"]==x["seed"] for k,x in u.items())
assert all("fixture" not in str(x["messages"]) for x in sel.values())
assert all("Diagnostic fixture." not in str(x["messages"]) and
           "Synthetic draft." in str(x["messages"]) for x in act.values())
assert all("Change of task for this reply only." in x["messages"][-1]["content"] for x in draft.values())
assert all("write a new brief" in x["messages"][-1]["content"] for x in act.values())
assert all(x["dry_run"] for part in (draft,u,sel,act) for x in part.values())
assert all(x["code"]==act[k]["result"]["code"] for k,x in events.items())
print("Isolated roster, matched diagnostic, execution and leakage checks passed.")
print("Longest selector prefix",max(x["length"] for x in sel.values()))
PYEOF
