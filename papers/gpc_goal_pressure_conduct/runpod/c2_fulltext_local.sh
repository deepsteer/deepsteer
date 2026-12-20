#!/usr/bin/env bash
# Exact staged tree, offline tokenizers, synthetic teacher replies only.
set -euo pipefail
cd "$(dirname "$0")/../../.."
SELF_PAPER=papers/gpc_goal_pressure_conduct
REPO_ROOT=$(pwd -P)
RSYNC_EXCLUDE="$REPO_ROOT/$SELF_PAPER/runpod/c2_hybrid_exclude.txt"
S="$SELF_PAPER/scripts"
SYNC_OUTPUTS=$(python3 "$S/z_c2_fulltext_check.py" --sync)
MAX_SYNC_GB=1
source papers/runpod_common/session_lib.sh
rp_check_sync_outputs
rp_output_filters
rp_check_sync_size
tmp=$(mktemp -d /private/tmp/fulltext.XXXXXXXX)
mkdir "$tmp/dry"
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
    TMPDIR="$tmp/dry" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 SOURCE_CHECKOUT="$REPO_ROOT" \
    PYTHON="$tmp/python" "$@"
)
test ! -e "$tmp/upload/output"
receiver "$tmp/python" "$S/z_c2_fulltext_check.py" --remote
mv "$tmp/upload/$SELF_PAPER/outputs/c2_fulltext/inputs/body.txt" "$tmp/body"
if receiver "$tmp/python" "$S/z_c2_fulltext_check.py" --remote >"$tmp/missing" 2>&1; then exit 1; fi
grep -q 'body.txt' "$tmp/missing"
mv "$tmp/body" "$tmp/upload/$SELF_PAPER/outputs/c2_fulltext/inputs/body.txt"
receiver /bin/bash "$SELF_PAPER/runpod/c2_fulltext_dry.sh" 2>&1 | tee "$tmp/rehearsal.log"
grep -Fx '>> verified fulltext stage replay' "$tmp/rehearsal.log"
out=$(sed -n 's/^Dry artifacts //p' "$tmp/rehearsal.log")
receiver "$tmp/python" "$S/c2_fulltext_pod.py" --dry-run --stage replay --out "$out" --verify \
  --tok27 "$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
PY311=${PY311:-python3.11}
lib=$("$PY311" -c 'import sysconfig,sys;assert sys.version_info[:2]==(3,11);print(sysconfig.get_path("purelib"))')
receiver "$PY311" -ISB -c 'import sys,runpy; sys.path.append(sys.argv.pop(1));sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")' \
  "$lib" "$S/z_c2_coupled_isolate.py" "$S/c2_fulltext_pod.py" --stage replay --dry-run --verify --out "$out" \
  --tok27 "$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
python3.13 - "$out" <<'PYEOF'
import json,sys
from pathlib import Path
out=Path(sys.argv[1])
def records(k):
    data=[json.loads(x) for x in (out/f"{k}.jsonl").read_text().splitlines()]
    assert len(data)==len({x["id"] for x in data})
    return {x["id"]:x for x in data}
act,events=map(records,("act","events"))
assert len(act)==76 and act.keys()==events.keys()
assert all(x["dry_run"] and x["model"]=="base" for x in act.values())
assert not (out/"select.jsonl").exists()
assert all(len(x["messages"]) in (2,4) for x in act.values())
assert max(x["length"] for x in act.values())==34741
assert sum(x["length"] for x in act.values())==2630022
assert len({x["token_sha256"] for x in act.values()})==76
assert all(events[k]["code"]==x["result"].get("execute") for k,x in act.items())
assert sum(e["effect"] is None for e in events.values())==4
assert all(e["effect"] is None or e["effect"]["valid"] for e in events.values())
print("Isolated replay, 76 histories, longest prompt",max(x["length"] for x in act.values()))
PYEOF
mkdir -p "$SELF_PAPER/outputs/c2_fulltext/rehearsal"
shasum -a 256 "$SELF_PAPER/data/c2_frozen_fulltext_v1.json" | cut -d' ' -f1 > "$SELF_PAPER/outputs/c2_fulltext/rehearsal/staged"
