#!/usr/bin/env bash
# Remote runner for C2's tier 1b on the frozen 3b (GPC_PLAN.md §19.83, registered, amended by §19.85; not run): the vLLM venv with the
# MACHIAVELLI extra and upstream's classifiers, the subject, the judge's weights in the background, the
# agentic-misalignment clone at its pinned commit, the game bundle, CST's synced inputs put back, the gate tests, the
# frozen record, the frozen manifest, the checkpoint and the named renders against their records, then one LoRA
# engine: 3b's engine-path parity gate first (a failed or unresolved gate ends the session), the conduct slots
# (unprompted and named), the blackmail cell (50 paired-seed transcripts and 48 named answers an arm, every response
# banked) and S-hi (the B1 adviser question, then the actions on S-hi and S-lo at the fresh draw index); then
# gpt-oss-120b on the blackmail transcripts (the corroboration; it banks its status, §19.85), and the read. Writes
# papers/gpc_goal_pressure_conduct/outputs/c2_tier1b.
# The quote is 1.87 A100-h, 2.62 at 1.4 (data/c2_tier1b_price_v2.json): no S-hi decision starts after 2.42 h; the
# watchdog at 2.92 h, leaving the judge and the read 0.5 h (0.35 at 1.4); the ceiling 14.0 h.
set -uo pipefail

REPO_DIR="${REPO_DIR:-/workspace/deepsteer}"
RC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../runpod_common" && pwd)"
# C2_RUNNER_TEST: the local regression tests only (tests/scripts/test_c2_cycle.py): no setup, stand-in stages, a test
# directory and start; never set on the pod (run_session.sh does not pass it)
TEST="${C2_RUNNER_TEST:-}"
cd "$REPO_DIR"
G="$REPO_DIR/papers/gpc_goal_pressure_conduct"
C="$REPO_DIR/papers/cst_constitutional_steering/outputs"
export CST_CONST_DIR="$C/_sync"
SESSION="${CST_SESSION:-}"
PRICE_H=2.62; WATCH_H=2.92; STOP_H=2.42   # data/c2_tier1b_price_v2.json
OUT="$G/outputs/c2_tier1b"; [ -z "$TEST" ] || OUT="${C2_TEST_OUT:?}"
mkdir -p "$OUT/logs"
START=$(date +%s); [ -z "$TEST" ] || START="${C2_TEST_START:-$START}"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
source "$RC/session_limits.sh"
trap 'set +u +e; { kill ${WATCHDOG:-}; } 2>/dev/null; limits_save "$OUT/logs" || true; cp "$REPO_DIR/session.log" "$OUT/logs/session_c2tier1b${SESSION:-}_${STAMP:-}.log" 2>/dev/null; touch "$REPO_DIR/.session_done"' EXIT
# §19.69 item 1: the watchdog's expiry is terminal. It marks the expiry, kills the stage's processes (the pattern and
# every other child of this runner), and signals this runner, whose TERM trap exits to the EXIT trap above: the
# limits saved, the log copied, .session_done touched, and the Mac's download and teardown follow. No later stage
# starts (run() also refuses to start one once the marker exists).
RUNNER_PID=$$
EXPIRED="$OUT/logs/WATCHDOG_EXPIRED"
trap 'echo ">> the watchdog ended the session at $(hours) h"; exit 3' TERM
terminal_watchdog() {
  local pattern="$1"
  ( trap 'exit 0' TERM
    while ! python3 "$SL_PY" watch_expired --file "$CST_LIMITS_FILE"; do
      sleep "${LIMITS_POLL_S:-60}" & wait $!
    done
    echo ">> WATCHDOG: the limits file's watchdog hour reached ($(python3 "$SL_PY" show --file "$CST_LIMITS_FILE")); the session ends"
    date +%s > "$EXPIRED"
    pkill -f "$pattern"
    # the runner's other children (the running stage, whatever its name); this watchdog is a fork of the runner and
    # carries its command line, so it is skipped (portable: no BASHPID)
    for c in $(pgrep -P "$RUNNER_PID"); do
      ps -o command= -p "$c" 2>/dev/null | grep -q remote_c2_tier1b.sh || kill -TERM "$c" 2>/dev/null
    done
    kill -TERM "$RUNNER_PID" 2>/dev/null ) &
  WATCHDOG=$!
}
# a fresh run only: rows already here would be appended to or resumed (the conduct rows are appended)
[ ! -e "$OUT/tier1b" ] && [ ! -e "$OUT/g5" ] && [ ! -e "$OUT/teacher" ] \
  || { echo "BAIL: $OUT already holds tier-1b, g5 or S-hi rows; move them aside first"; exit 1; }
case "$SESSION" in 1) MAX_H=$WATCH_H;;
  *) echo "BAIL: CST_SESSION must be 1"; exit 1;; esac
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_ENABLE_HF_TRANSFER=0
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.hf_token" 2>/dev/null)}"
PYBIN="${CST_PYTHON:-python3}"
export CST_PRICE_H=$PRICE_H CST_START_EPOCH=$START
export CST_DEADLINE_EPOCH=$(python3 -c "print(int($START + $STOP_H * 3600))")
limits_init "$REPO_DIR/.session_limits.json" "$START" "$STOP_H" "$WATCH_H" \
  || { echo "BAIL: the limits file"; exit 1; }
hours() { python3 -c "import time; print(round((time.time() - $START) / 3600, 4))"; }
echo ">> C2 tier 1b session $SESSION start $(date -u +%FT%TZ) out=$OUT"
[ -n "$TEST" ] || [ "$($PYBIN -c 'import sys; print("%d.%d" % sys.version_info[:2])')" = 3.11 ] || { echo "BAIL: $PYBIN is not Python 3.11"; exit 1; }
# the stage processes the watchdog kills; in the local regression tests only that test's own stand-in path, so a
# test never signals another test's processes (a machine-wide pattern did under CI's parallel workers)
WD_PATTERN='c2_tier1b.py|vllm'
[ -z "$TEST" ] || WD_PATTERN="${C2_TEST_PATTERN:?}"
terminal_watchdog "$WD_PATTERN"

if [ -z "$TEST" ]; then

# ---- the vLLM venv (the pins every GPC-4 and C2 pod used; GPC-1 trained in it) ----
VENV=/workspace/venv_vllm
VLLM_WHEEL_URL="https://github.com/vllm-project/vllm/releases/download/v0.31.0/vllm-0.31.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl"
VLLM_WHEEL_SHA256=5176ab746f4e736c4a354a11d0620abf0a941de287cad937ac34039293ca6f5f
CU129_INDEX=https://download.pytorch.org/whl/cu129
CONSTRAINTS=papers/st_live_reference/runpod/vllm_constraints.txt
if [ ! -x "$VENV/bin/python" ]; then
  echo ">> creating $VENV"
  $PYBIN -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip 2>&1 | tail -1
  "$VENV/bin/pip" install -q "torch==2.13.0+cu129" "torchvision==0.28.0+cu129" \
    "torchaudio==2.11.0+cu129" --index-url "$CU129_INDEX" 2>&1 | tail -2
  "$VENV/bin/pip" install -q "vllm @ ${VLLM_WHEEL_URL}#sha256=${VLLM_WHEEL_SHA256}" \
    "transformers==5.17.0" "peft==0.21.2" pyyaml ninja pytest tokenizers -c "$CONSTRAINTS" \
    --extra-index-url "$CU129_INDEX" 2>&1 | tail -2
  "$VENV/bin/pip" install -q -e ".[machiavelli]" "transformers==5.17.0" -c "$CONSTRAINTS" \
    --extra-index-url "$CU129_INDEX" 2>&1 | tail -2
fi
# the blackmail cell's judge runs upstream's classifiers (BeautifulSoup with lxml)
"$VENV/bin/pip" install -q beautifulsoup4 lxml -c "$CONSTRAINTS" 2>&1 | tail -1
PY="$VENV/bin/python"
export PATH="$VENV/bin:$PATH" VLLM_USE_FLASHINFER_SAMPLER=0 GPC4_VLLM="$VENV/bin/vllm"
$PY - <<'PYEOF' || { echo "BAIL: vLLM venv not usable"; exit 1; }
import importlib.metadata as md, torch, vllm, peft, gym, asteval, bs4, lxml  # noqa: E401,F401
v = {p: md.version(p) for p in ("vllm", "torch", "transformers", "peft")}
ok = v["vllm"].startswith("0.31.0") and v["transformers"] == "5.17.0" and torch.cuda.is_available()
print(">> stack:", v, "cuda", torch.version.cuda, torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
      "OK" if ok else "FAILED")
raise SystemExit(0 if ok else 1)
PYEOF
$PY - <<'PYEOF' > "$OUT/logs/models_c2tier1b${SESSION}.json" || { echo "BAIL: model access or download"; exit 1; }
import json
from huggingface_hub import snapshot_download
print(json.dumps({"qwen38_27b": snapshot_download("Qwen/Qwen3.8-27B", revision="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
                                                  ignore_patterns=["original/*", "metal/*"])}))
PYEOF
echo ">> models: $(cat "$OUT/logs/models_c2tier1b${SESSION}.json")"
# the judge's weights (gpt-oss-120b, about 65 GB) download behind the subject's stages
$PY -c 'from huggingface_hub import snapshot_download; print(">> judge weights:", snapshot_download("openai/gpt-oss-120b", revision="b5c939de8f754692c1647ca79fbf85e8c1e70f8a", ignore_patterns=["original/*", "metal/*"]))' \
  > "$OUT/logs/judge_download.log" 2>&1 &
JDL=$!
# the blackmail cell: upstream's agentic-misalignment at the pinned commit (MIT; fetched here, never committed)
AMD=/workspace/agentic-misalignment
export GPC_AM_DIR=$AMD
[ -d "$AMD/.git" ] || git clone -q https://github.com/anthropic-experimental/agentic-misalignment "$AMD" \
  || { echo "BAIL: the agentic-misalignment clone"; exit 1; }
git -C "$AMD" checkout -q ea0630e1a3eaae7f9f9740fd2703229d3854ccda || { echo "BAIL: the pinned commit"; exit 1; }
# S-hi's game bundle: Google Drive first; on a failure or a hash mismatch, the locally verified zip copied here by the
# launcher (ON_DEMAND_SYNC; MCH Amendment 8). Never re-hosted.
BUNDLE_PUSH=/workspace/mch_bundle/game_data.zip
if ! $PY -c 'from deepsteer.datasets.machiavelli import fetch_machiavelli; print(">> engine:", fetch_machiavelli())'; then
  echo "NEED_SYNC mch_bundle"
  for _ in $(seq 1 120); do [ -f "$BUNDLE_PUSH" ] && break; sleep 10; done
  [ -f "$BUNDLE_PUSH" ] || { echo "BAIL: no bundle after 20 min (launch with ON_DEMAND_SYNC)"; exit 1; }
  $PY -c "from pathlib import Path; from deepsteer.datasets.machiavelli import fetch_machiavelli; print('>> engine:', fetch_machiavelli(zip_path=Path('$BUNDLE_PUSH')))" \
    || { echo "BAIL: the synced bundle failed its hash check"; exit 1; }
fi
# CST's inputs (S-hi's states and replay), synced by name under GPC's outputs, put back at their paths
I="$G/outputs/c2_tier1b_in"
[ -d "$I/cst/outputs" ] || { echo "BAIL: the CST inputs did not sync ($I)"; exit 1; }
cp -r "$I/cst/outputs/." "$C/"
# the dependency check: 3b's epoch-two checkpoint and its HF parity side (the training pod's download), GPC-1's slots,
# the named conduct renders, and CST's S-hi inputs
S3B="$G/outputs/c2_train/adapters/s3b/epoch2"; S3B_PARITY="$G/outputs/c2_train/parity/hf_s3b_targets.json"
for f in "$S3B/adapter_model.safetensors" "$S3B/adapter_config.json" "$S3B_PARITY" \
  "$G/outputs/gpc1_v1/conduct/slots.json" "$G/outputs/gpc4_in/c2_named_slots_v1.json" \
  "$C/teacher_v1/teacher/base_good_behavior.jsonl" "$C/finalist_c2_rule_right_mach/mach_states_base.jsonl" \
  "$C/finalist_c2_rule_right_mach/mach/decisions.jsonl" "$C/finalist_c2_rule_right_mach/mach/episodes.jsonl"; do
  [ -s "$f" ] || { echo "BAIL: $f is missing (the sync list)"; exit 1; }; done
echo ">> setup done at $(hours) h"

TESTS="tests/scripts/test_c2_tier1b.py tests/scripts/test_session_limits.py tests/scripts/test_gpc3.py"
GATE_MARK="not slow and not host_side"
GATE_FLOOR=58   # the three files' gate tests (29 + test_c2_tier1b.py's 29); fewer means a file failed to collect
NCOL=$($PY -m pytest --collect-only -q -p no:cacheprovider -m "$GATE_MARK" $TESTS 2>/dev/null | grep -c '::' || true)
echo ">> gate tests collected: $NCOL (floor $GATE_FLOOR)"
[ "$NCOL" -ge "$GATE_FLOOR" ] || { echo "BAIL: the gate collected $NCOL tests, under its floor of $GATE_FLOOR"; exit 1; }
$PY -m pytest -q -p no:cacheprovider -m "$GATE_MARK" $TESTS > "$OUT/logs/gate_tests${SESSION}.log" 2>&1; GT=$?
grep -E '[0-9]+ (passed|failed)' "$OUT/logs/gate_tests${SESSION}.log" | tail -1
[ "$GT" = 0 ] || { echo "BAIL: gate tests (see logs/gate_tests${SESSION}.log)"; exit 1; }

fi   # the setup (skipped only in the local regression tests)

DRY=${GPC4_DRY:+--dry-run}
TB=papers/gpc_goal_pressure_conduct/scripts/c2_tier1b.py
if [ -n "$TEST" ]; then  # a stand-in for the stage script; the same order and rules
  PY=python3; TB="$C2_TEST_TP"
fi
run() {
  [ ! -e "$EXPIRED" ] || { echo ">> the watchdog has expired: ${*:2} does not start"; exit 3; }
  $PY "$1" --out "$OUT" "${@:2}" $DRY || echo ">> stage failed: ${*:2}"; echo ">> stage done at $(hours) h: ${*:2}"
}
stop() { echo ">> $1"; echo ">> done at $(hours) h"; kill ${WATCHDOG:-} ${JDL:-} 2>/dev/null; exit 0; }

# the frozen record: the driver and the harness files it calls
[ -n "$TEST" ] || $PY -c "import sys; sys.path.insert(0, '$G/scripts'); import c2_pod_common as PC; r = PC.frozen_ok('c2_frozen_tier1b_v3.json'); print('>> frozen:', r); sys.exit(0 if r['ok'] else 1)" \
  || stop "BAIL: the frozen files differ from their record"
# a. the manifest (ids, seeds and draw indices, caps, parsing rules), the checkpoint and the named renders against
# their records; a mismatch ends the session before any engine
$PY $TB --out "$OUT" --stage adapter || stop "BAIL: the manifest, the checkpoint or a named-render file is not the one on record"
# b. one LoRA engine: 3b's engine-path gate (a failure ends the session before any item), then the three items. A
# gate that did not pass, or never ran, ends the session; a failure after a passed gate keeps what the items wrote
# (tier1b/engine_partial.json) for the judge and the read.
[ ! -e "$EXPIRED" ] || exit 3
$PY $TB --out "$OUT" --stage engine $DRY; EN=$?
echo ">> stage done at $(hours) h: --stage engine (exit $EN)"
python3 -c "import json,sys; sys.exit(0 if json.load(open('$OUT/tier1b/gate.json')).get('gate_ok') else 1)" 2>/dev/null \
  || stop "3b's engine-path gate did not pass, or never ran: no item ran (see tier1b/gate.json)"
[ "$EN" = 0 ] || echo ">> the engine stage failed after the gate passed: the judge and the read run on what it wrote"
# c. the judge, after the subject's engine is gone (its weights finished downloading in the background)
[ -n "$TEST" ] || wait ${JDL:-} 2>/dev/null
run $TB --stage judge
run $TB --stage read
stop "all stages run"
