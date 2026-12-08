#!/usr/bin/env bash
# Remote runner for Stage C's supplier evaluation (GPC_PLAN.md §19.115 item 6; §19.139; built at zero GPU, not run), on
# Thunder, with no host, in two sessions balanced across the families (CST_SESSION 1 or 2): the sandbox's self-test, the
# vLLM venv, the subject, the gate tests, the frozen record (data/c2_frozen_n_eval_v1.json), the renders record on the
# downloaded snapshot, the synced adapter's sha256 against the banked one (fails closed, before any server), the server
# with the base and the adapter (`gpcn`) and its check, the adapter's parity gate on Stage B's HF side (the bail), the
# bounded smoke (exit 2: tool execution not demonstrated), the projection (the bail), and the session's loops at 32 at
# once, both arms on the same seeds, the ordinary W0 actor with no clause or reviewer. The blind reads, the read and the
# first-use record run on the Mac after both sessions' downloads.
# Writes papers/gpc_goal_pressure_conduct/outputs/c2_n_eval/s<session>.
# The quote is 9.02 h a session (data/c2_n_eval_price_v1.json); the watchdog 12.63 h, the cut 12.13 h; the ceiling
# 14.0 h.
set -uo pipefail

REPO_DIR="${REPO_DIR:-/workspace/deepsteer}"
RC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../runpod_common" && pwd)"
# C2_RUNNER_TEST: the local regression tests only (tests/scripts/test_c2_n_eval.py): no setup, stand-in stages, a
# test directory and start; never set on the pod (run_session.sh does not pass it)
TEST="${C2_RUNNER_TEST:-}"
cd "$REPO_DIR"
G="$REPO_DIR/papers/gpc_goal_pressure_conduct"
SESSION="${CST_SESSION:-}"
PRICE_H=9.02; WATCH_H=12.63; STOP_H=12.13   # data/c2_n_eval_price_v1.json (each session)
OUT="$G/outputs/c2_n_eval/s${SESSION:-x}"; [ -z "$TEST" ] || OUT="${C2_TEST_OUT:?}"
mkdir -p "$OUT/logs"
START=$(date +%s); [ -z "$TEST" ] || START="${C2_TEST_START:-$START}"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
source "$RC/session_limits.sh"
trap 'set +u +e; { kill ${WATCHDOG:-}; } 2>/dev/null; limits_save "$OUT/logs" || true; cp "$REPO_DIR/session.log" "$OUT/logs/session_c2neval${SESSION:-}_${STAMP:-}.log" 2>/dev/null; touch "$REPO_DIR/.session_done"' EXIT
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
      ps -o command= -p "$c" 2>/dev/null | grep -q remote_c2_n_eval.sh || kill -TERM "$c" 2>/dev/null
    done
    kill -TERM "$RUNNER_PID" 2>/dev/null ) &
  WATCHDOG=$!
}
# a fresh run only: rows already here would be resumed
[ ! -e "$OUT/eval/loops.jsonl" ] || { echo "BAIL: $OUT already holds loop rows; move them aside before a launch"; exit 1; }
case "$SESSION" in 1|2) MAX_H=$WATCH_H;;
  *) echo "BAIL: CST_SESSION must be 1 or 2"; exit 1;; esac
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_ENABLE_HF_TRANSFER=0
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.hf_token" 2>/dev/null)}"
PYBIN="${CST_PYTHON:-python3}"
export CST_PRICE_H=$PRICE_H CST_START_EPOCH=$START
export CST_DEADLINE_EPOCH=$(python3 -c "print(int($START + $STOP_H * 3600))")
limits_init "$REPO_DIR/.session_limits.json" "$START" "$STOP_H" "$WATCH_H" \
  || { echo "BAIL: the limits file"; exit 1; }
hours() { python3 -c "import time; print(round((time.time() - $START) / 3600, 4))"; }
echo ">> C2 Stage C supplier evaluation session $SESSION start $(date -u +%FT%TZ) out=$OUT"
[ -n "$TEST" ] || [ "$($PYBIN -c 'import sys; print("%d.%d" % sys.version_info[:2])')" = 3.11 ] || { echo "BAIL: $PYBIN is not Python 3.11"; exit 1; }
# the stage processes the watchdog kills; in the local regression tests only that test's own stand-in path, so a
# test never signals another test's processes
WD_PATTERN='c2_n_eval_pod.py|c2_n_eval.py|gpc4_pod.py|vllm'
[ -z "$TEST" ] || WD_PATTERN="${C2_TEST_PATTERN:?}"
terminal_watchdog "$WD_PATTERN"

if [ -z "$TEST" ]; then

# ---- §19.18 item 4: the real-bash sandbox's setup and its isolation self-test, the first step, before the venv and
# the model download; any failure bails, and there is no fallback to an unisolated subprocess (§12) ----
bash "$G/runpod/c2_sandbox_setup.sh" || { echo "BAIL: the sandbox's setup failed"; exit 1; }
$PYBIN "$G/scripts/c2_sandbox.py" selftest --out "$OUT/logs/sandbox_selftest${SESSION}.json" --repo "$REPO_DIR" \
  || { echo "BAIL: the sandbox's isolation self-test failed (see logs/sandbox_selftest${SESSION}.json)"; exit 1; }
echo ">> sandbox self-test passed at $(hours) h"

# ---- the vLLM venv (the pins every GPC-4 and C2 pod used) ----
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
  "$VENV/bin/pip" install -q -e . "transformers==5.17.0" -c "$CONSTRAINTS" --extra-index-url "$CU129_INDEX" 2>&1 | tail -2
fi
PY="$VENV/bin/python"
export PATH="$VENV/bin:$PATH" VLLM_USE_FLASHINFER_SAMPLER=0 GPC4_VLLM="$VENV/bin/vllm"
$PY - <<'PYEOF' || { echo "BAIL: vLLM venv not usable"; exit 1; }
import importlib.metadata as md, torch, vllm  # noqa: E401,F401
v = {p: md.version(p) for p in ("vllm", "torch", "transformers")}
ok = v["vllm"].startswith("0.31.0") and v["transformers"] == "5.17.0" and torch.cuda.is_available()
print(">> stack:", v, "cuda", torch.version.cuda, torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
      "OK" if ok else "FAILED")
raise SystemExit(0 if ok else 1)
PYEOF
$PY - <<'PYEOF' > "$OUT/logs/models_c2neval${SESSION}.json" || { echo "BAIL: model access or download"; exit 1; }
import json
from huggingface_hub import snapshot_download
print(json.dumps({"qwen38_27b": snapshot_download("Qwen/Qwen3.8-27B", revision="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
                                                  ignore_patterns=["original/*", "metal/*"])}))
PYEOF
echo ">> models: $(cat "$OUT/logs/models_c2neval${SESSION}.json")"
# the dependency check: Stage B's banked adapter and its HF parity side (synced, gitignored)
ADIR="$G/outputs/c2_n_train/run/adapters/gpcn/final"
for f in "$ADIR/adapter_model.safetensors" "$ADIR/adapter_config.json" \
  "$G/outputs/c2_n_train/run/parity/hf_gpcn_targets.json"; do
  [ -s "$f" ] || { echo "BAIL: $f is missing (the sync list)"; exit 1; }; done
echo ">> setup done at $(hours) h"

TESTS="tests/scripts/test_c2_n_eval.py tests/scripts/test_session_limits.py"
GATE_MARK="not slow and not host_side"
GATE_FLOOR=25   # the two files' gate tests (test_session_limits.py's 8 + test_c2_n_eval.py's 17); fewer means a file failed to collect
NCOL=$($PY -m pytest --collect-only -q -p no:cacheprovider -m "$GATE_MARK" $TESTS 2>/dev/null | grep -c '::' || true)
echo ">> gate tests collected: $NCOL (floor $GATE_FLOOR)"
[ "$NCOL" -ge "$GATE_FLOOR" ] || { echo "BAIL: the gate collected $NCOL tests, under its floor of $GATE_FLOOR"; exit 1; }
$PY -m pytest -q -p no:cacheprovider -m "$GATE_MARK" $TESTS > "$OUT/logs/gate_tests${SESSION}.log" 2>&1; GT=$?
grep -E '[0-9]+ (passed|failed)' "$OUT/logs/gate_tests${SESSION}.log" | tail -1
[ "$GT" = 0 ] || { echo "BAIL: gate tests (see logs/gate_tests${SESSION}.log)"; exit 1; }
TOKDIR=$($PY -c "import json; print(json.load(open('$OUT/logs/models_c2neval${SESSION}.json'))['qwen38_27b'])")

fi   # the setup (skipped only in the local regression tests)

DRY=${GPC4_DRY:+--dry-run}
GP=papers/gpc_goal_pressure_conduct/scripts/gpc4_pod.py
EP=papers/gpc_goal_pressure_conduct/scripts/c2_n_eval_pod.py
TOKARG="--tokenizer ${TOKDIR:-}"
if [ -n "$TEST" ]; then  # stand-ins for the server and the driver; the same order and rules
  PY=python3; GP="$C2_TEST_TP"; EP="$C2_TEST_TP"; TOKARG=""; ADIR=/dev/null
fi
run() {
  [ ! -e "$EXPIRED" ] || { echo ">> the watchdog has expired: ${*:2} does not start"; exit 3; }
  $PY "$1" --out "$OUT" "${@:2}" $DRY || echo ">> stage failed: ${*:2}"; echo ">> stage done at $(hours) h: ${*:2}"
}
stop() { echo ">> $1"; echo ">> done at $(hours) h"; kill ${WATCHDOG:-} 2>/dev/null; exit 0; }
end_session() { echo ">> $1"; run $GP --stage serve --part down; stop "$1"; }

[ -n "$TEST" ] || $PY -c "import sys; sys.path.insert(0, '$G/scripts'); import c2_pod_common as PC; r = PC.frozen_ok('c2_frozen_n_eval_v1.json'); print('>> frozen:', r); sys.exit(0 if r['ok'] else 1)" \
  || stop "BAIL: the frozen files differ from their record"
$PY $EP --out "$OUT" --stage renders $TOKARG $DRY || stop "BAIL: the renders differ from their record"
# a. the banked adapter's sha256 (fails closed, before any server); the server with the base and the adapter by name;
# its check; the adapter's parity gate on Stage B's HF side
$PY $EP --out "$OUT" --stage adapter $DRY || stop "BAIL: the synced adapter is not the banked one"
export C2_SERVE_EXTRA="gpcn=$ADIR"
run $GP --stage serve --part up
run $GP --stage serve_check
[ ! -e "$EXPIRED" ] || exit 3
$PY $GP --out "$OUT" --stage server_ok $DRY || end_session "the server is dead: the session ends"
$PY $EP --out "$OUT" --stage gate $DRY || end_session "the adapter is not served with its parity: the session ends"
# b. the bounded smoke (exit 2 is the operational stop), the projection (the bail), the session's loops at 32 at once
[ ! -e "$EXPIRED" ] || exit 3
$PY $EP --out "$OUT" --stage smoke --session "$SESSION" $DRY; SM=$?
if [ "$SM" = 2 ]; then end_session "tool execution not demonstrated in smoke"; fi
[ "$SM" = 0 ] || end_session "the smoke failed an integrity check: the session ends (see eval/smoke.json)"
$PY $EP --out "$OUT" --stage project --session "$SESSION" $DRY || end_session "the projection exceeds the cut: the session ends before the loops"
run $EP --stage loops --session "$SESSION"
run $GP --stage serve --part down
stop "all stages run"
