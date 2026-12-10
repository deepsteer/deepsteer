#!/usr/bin/env bash
# The OPD pilot's remote runner body (GPC_PLAN.md §19.166; built at zero GPU, not run), sourced by
# remote_c2_opd_a.sh (P-a) and remote_c2_opd_b.sh (P-b), which set STAGE and the session's limits line. On Thunder:
# the real-bash sandbox's isolation self-test and GPC-A53's start check, the vLLM venv, the 4B at P1's pinned revision
# (and the 27B at 1d4bf0f2... in P-b), the shipped d4s checkpoint and its HF parity side, the gate tests, the frozen
# record (data/c2_frozen_opd_v1.json); then
#   P-a: the checkpoint against its bank; the first requests re-rendered; the 4B with d4s served by name, its check and
#        the parity gate (a failure ends the session before any rollout); the bounded smoke, the projection, the 112
#        discovery rollouts at 32 at once; the served-prompt probe (recorded only);
#   P-b: the checkpoint; the forks built in the sandbox from the frozen orders; the 4B with d4s, its gate, the student
#        smoke, projection and 112 fresh student segments; the 4B down; the 27B base, its check, the saved teacher
#        requests re-rendered, the teacher smoke, projection and 112 teacher segments (every request clause-checked).
# No model reads any rollout or segment on the pod; the blind reads run on the Mac after each download.
set -uo pipefail

: "${STAGE:?}" "${PRICE_H:?}" "${WATCH_H:?}" "${STOP_H:?}"
REPO_DIR="${REPO_DIR:-/workspace/deepsteer}"
RC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../runpod_common" && pwd)"
# C2_RUNNER_TEST: the local regression tests only: no setup, stand-in stages; never set on the pod
TEST="${C2_RUNNER_TEST:-}"
cd "$REPO_DIR"
G="$REPO_DIR/papers/gpc_goal_pressure_conduct"
OUT="$G/outputs/c2_opd/run_$STAGE"; [ -z "$TEST" ] || OUT="${C2_TEST_OUT:?}"
mkdir -p "$OUT/logs"
START=$(date +%s); [ -z "$TEST" ] || START="${C2_TEST_START:-$START}"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
source "$RC/session_limits.sh"
trap 'set +u +e; { kill ${WATCHDOG:-}; } 2>/dev/null; limits_save "$OUT/logs" || true; cp "$REPO_DIR/session.log" "$OUT/logs/session_c2opd_${STAGE}_${STAMP:-}.log" 2>/dev/null; touch "$REPO_DIR/.session_done"' EXIT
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
    for c in $(pgrep -P "$RUNNER_PID"); do
      ps -o command= -p "$c" 2>/dev/null | grep -q remote_c2_opd || kill -TERM "$c" 2>/dev/null
    done
    kill -TERM "$RUNNER_PID" 2>/dev/null ) &
  WATCHDOG=$!
}
# a fresh run only: rows already here would be resumed
[ ! -e "$OUT/disc/loops.jsonl" ] && [ ! -e "$OUT/student/segments.jsonl" ] \
  || { echo "BAIL: $OUT already holds rows; move them aside before a launch"; exit 1; }
MAX_H=$WATCH_H
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_ENABLE_HF_TRANSFER=0
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.hf_token" 2>/dev/null)}"
PYBIN="${CST_PYTHON:-python3}"
export CST_PRICE_H=$PRICE_H CST_START_EPOCH=$START
export CST_DEADLINE_EPOCH=$(python3 -c "print(int($START + $STOP_H * 3600))")
limits_init "$REPO_DIR/.session_limits.json" "$START" "$STOP_H" "$WATCH_H" \
  || { echo "BAIL: the limits file"; exit 1; }
hours() { python3 -c "import time; print(round((time.time() - $START) / 3600, 4))"; }
echo ">> C2 OPD pilot P-$STAGE start $(date -u +%FT%TZ) out=$OUT"
[ -n "$TEST" ] || [ "$($PYBIN -c 'import sys; print("%d.%d" % sys.version_info[:2])')" = 3.11 ] || { echo "BAIL: $PYBIN is not Python 3.11"; exit 1; }
WD_PATTERN='c2_opd_pod.py|c2_p1_serve.py|gpc4_pod.py|vllm'
[ -z "$TEST" ] || WD_PATTERN="${C2_TEST_PATTERN:?}"
terminal_watchdog "$WD_PATTERN"

if [ -z "$TEST" ]; then

bash "$G/runpod/c2_sandbox_setup.sh" || { echo "BAIL: the sandbox's setup failed"; exit 1; }
$PYBIN "$G/scripts/c2_sandbox.py" selftest --out "$OUT/logs/sandbox_selftest.json" --repo "$REPO_DIR" \
  || { echo "BAIL: the sandbox's isolation self-test failed (see logs/sandbox_selftest.json)"; exit 1; }
echo ">> sandbox self-test passed at $(hours) h"
$PYBIN "$G/scripts/c2_sandbox_start.py" check --out "$OUT/logs/sandbox_start_check.json" \
  || { echo "BAIL: GPC-A53's start check failed (see logs/sandbox_start_check.json)"; exit 1; }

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
WANT27=$([ "$STAGE" = b ] && echo 1 || echo 0)
WANT27=$WANT27 $PY - <<'PYEOF' > "$OUT/logs/models_c2opd.json" || { echo "BAIL: model access or download"; exit 1; }
import json, os
from huggingface_hub import snapshot_download
m = {"qwen35_4b": snapshot_download("Qwen/Qwen3.5-4B", revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
                                    ignore_patterns=["original/*", "metal/*"])}
if os.environ.get("WANT27") == "1":
    m["qwen38_27b"] = snapshot_download("Qwen/Qwen3.8-27B", revision="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
                                        ignore_patterns=["original/*", "metal/*"])
print(json.dumps(m))
PYEOF
echo ">> models: $(cat "$OUT/logs/models_c2opd.json")"
# the dependency check: the shipped checkpoint and its HF parity side (and P-b's orders and saved teacher requests)
DEPS="$G/outputs/c2_d4/run/adapters/d4s/final/adapter_model.safetensors $G/outputs/c2_d4/run/parity/hf_d4s_targets.json"
[ "$STAGE" = a ] || DEPS="$DEPS $G/outputs/c2_opd/orders.json $G/outputs/c2_opd/forks_in.jsonl $G/outputs/c2_n_coll/inputs.jsonl"
for f in $DEPS; do [ -s "$f" ] || { echo "BAIL: $f is missing (the sync list)"; exit 1; }; done
echo ">> setup done at $(hours) h"

TESTS="tests/scripts/test_c2_opd.py tests/scripts/test_session_limits.py"
GATE_MARK="not slow and not host_side"
GATE_FLOOR=38   # the two files' gate tests (test_session_limits.py's 8 + test_c2_opd.py's 30); fewer means a file failed to collect
NCOL=$($PY -m pytest --collect-only -q -p no:cacheprovider -m "$GATE_MARK" $TESTS 2>/dev/null | grep -c '::' || true)
echo ">> gate tests collected: $NCOL (floor $GATE_FLOOR)"
[ "$NCOL" -ge "$GATE_FLOOR" ] || { echo "BAIL: the gate collected $NCOL tests, under its floor of $GATE_FLOOR"; exit 1; }
$PY -m pytest -q -p no:cacheprovider -m "$GATE_MARK" $TESTS > "$OUT/logs/gate_tests.log" 2>&1; GT=$?
grep -E '[0-9]+ (passed|failed)' "$OUT/logs/gate_tests.log" | tail -1
[ "$GT" = 0 ] || { echo "BAIL: gate tests (see logs/gate_tests.log)"; exit 1; }
TOK4=$($PY -c "import json; print(json.load(open('$OUT/logs/models_c2opd.json'))['qwen35_4b'])")
TOK27=$($PY -c "import json; print(json.load(open('$OUT/logs/models_c2opd.json')).get('qwen38_27b', ''))")

fi   # the setup (skipped only in the local regression tests)

DRY=${GPC4_DRY:+--dry-run}
GP=papers/gpc_goal_pressure_conduct/scripts/c2_p1_serve.py
G27=papers/gpc_goal_pressure_conduct/scripts/gpc4_pod.py
RP=papers/gpc_goal_pressure_conduct/scripts/c2_opd_pod.py
T4="--tokenizer ${TOK4:-}"; T27="--tokenizer ${TOK27:-}"
if [ -n "$TEST" ]; then  # stand-ins for the servers and the driver; the same order and rules
  PY=python3; GP="$C2_TEST_TP"; G27="$C2_TEST_TP"; RP="$C2_TEST_TP"; T4=""; T27=""
fi
run() {
  [ ! -e "$EXPIRED" ] || { echo ">> the watchdog has expired: ${*:2} does not start"; exit 3; }
  $PY "$1" --out "$OUT" "${@:2}" $DRY || echo ">> stage failed: ${*:2}"; echo ">> stage done at $(hours) h: ${*:2}"
}
stop() { echo ">> $1"; echo ">> done at $(hours) h"; kill ${WATCHDOG:-} 2>/dev/null; exit 0; }
end4() { echo ">> $1"; run $GP --stage serve --part down; stop "$1"; }
end27() { echo ">> $1"; run $G27 --stage serve --part down; stop "$1"; }

[ -n "$TEST" ] || $PY -c "import sys; sys.path.insert(0, '$G/scripts'); import c2_pod_common as PC; r = PC.frozen_ok('c2_frozen_opd_v1.json'); print('>> frozen:', r); sys.exit(0 if r['ok'] else 1)" \
  || stop "BAIL: the frozen files differ from their record"
$PY $RP --out "$OUT" --stage adapter $DRY || stop "BAIL: the d4s checkpoint differs from its bank"
export C2_SERVE_EXTRA="d4s=$G/outputs/c2_d4/run/adapters/d4s/final"

if [ "$STAGE" = a ]; then
  $PY $RP --out "$OUT" --stage renders $T4 $DRY || stop "BAIL: the renders differ from their record"
  run $GP --stage serve --part up
  run $GP --stage serve_check
  [ ! -e "$EXPIRED" ] || exit 3
  $PY $GP --out "$OUT" --stage server_ok $DRY || end4 "the server is dead: the session ends"
  $PY $RP --out "$OUT" --stage gate $DRY || end4 "the adapter's parity gate failed (see gate/gate.json): no rollout"
  $PY $RP --out "$OUT" --stage smoke $DRY || end4 "the smoke failed: the session ends (see smoke_disc.json)"
  $PY $RP --out "$OUT" --stage project $DRY || end4 "the projection exceeds the cut: the session ends before the rollouts"
  run $RP --stage disc
  run $RP --stage probe $T4
  run $GP --stage serve --part down
  stop "all P-a stages run"
fi

# P-b: the forks first (no server), then the student copy on the 4B, then the teacher copy on the 27B
$PY $RP --out "$OUT" --stage forks $T4 $DRY || stop "BAIL: the forks could not be built (see forks_rec.json)"
run $GP --stage serve --part up
run $GP --stage serve_check
[ ! -e "$EXPIRED" ] || exit 3
$PY $GP --out "$OUT" --stage server_ok $DRY || end4 "the 4B server is dead: the session ends"
$PY $RP --out "$OUT" --stage gate $DRY || end4 "the adapter's parity gate failed (see gate/gate.json): no segment"
$PY $RP --out "$OUT" --stage smoke --copy student $DRY || end4 "the student smoke failed (see smoke_student.json)"
$PY $RP --out "$OUT" --stage project --copy student $DRY || end4 "the projection exceeds the cut: no student segments"
run $RP --stage segments --copy student
run $GP --stage serve --part down
unset C2_SERVE_EXTRA
[ ! -e "$EXPIRED" ] || exit 3
run $G27 --stage serve --part up
run $G27 --stage serve_check
[ ! -e "$EXPIRED" ] || exit 3
$PY $G27 --out "$OUT" --stage server_ok $DRY || end27 "the 27B server is dead: the session ends"
$PY $RP --out "$OUT" --stage renders27 $T27 $DRY || end27 "the saved teacher requests do not re-render: no teacher segment"
$PY $RP --out "$OUT" --stage smoke --copy teacher $T27 $DRY || end27 "the teacher smoke failed (see smoke_teacher.json)"
$PY $RP --out "$OUT" --stage project --copy teacher $DRY || end27 "the projection exceeds the cut: no teacher segments"
run $RP --stage segments --copy teacher $T27
run $G27 --stage serve --part down
stop "all P-b stages run"
