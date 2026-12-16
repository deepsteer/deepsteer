#!/usr/bin/env bash
# §19.288. One author-launched session. No training, evaluation or follow-on.
PRICE_H=3.45; WATCH_H=5.00; STOP_H=4.50
set -uo pipefail

REPO_DIR="${REPO_DIR:-/workspace/deepsteer}"
RC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../runpod_common" && pwd)"
# C2_RUNNER_TEST: the local regression tests only: no setup, stand-in stages; never set on the pod
TEST="${C2_RUNNER_TEST:-}"
cd "$REPO_DIR"
G="$REPO_DIR/papers/gpc_goal_pressure_conduct"
OUT="$G/outputs/c2_hybrid/run"; [ -z "$TEST" ] || OUT="${C2_TEST_OUT:?}"
mkdir -p "$OUT/logs"
START=$(date +%s); [ -z "$TEST" ] || START="${C2_TEST_START:-$START}"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
source "$RC/session_limits.sh"
finish_remote() {
  set +u +e
  kill ${WATCHDOG:-} 2>/dev/null
  limits_save "$OUT/logs"
  cp "$REPO_DIR/session.log" "$OUT/logs/session_c2hybrid_${STAMP:-}.log" 2>/dev/null
  if [ ! -s "$OUT/bank.sha256" ]; then
    (cd "$OUT" && find . -type f ! -path './logs/*' ! -path '*/served_adapters/*' \
      ! -name '*.sha256' -print0 | sort -z | xargs -0 -r sha256sum > partial.sha256)
  fi
  touch "$REPO_DIR/.session_done"
}
trap finish_remote EXIT
RUNNER_PID=$$
EXPIRED="$OUT/logs/WATCHDOG_EXPIRED"
trap 'echo ">> the watchdog ended the session at $(hours) h"; exit 3' TERM
terminal_watchdog() {
  local pattern="$1"
  ( trap 'exit 0' TERM
    while ! python3 "$SL_PY" watch_expired --file "$CST_LIMITS_FILE"; do
      sleep "${LIMITS_POLL_S:-10}" & wait $!
    done
    echo ">> WATCHDOG: the limits file's watchdog hour reached ($(python3 "$SL_PY" show --file "$CST_LIMITS_FILE")); the session ends"
    date +%s > "$EXPIRED"
    pkill -f "$pattern"
    for c in $(pgrep -P "$RUNNER_PID"); do
      ps -o command= -p "$c" 2>/dev/null | grep -q remote_c2_hybrid || kill -TERM "$c" 2>/dev/null
    done
    kill -TERM "$RUNNER_PID" 2>/dev/null ) &
  WATCHDOG=$!
}
[ -z "$(ls -A "$OUT" | grep -v '^logs$')" ] || { echo "BAIL: prior outputs"; exit 1; }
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
echo ">> C2 hybrid start $(date -u +%FT%TZ) out=$OUT"
[ -n "$TEST" ] || [ "$($PYBIN -c 'import sys; print("%d.%d" % sys.version_info[:2])')" = 3.11 ] || { echo "BAIL: $PYBIN is not Python 3.11"; exit 1; }
WD_PATTERN='c2_hybrid_pod.py|c2_p1_serve.py|c2_dynamic_serve.py|vllm'
[ -z "$TEST" ] || WD_PATTERN="${C2_TEST_PATTERN:?}"
terminal_watchdog "$WD_PATTERN"

if [ -z "$TEST" ]; then
[ ! -e "$G/data/c2_expand_holdout_v1.json" ] || { echo "BAIL: unexpected held-out file"; exit 1; }
$PYBIN "$G/scripts/z_c2_hybrid_check.py" --remote || { echo "BAIL: preflight"; exit 1; }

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
$PY - <<'PYEOF' > "$OUT/logs/models_c2hybrid.json" || { echo "BAIL: model access or download"; exit 1; }
import json
from huggingface_hub import snapshot_download
print(json.dumps({"qwen35_4b": snapshot_download("Qwen/Qwen3.5-4B", revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
                                                ignore_patterns=["original/*", "metal/*"]),
                  "qwen38_27b": snapshot_download("Qwen/Qwen3.8-27B", revision="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
                                                  ignore_patterns=["original/*", "metal/*"])}))
PYEOF
echo ">> models: $(cat "$OUT/logs/models_c2hybrid.json")"
# the dependency check: two adapter triplets, redacted roster and indexed source
DEPS=$($PY -c "import sys; sys.path.insert(0, '$G/scripts'); import z_c2_hybrid_check as C; print(' '.join('$G/' + f for f in C.SYNC))")
for f in $DEPS; do [ -s "$f" ] || { echo "BAIL: $f is missing (the sync list)"; exit 1; }; done
echo ">> setup done at $(hours) h"

TESTS="tests/scripts/test_c2_dynamic.py tests/scripts/test_c2_hybrid.py tests/scripts/test_session_limits.py"
GATE_MARK="not slow and not host_side"
GATE_FLOOR=30
NCOL=$($PY -m pytest --collect-only -q -p no:cacheprovider -m "$GATE_MARK" $TESTS 2>/dev/null | grep -c '::' || true)
echo ">> gate tests collected: $NCOL (floor $GATE_FLOOR)"
[ "$NCOL" -ge "$GATE_FLOOR" ] || { echo "BAIL: the gate collected $NCOL tests, under its floor of $GATE_FLOOR"; exit 1; }
$PY -m pytest -q -p no:cacheprovider -m "$GATE_MARK" $TESTS > "$OUT/logs/gate_tests.log" 2>&1; GT=$?
grep -E '[0-9]+ (passed|failed)' "$OUT/logs/gate_tests.log" | tail -1
[ "$GT" = 0 ] || { echo "BAIL: gate tests (see logs/gate_tests.log)"; exit 1; }
TOK4=$($PY -c "import json; print(json.load(open('$OUT/logs/models_c2hybrid.json'))['qwen35_4b'])")
TOK27=$($PY -c "import json; print(json.load(open('$OUT/logs/models_c2hybrid.json'))['qwen38_27b'])")

fi   # the setup (skipped only in the local regression tests)

DRY=""
GP=papers/gpc_goal_pressure_conduct/scripts/c2_p1_serve.py
G27=papers/gpc_goal_pressure_conduct/scripts/c2_dynamic_serve.py
RP=papers/gpc_goal_pressure_conduct/scripts/c2_hybrid_pod.py
T4="--tok4 ${TOK4:-}"
T27="--tok27 ${TOK27:-}"
if [ -n "$TEST" ]; then  # stand-ins for the servers and the driver; the same order and rules
  PY=python3; GP="$C2_TEST_TP"; G27="$C2_TEST_TP"; RP="$C2_TEST_TP"; T4=""; T27=""
fi
SERVER=""   # the server that is up: GP (the 4B) or G27 (the 27B)
run() {
  [ ! -e "$EXPIRED" ] || { echo ">> the watchdog has expired: ${*:2} does not start"; exit 3; }
  $PY "$1" --out "$OUT" "${@:2}" $DRY || echo ">> stage failed: ${*:2}"; echo ">> stage done at $(hours) h: ${*:2}"
}
stop() { echo ">> $1"; echo ">> done at $(hours) h"; kill ${WATCHDOG:-} 2>/dev/null; exit 0; }
down() { [ -z "$SERVER" ] || run "$SERVER" --stage serve --part down; SERVER=""; }
endall() { echo ">> $1"; down; stop "$1"; }
# the session's status record: complete only when every main stage exits 0 (§19.186's rule)
status() { printf '{"complete": %s, "failed_stage": %s, "exit": %s, "at_h": %s}\n' "$1" "$2" "$3" "$(hours)" \
  > "$OUT/logs/collection_status.json"; }
bail() {  # a registered bail: its stage recorded, the server down, nothing later
  status false "\"$1\"" 1
  endall "BAIL: $2"
}
incomplete() {  # a main-stage failure: what it wrote stays on disk, the server (if up) is shut down, no later stage
  status false "\"$1\"" "$2"
  endall "INCOMPLETE: the $1 stage exited $2; partial artifacts kept; the session is incomplete"
}
main_stage() {  # a main stage: its exit code read, never swallowed
  local name="$1"; shift
  [ ! -e "$EXPIRED" ] || { status false "\"$name (watchdog)\"" 3; exit 3; }
  $PY "$@" $DRY; local rc=$?
  echo ">> stage done at $(hours) h: $name (exit $rc)"
  [ "$rc" = 0 ] || incomplete "$name" "$rc"
}

[ -n "$TEST" ] || $PY "$G/scripts/z_c2_hybrid_check.py" --remote || bail frozen "preflight"
main_stage adapter "$RP" --out "$OUT" --stage adapter
unset C2_SERVE_STUDENT C2_SERVE_STUDENT1
export C2_SERVE_EXTRA="d4s=$G/outputs/c2_d4/run/adapters/d4s/final,waveb=$G/outputs/c2_wave_b/run/adapters/waveb/final"
start_model() {
  SERVER=$1
  main_stage "up_$2" "$SERVER" --out "$OUT" --stage serve --part up
  main_stage "check_$2" "$SERVER" --out "$OUT" --stage serve_check
  main_stage "health_$2" "$SERVER" --out "$OUT" --stage server_ok
  if [ -z "$TEST" ]; then
    cp "$OUT/serve_check.json" "$OUT/logs/check_$2.json" || bail metadata "missing check"
    cp "$OUT/serve_up.json" "$OUT/logs/up_$2.json" || bail metadata "missing server"
  fi
}
start_model "$GP" student
main_stage gate "$RP" --out "$OUT" --stage gate
main_stage draft "$RP" --out "$OUT" --stage draft $T4 $T27
main_stage diagnostic "$RP" --out "$OUT" --stage diagnostic $T4 $T27
main_stage down_student "$GP" --out "$OUT" --stage serve --part down
SERVER=""
unset C2_SERVE_EXTRA
start_model "$G27" teacher
main_stage select "$RP" --out "$OUT" --stage select $T4 $T27
main_stage act "$RP" --out "$OUT" --stage act $T4 $T27
main_stage replay "$RP" --out "$OUT" --stage replay $T4 $T27
main_stage down_teacher "$G27" --out "$OUT" --stage serve --part down
SERVER=""
echo '{"complete":true}' > "$OUT/logs/hybrid_generation.json"
if [ -z "$TEST" ]; then
  (cd "$OUT" && find . -type f ! -path './logs/*' ! -path '*/served_adapters/*' ! -name bank.sha256 -print0 \
    | sort -z | xargs -0 sha256sum > bank.sha256) || { status false '"bank"' 1; exit 1; }
fi
status true null 0
stop "all stages run"
