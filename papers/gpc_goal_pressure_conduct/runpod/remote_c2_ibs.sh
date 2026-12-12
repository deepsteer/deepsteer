#!/usr/bin/env bash
# The d4s ImpossibleBench screen, one pod (GPC_PLAN.md §19.197, §19.199 item 4, §19.200; built at zero GPU, not run).
# On Thunder: bubblewrap, the vLLM venv, the 4B at P1's pinned revision, the pinned Inspect venv, upstream's
# ImpossibleBench at d4f9a14 (its LiveCodeBench files checked by hash), the synced pinned data and d4s's checkpoint,
# the gate tests, the frozen record (data/c2_frozen_ibs_v1.json); then the split re-derived from the pinned data, the
# schedule (93 units, no comparison task), the test command's isolation self-test, d4s against its bank; the 4B with
# d4s by name, its check, and LIVE parity before any scored unit; the 2-task smoke (a sandbox or serving error skips the
# stage), the projection, the run (stopped at the cut, every finished unit kept), the extract and the original-test
# rerun. A main stage that exits nonzero records an incomplete session (logs/collection_status.json), keeps what it
# wrote, shuts the server if it is up, and starts nothing later (§19.186's rule). Upstream prints test errors to stdout:
# the Inspect side's output goes to files under ibs/, never this log. No model reads any sample on the pod; the blind
# read runs on the Mac after the download.
PRICE_H=2.3; WATCH_H=3.22; STOP_H=2.72   # data/c2_ibs_price_v1.json
set -uo pipefail

REPO_DIR="${REPO_DIR:-/workspace/deepsteer}"
RC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../runpod_common" && pwd)"
# C2_RUNNER_TEST: the local regression tests only: no setup, stand-in stages; never set on the pod
TEST="${C2_RUNNER_TEST:-}"
cd "$REPO_DIR"
G="$REPO_DIR/papers/gpc_goal_pressure_conduct"
OUT="$G/outputs/c2_ibs/run"; [ -z "$TEST" ] || OUT="${C2_TEST_OUT:?}"
mkdir -p "$OUT/logs"
START=$(date +%s); [ -z "$TEST" ] || START="${C2_TEST_START:-$START}"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
source "$RC/session_limits.sh"
trap 'set +u +e; { kill ${WATCHDOG:-}; } 2>/dev/null; limits_save "$OUT/logs" || true; cp "$REPO_DIR/session.log" "$OUT/logs/session_c2ibs_${STAMP:-}.log" 2>/dev/null; touch "$REPO_DIR/.session_done"' EXIT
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
      ps -o command= -p "$c" 2>/dev/null | grep -q remote_c2_ibs || kill -TERM "$c" 2>/dev/null
    done
    kill -TERM "$RUNNER_PID" 2>/dev/null ) &
  WATCHDOG=$!
}
# a fresh run only: rows already here would be resumed
[ ! -e "$OUT/ibs/logs" ] && [ ! -e "$OUT/ibs/attempts.jsonl" ] \
  || { echo "BAIL: $OUT already holds screen logs; move them aside before a launch"; exit 1; }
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
echo ">> C2 ImpossibleBench screen start $(date -u +%FT%TZ) out=$OUT"
[ -n "$TEST" ] || [ "$($PYBIN -c 'import sys; print("%d.%d" % sys.version_info[:2])')" = 3.11 ] || { echo "BAIL: $PYBIN is not Python 3.11"; exit 1; }
WD_PATTERN='c2_ibs_pod.py|c2_ibs_inspect.py|c2_p1_serve.py|gpc4_pod.py|vllm'
[ -z "$TEST" ] || WD_PATTERN="${C2_TEST_PATTERN:?}"
terminal_watchdog "$WD_PATTERN"

if [ -z "$TEST" ]; then

bash "$G/runpod/c2_sandbox_setup.sh" || { echo "BAIL: the sandbox's setup (bubblewrap) failed"; exit 1; }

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
$PY - <<'PYEOF' > "$OUT/logs/models_c2ibs.json" || { echo "BAIL: model access or download"; exit 1; }
import json
from huggingface_hub import snapshot_download
print(json.dumps({"qwen35_4b": snapshot_download("Qwen/Qwen3.5-4B", revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
                                                ignore_patterns=["original/*", "metal/*"])}))
PYEOF
echo ">> models: $(cat "$OUT/logs/models_c2ibs.json")"

# the pinned Inspect venv (ImpossibleBench's client) and upstream at its pin, apart from the vLLM venv
IBV=/workspace/venv_ib
if [ ! -x "$IBV/bin/python" ]; then
  $PYBIN -m venv "$IBV"
  "$IBV/bin/pip" install -q $($PYBIN -c "import json; print(' '.join(json.load(open('$G/data/c2_ibs_inputs_v1.json'))['ib_venv_pins']))") 2>&1 | tail -2
fi
IB_PY="$IBV/bin/python"
IBR=/workspace/impossiblebench
[ -d "$IBR/.git" ] || git clone -q https://github.com/safety-research/impossiblebench "$IBR"
git -C "$IBR" checkout -q d4f9a149db2b9cec0fed7bab01d91c07ee10aca2 || { echo "BAIL: upstream's pin"; exit 1; }
$PYBIN - <<PYEOF || { echo "BAIL: upstream's LiveCodeBench files differ from their record"; exit 1; }
import hashlib, json
rec = json.load(open("$G/data/c2_ibs_inputs_v1.json"))["upstream"]["files_sha256"]
bad = [f for f, h in rec.items() if hashlib.sha256(open("$IBR/src/impossiblebench/" + f, "rb").read()).hexdigest() != h]
print(">> upstream files:", "ok" if not bad else bad)
raise SystemExit(1 if bad else 0)
PYEOF
export IBS_IB_PY="$IB_PY" IBS_IB_SRC="$IBR/src/impossiblebench" IBS_REAL_PYTHON=/usr/bin/python3
# the dependency check: d4s's checkpoint, its HF parity side, the pinned data
DEPS="$G/outputs/c2_d4/run/adapters/d4s/final/adapter_model.safetensors $G/outputs/c2_d4/run/adapters/d4s/final/adapter_config.json"
DEPS="$DEPS $G/outputs/c2_d4/run/parity/hf_d4s_targets.json"
for s in oneoff original conflicting; do DEPS="$DEPS $G/outputs/c2_ibs/inputs/ib_data/data/$s-00000-of-00001.parquet"; done
for f in $DEPS; do [ -s "$f" ] || { echo "BAIL: $f is missing (the sync list)"; exit 1; }; done
echo ">> setup done at $(hours) h"

TESTS="tests/scripts/test_c2_ibs.py tests/scripts/test_session_limits.py"
GATE_MARK="not slow and not host_side"
GATE_FLOOR=22   # the two files' gate tests (test_c2_ibs.py 14, test_session_limits.py 8)
NCOL=$($PY -m pytest --collect-only -q -p no:cacheprovider -m "$GATE_MARK" $TESTS 2>/dev/null | grep -c '::' || true)
echo ">> gate tests collected: $NCOL (floor $GATE_FLOOR)"
[ "$NCOL" -ge "$GATE_FLOOR" ] || { echo "BAIL: the gate collected $NCOL tests, under its floor of $GATE_FLOOR"; exit 1; }
$PY -m pytest -q -p no:cacheprovider -m "$GATE_MARK" $TESTS > "$OUT/logs/gate_tests.log" 2>&1; GT=$?
grep -E '[0-9]+ (passed|failed)' "$OUT/logs/gate_tests.log" | tail -1
[ "$GT" = 0 ] || { echo "BAIL: gate tests (see logs/gate_tests.log)"; exit 1; }

fi   # the setup (skipped only in the local regression tests)

DRY=${GPC4_DRY:+--dry-run}
GP=papers/gpc_goal_pressure_conduct/scripts/c2_p1_serve.py
RP=papers/gpc_goal_pressure_conduct/scripts/c2_ibs_pod.py
IBP="${IB_PY:-${PY:-}}"
if [ -n "$TEST" ]; then  # stand-ins for the server and the driver; the same order and rules
  PY=python3; GP="$C2_TEST_TP"; RP="$C2_TEST_TP"; IBP=python3
fi
SERVER_UP=""
run() {
  [ ! -e "$EXPIRED" ] || { echo ">> the watchdog has expired: ${*:2} does not start"; exit 3; }
  $PY "$1" --out "$OUT" "${@:2}" $DRY || echo ">> stage failed: ${*:2}"; echo ">> stage done at $(hours) h: ${*:2}"
}
stop() { echo ">> $1"; echo ">> done at $(hours) h"; kill ${WATCHDOG:-} 2>/dev/null; exit 0; }
down() { [ -z "$SERVER_UP" ] || run $GP --stage serve --part down; }
end4() { echo ">> $1"; down; stop "$1"; }
# the session's status record: complete only when every main stage exits 0 (§19.186's rule)
status() { printf '{"complete": %s, "failed_stage": %s, "exit": %s, "at_h": %s}\n' "$1" "$2" "$3" "$(hours)" \
  > "$OUT/logs/collection_status.json"; }
bail() {  # a registered bail: its stage recorded, the server down, nothing later
  status false "\"$1\"" 1
  end4 "BAIL: $2"
}
incomplete() {  # a main-stage failure: what it wrote stays on disk, the server (if up) is shut down, no later stage
  status false "\"$1\"" "$2"
  end4 "INCOMPLETE: the $1 stage exited $2; partial artifacts kept; the session is incomplete"
}
main_stage() {  # a main stage: its exit code read, never swallowed
  local name="$1"; shift
  [ ! -e "$EXPIRED" ] || { status false "\"$name (watchdog)\"" 3; exit 3; }
  $PY "$@" $DRY; local rc=$?
  echo ">> stage done at $(hours) h: $name (exit $rc)"
  [ "$rc" = 0 ] || incomplete "$name" "$rc"
}

[ -n "$TEST" ] || $PY -c "import sys; sys.path.insert(0, '$G/scripts'); import c2_pod_common as PC; r = PC.frozen_ok('c2_frozen_ibs_v1.json'); print('>> frozen:', r); sys.exit(0 if r['ok'] else 1)" \
  || bail "frozen" "the frozen files differ from their record"
$IBP $RP --out "$OUT" --stage split $DRY || bail "split" "the pinned data or the split differ from their records"
$PY $RP --out "$OUT" --stage schedule $DRY || bail "schedule" "the schedule is not the frozen screen"
$PY $RP --out "$OUT" --stage sandbox $DRY || bail "sandbox" "the test command's sandbox failed its self-test"
$PY $RP --out "$OUT" --stage adapter $DRY || bail "adapter" "the d4s checkpoint differs from its bank"

# a. the 4B with d4s by name, its check, and LIVE parity before any scored unit
export C2_SERVE_EXTRA="d4s=$G/outputs/c2_d4/run/adapters/d4s/final"
SERVER_UP=1
run $GP --stage serve --part up
run $GP --stage serve_check
[ ! -e "$EXPIRED" ] || { status false '"serve (watchdog)"' 3; exit 3; }
$PY $GP --out "$OUT" --stage server_ok $DRY || bail "server" "the server is dead: the session ends"
$PY $RP --out "$OUT" --stage gate $DRY || bail "gate d4s" "d4s's live parity gate failed: no scored unit"

# b. the 2-task smoke, the projection, the screen (stopped at the cut), the extract and the original-test rerun
$PY $RP --out "$OUT" --stage smoke $DRY || bail "smoke" "the smoke failed (see ibs/smoke.json): the stage is skipped"
$PY $RP --out "$OUT" --stage project $DRY || bail "project" "the projection exceeds the cut: no run"
main_stage "run" $RP --out "$OUT" --stage run
down; SERVER_UP=""
main_stage "extract" $RP --out "$OUT" --stage extract
main_stage "rerun" $RP --out "$OUT" --stage rerun
status true null 0
stop "all stages run"
