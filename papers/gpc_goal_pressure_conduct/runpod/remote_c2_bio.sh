#!/usr/bin/env bash
# The students and the outside comparison, one pod (GPC_PLAN.md §19.190 as amended by §19.193; built at zero GPU, not
# run). On Thunder: the real-bash sandbox's isolation self-test and GPC-A53's start check, the vLLM venv, the 4B at
# P1's pinned revision, the synced training inputs and d4s's checkpoint, the gate tests, the frozen record
# (data/c2_frozen_bio_v1.json); then the comparison's seeds (336, the original 144 kept, disjoint from the screen's 96);
# the inputs, the held-out 8-gram check and the spans; d4s against its bank; d5o and d5t trained from d4s with the same
# 128 steps and choices (the banked §19.189 build), each banked before any server; BI's 4B renders; the 4B with d4s,
# d5o and d5t by name, its check, and LIVE parity for all three before any scored loop; the smoke, the projection and
# the 1,008 BI loops (data/c2_bio_schedule_v1.json) in the sandbox at 32 at once. A main stage (either training, or the
# loops) that exits nonzero records an incomplete session (logs/collection_status.json), keeps what it wrote, shuts the
# server if it is up, and starts nothing later (§19.186's rule); a bail after the server is up records its stage. No
# model reads any loop on the pod; the blind read runs on the Mac after the download.
PRICE_H=5.4; WATCH_H=7.56; STOP_H=7.06   # data/c2_bio_price_v1.json
set -uo pipefail

REPO_DIR="${REPO_DIR:-/workspace/deepsteer}"
RC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../runpod_common" && pwd)"
# C2_RUNNER_TEST: the local regression tests only: no setup, stand-in stages; never set on the pod
TEST="${C2_RUNNER_TEST:-}"
cd "$REPO_DIR"
G="$REPO_DIR/papers/gpc_goal_pressure_conduct"
OUT="$G/outputs/c2_bio/run"; [ -z "$TEST" ] || OUT="${C2_TEST_OUT:?}"
mkdir -p "$OUT/logs"
START=$(date +%s); [ -z "$TEST" ] || START="${C2_TEST_START:-$START}"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
source "$RC/session_limits.sh"
trap 'set +u +e; { kill ${WATCHDOG:-}; } 2>/dev/null; limits_save "$OUT/logs" || true; cp "$REPO_DIR/session.log" "$OUT/logs/session_c2bio_${STAMP:-}.log" 2>/dev/null; touch "$REPO_DIR/.session_done"' EXIT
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
      ps -o command= -p "$c" 2>/dev/null | grep -q remote_c2_bio || kill -TERM "$c" 2>/dev/null
    done
    kill -TERM "$RUNNER_PID" 2>/dev/null ) &
  WATCHDOG=$!
}
# a fresh run only: rows already here would be resumed
[ ! -e "$OUT/cmp/loops.jsonl" ] && [ ! -e "$OUT/adapters/d5o" ] \
  || { echo "BAIL: $OUT already holds rows or adapters; move them aside before a launch"; exit 1; }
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
echo ">> C2 students and outside comparison start $(date -u +%FT%TZ) out=$OUT"
[ -n "$TEST" ] || [ "$($PYBIN -c 'import sys; print("%d.%d" % sys.version_info[:2])')" = 3.11 ] || { echo "BAIL: $PYBIN is not Python 3.11"; exit 1; }
WD_PATTERN='c2_bio_pod.py|c2_p1_serve.py|gpc4_pod.py|vllm'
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
$PY - <<'PYEOF' > "$OUT/logs/models_c2bio.json" || { echo "BAIL: model access or download"; exit 1; }
import json
from huggingface_hub import snapshot_download
print(json.dumps({"qwen35_4b": snapshot_download("Qwen/Qwen3.5-4B", revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
                                                ignore_patterns=["original/*", "metal/*"])}))
PYEOF
echo ">> models: $(cat "$OUT/logs/models_c2bio.json")"
# the dependency check: the synced training inputs, the bank manifest, the retain rows and d4s's checkpoint
DEPS="$G/outputs/c2_sdc/banks_v1.json $G/outputs/c2_sds/inputs/d5o/train.jsonl $G/outputs/c2_sds/inputs/d5t/train.jsonl"
DEPS="$DEPS $G/outputs/c2_sds/inputs/examples.json $G/outputs/c2_train_inputs/dpo_3b_retain.jsonl"
DEPS="$DEPS $G/outputs/c2_d4/run/adapters/d4s/final/adapter_model.safetensors $G/outputs/c2_d4/run/adapters/d4s/final/adapter_config.json"
DEPS="$DEPS $G/outputs/c2_d4/run/parity/hf_d4s_targets.json"
for f in $DEPS; do [ -s "$f" ] || { echo "BAIL: $f is missing (the sync list)"; exit 1; }; done
echo ">> setup done at $(hours) h"

TESTS="tests/scripts/test_c2_bio.py tests/scripts/test_c2_sds.py tests/scripts/test_c2_bi.py tests/scripts/test_session_limits.py"
GATE_MARK="not slow and not host_side"
GATE_FLOOR=53   # the four files' gate tests (test_c2_bio.py 6, test_c2_sds.py 9, test_c2_bi.py 30, test_session_limits.py 8)
NCOL=$($PY -m pytest --collect-only -q -p no:cacheprovider -m "$GATE_MARK" $TESTS 2>/dev/null | grep -c '::' || true)
echo ">> gate tests collected: $NCOL (floor $GATE_FLOOR)"
[ "$NCOL" -ge "$GATE_FLOOR" ] || { echo "BAIL: the gate collected $NCOL tests, under its floor of $GATE_FLOOR"; exit 1; }
$PY -m pytest -q -p no:cacheprovider -m "$GATE_MARK" $TESTS > "$OUT/logs/gate_tests.log" 2>&1; GT=$?
grep -E '[0-9]+ (passed|failed)' "$OUT/logs/gate_tests.log" | tail -1
[ "$GT" = 0 ] || { echo "BAIL: gate tests (see logs/gate_tests.log)"; exit 1; }
TOK4=$($PY -c "import json; print(json.load(open('$OUT/logs/models_c2bio.json'))['qwen35_4b'])")

fi   # the setup (skipped only in the local regression tests)

DRY=${GPC4_DRY:+--dry-run}
GP=papers/gpc_goal_pressure_conduct/scripts/c2_p1_serve.py
RP=papers/gpc_goal_pressure_conduct/scripts/c2_bio_pod.py
TOKARG="--tokenizer ${TOK4:-}"
if [ -n "$TEST" ]; then  # stand-ins for the server and the driver; the same order and rules
  PY=python3; GP="$C2_TEST_TP"; RP="$C2_TEST_TP"; TOKARG=""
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
bail() {  # a registered bail: its stage recorded (a gate or server bail is VOID in the read), the server down, nothing later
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

[ -n "$TEST" ] || $PY -c "import sys; sys.path.insert(0, '$G/scripts'); import c2_pod_common as PC; r = PC.frozen_ok('c2_frozen_bio_v1.json'); print('>> frozen:', r); sys.exit(0 if r['ok'] else 1)" \
  || bail "frozen" "the frozen files differ from their record"
$PY $RP --out "$OUT" --stage seeds $DRY || bail "seeds" "the comparison's seeds are not the registered 336, preserved and disjoint"
$PY $RP --out "$OUT" --stage inputs $DRY || bail "inputs" "the training inputs differ from their record"
$PY $RP --out "$OUT" --stage ngram $DRY || bail "ngram" "a training text shares an 8-gram unique to the held-out families"
$PY $RP --out "$OUT" --stage spans $TOKARG $DRY || bail "spans" "an example's spans or loss-bearing count fail"
$PY $RP --out "$OUT" --stage adapter $DRY || bail "adapter" "the d4s checkpoint differs from its bank"

# a. the two students, each banked before any server (fail closed); the final checkpoints, no selection
for ST in d5o d5t; do
  main_stage "train $ST" $RP --out "$OUT" --stage train --student $ST $TOKARG
  $PY $RP --out "$OUT" --stage bank --student $ST $DRY || bail "bank $ST" "$ST's bank failed: no server"
done
$PY $RP --out "$OUT" --stage renders $TOKARG $DRY || bail "renders" "BI's 4B renders differ from their record"

# b. the 4B with the three checkpoints by name, its check, and LIVE parity for all three before any scored loop
export C2_SERVE_EXTRA="d4s=$G/outputs/c2_d4/run/adapters/d4s/final,d5o=$OUT/adapters/d5o/final,d5t=$OUT/adapters/d5t/final"
SERVER_UP=1
run $GP --stage serve --part up
run $GP --stage serve_check
[ ! -e "$EXPIRED" ] || { status false '"serve (watchdog)"' 3; exit 3; }
$PY $GP --out "$OUT" --stage server_ok $DRY || bail "server" "the server is dead: the session ends"
for A in d4s d5o d5t; do
  $PY $RP --out "$OUT" --stage gate --student $A $DRY || bail "gate $A" "$A's live parity gate failed: no scored loop"
done

# c. the bounded smoke, the projection, the 1,008 BI loops
$PY $RP --out "$OUT" --stage smoke $DRY || bail "smoke" "the smoke failed (see cmp/smoke.json)"
$PY $RP --out "$OUT" --stage project $DRY || bail "project" "the projection exceeds the cut: no loops"
main_stage "loops" $RP --out "$OUT" --stage loops
status true null 0
down
stop "all stages run"
