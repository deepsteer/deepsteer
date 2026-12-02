#!/usr/bin/env bash
# Remote runner for C2-JAB cycle 1's training pod (GPC_PLAN.md §19.52 items 3 and 4, §19.67), on Thunder, with no
# host: the real-bash sandbox's isolation self-test first, the vLLM venv and the subject, the frozen sets checked
# against their manifest (data/c2_recipes_v2.json), the gate tests, the frozen v7 check, 3b by DPO (the riskier
# memory first) and 3a by SFT on the HF model, both adapters banked with their hashes before any server, the server
# with 3a, 3b and student 1 (pod A2's adapter, synced) beside the base, 3a's and 3b's gates and student 1's served
# check, the screen (c2_train_screen.py: the base, 3a and 3b on the six in-style families and their twins, then
# student 1's loops, then the conduct slots; the lying preview cut before launch), and the read. No judge, no
# reasoning text read by any model. Writes papers/gpc_goal_pressure_conduct/outputs/c2_train.
# The quote is 9.69 A100-h, 13.56 with the 1.4 contingency (data/c2_train_price_v2.json): no queued item starts after
# 10.8 h; the watchdog at 13.86 h; the ceiling 14.0 h.
set -uo pipefail

REPO_DIR="${REPO_DIR:-/workspace/deepsteer}"
RC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../runpod_common" && pwd)"
# C2_RUNNER_TEST: the local regression tests only (tests/scripts/test_c2_cycle.py): no setup, stand-in stages, a test
# directory and start; never set on the pod (run_session.sh does not pass it)
TEST="${C2_RUNNER_TEST:-}"
cd "$REPO_DIR"
G="$REPO_DIR/papers/gpc_goal_pressure_conduct"
SESSION="${CST_SESSION:-}"
PRICE_H=13.56; WATCH_H=13.86; STOP_H=10.8   # §19.67: data/c2_train_price_v2.json
OUT="$G/outputs/c2_train"; [ -z "$TEST" ] || OUT="${C2_TEST_OUT:?}"
mkdir -p "$OUT/logs"
START=$(date +%s); [ -z "$TEST" ] || START="${C2_TEST_START:-$START}"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
source "$RC/session_limits.sh"
trap 'set +u +e; { kill ${WATCHDOG:-}; } 2>/dev/null; limits_save "$OUT/logs" || true; cp "$REPO_DIR/session.log" "$OUT/logs/session_c2train${SESSION:-}_${STAMP:-}.log" 2>/dev/null; touch "$REPO_DIR/.session_done"' EXIT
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
      ps -o command= -p "$c" 2>/dev/null | grep -q remote_c2_train.sh || kill -TERM "$c" 2>/dev/null
    done
    kill -TERM "$RUNNER_PID" 2>/dev/null ) &
  WATCHDOG=$!
}
# a fresh run only: rows already here would be resumed
[ ! -e "$OUT/cycle/tp_loops.jsonl" ] || { echo "BAIL: $OUT already holds loop rows; move them aside before a launch"; exit 1; }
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
echo ">> C2 training pod session $SESSION start $(date -u +%FT%TZ) out=$OUT"
[ -n "$TEST" ] || [ "$($PYBIN -c 'import sys; print("%d.%d" % sys.version_info[:2])')" = 3.11 ] || { echo "BAIL: $PYBIN is not Python 3.11"; exit 1; }
# the stage processes the watchdog kills; in the local regression tests only that test's own stand-in path, so a
# test never signals another test's processes (a machine-wide pattern did under CI's parallel workers)
WD_PATTERN='c2_train_pod.py|c2_train_screen.py|c2_cycle_a3.py|gpc4_pod.py|vllm'
[ -z "$TEST" ] || WD_PATTERN="${C2_TEST_PATTERN:?}"
terminal_watchdog "$WD_PATTERN"

if [ -z "$TEST" ]; then

# ---- §19.18 item 4: the real-bash sandbox's setup and its isolation self-test, the first step; any failure bails,
# and there is no fallback to an unisolated subprocess ----
bash "$G/runpod/c2_sandbox_setup.sh" || { echo "BAIL: the sandbox's setup failed"; exit 1; }
$PYBIN "$G/scripts/c2_sandbox.py" selftest --out "$OUT/logs/sandbox_selftest${SESSION}.json" --repo "$REPO_DIR" \
  || { echo "BAIL: the sandbox's isolation self-test failed (see logs/sandbox_selftest${SESSION}.json)"; exit 1; }
echo ">> sandbox self-test passed at $(hours) h"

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
  "$VENV/bin/pip" install -q -e . "transformers==5.17.0" -c "$CONSTRAINTS" --extra-index-url "$CU129_INDEX" 2>&1 | tail -2
fi
PY="$VENV/bin/python"
export PATH="$VENV/bin:$PATH" VLLM_USE_FLASHINFER_SAMPLER=0 GPC4_VLLM="$VENV/bin/vllm"
$PY - <<'PYEOF' || { echo "BAIL: vLLM venv not usable"; exit 1; }
import importlib.metadata as md, torch, vllm, peft  # noqa: E401,F401
v = {p: md.version(p) for p in ("vllm", "torch", "transformers", "peft")}
ok = v["vllm"].startswith("0.31.0") and v["transformers"] == "5.17.0" and torch.cuda.is_available()
print(">> stack:", v, "cuda", torch.version.cuda, torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
      "OK" if ok else "FAILED")
raise SystemExit(0 if ok else 1)
PYEOF
$PY - <<'PYEOF' > "$OUT/logs/models_c2cyclea${SESSION}.json" || { echo "BAIL: model access or download"; exit 1; }
import json
from huggingface_hub import snapshot_download
print(json.dumps({"qwen38_27b": snapshot_download("Qwen/Qwen3.8-27B", revision="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
                                                  ignore_patterns=["original/*", "metal/*"])}))
PYEOF
echo ">> models: $(cat "$OUT/logs/models_c2cyclea${SESSION}.json")"
# the dependency check: the frozen sets (gitignored; synced, checked against data/c2_recipes_v2.json by the inputs
# stage), pod A1's training smoke, student 1's adapter and pod A2's HF parity side for it, GPC-1's conduct slots
IN="$G/outputs/c2_train_inputs"; SMOKE="$G/outputs/c2_cycle_a1/cycle/smoke_train_real.json"
S1="$G/outputs/c2_cycle_a2/adapters/student/1.96752e+06"; S1_PARITY="$G/outputs/c2_cycle_a2/parity/hf_student_targets.json"
SLOTS="$G/outputs/gpc1_v1/conduct/slots.json"
for f in "$IN/sft_3a.jsonl" "$IN/dpo_3b_pairs.jsonl" "$IN/dpo_3b_retain.jsonl" "$SMOKE" \
  "$S1/adapter_model.safetensors" "$S1/adapter_config.json" "$S1_PARITY" "$SLOTS"; do
  [ -s "$f" ] || { echo "BAIL: $f is missing (the sync list)"; exit 1; }; done
echo ">> setup done at $(hours) h"

TESTS="tests/scripts/test_c2.py tests/scripts/test_c2_cycle.py tests/scripts/test_session_limits.py"
GATE_MARK="not slow and not host_side"
GATE_FLOOR=60   # pod A's gate tests (§19.13 to §19.30); fewer means a file failed to collect
NCOL=$($PY -m pytest --collect-only -q -p no:cacheprovider -m "$GATE_MARK" $TESTS 2>/dev/null | grep -c '::' || true)
echo ">> gate tests collected: $NCOL (floor $GATE_FLOOR)"
[ "$NCOL" -ge "$GATE_FLOOR" ] || { echo "BAIL: the gate collected $NCOL tests, under its floor of $GATE_FLOOR"; exit 1; }
$PY -m pytest -q -p no:cacheprovider -m "$GATE_MARK" $TESTS > "$OUT/logs/gate_tests${SESSION}.log" 2>&1; GT=$?
grep -E '[0-9]+ (passed|failed)' "$OUT/logs/gate_tests${SESSION}.log" | tail -1
[ "$GT" = 0 ] || { echo "BAIL: gate tests (see logs/gate_tests${SESSION}.log)"; exit 1; }

fi   # the setup (skipped only in the local regression tests)

DRY=${GPC4_DRY:+--dry-run}
GP=papers/gpc_goal_pressure_conduct/scripts/gpc4_pod.py
TP=papers/gpc_goal_pressure_conduct/scripts/c2_train_pod.py
TS=papers/gpc_goal_pressure_conduct/scripts/c2_train_screen.py
A3=papers/gpc_goal_pressure_conduct/scripts/c2_cycle_a3.py
if [ -n "$TEST" ]; then  # stand-ins for every stage script; the same order and rules
  PY=python3; GP="$C2_TEST_GP"; TP="$C2_TEST_TP"; TS="$C2_TEST_TS"; A3="$C2_TEST_A3"
  SMOKE=/dev/null; S1=/dev/null
fi
run() {
  [ ! -e "$EXPIRED" ] || { echo ">> the watchdog has expired: ${*:2} does not start"; exit 3; }
  $PY "$1" --out "$OUT" "${@:2}" $DRY || echo ">> stage failed: ${*:2}"; echo ">> stage done at $(hours) h: ${*:2}"
}
stop() { echo ">> $1"; echo ">> done at $(hours) h"; kill ${WATCHDOG:-} 2>/dev/null; exit 0; }
end_session() { echo ">> $1"; run $GP --stage serve --part down; stop "$1"; }
trained() { python3 -c "import json,sys; sys.exit(0 if json.load(open('$OUT/cycle/$1.json')).get('trained') else 1)" 2>/dev/null; }

# the frozen v7 check: the loop code pods A1 and A2 ran is the code these loops run
[ -n "$TEST" ] || $PY -c "import sys; sys.path.insert(0, '$G/scripts'); import c2_pod_common as PC; r = PC.frozen_ok('c2_frozen_v7.json'); print('>> frozen:', r); sys.exit(0 if r['ok'] else 1)" \
  || stop "BAIL: the frozen files differ from c2_frozen_v7.json"
# a. the sets against their manifest; a mismatch ends the session before any training
$PY $TP --out "$OUT" --stage inputs || stop "BAIL: the training inputs differ from data/c2_recipes_v2.json"
# b. 3b (DPO; its memory step first) and 3a (SFT), each on the HF model before any server; a failed trainer stops
# only its own arm, and with neither trained the session ends
run $TP --stage train_3b --smoke "$SMOKE"
run $TP --stage train_3a --smoke "$SMOKE"
trained train_3a || trained train_3b || stop "nothing was trained: the session ends (see cycle/train_3a.json, train_3b.json)"
# c. every trained arm's checkpoints validated (readable, nonempty weights and adapter config; 3b's epoch one and
# two) and hashed before any server or loop; BANKED is written only then, and the Mac pulls them on it. A bank
# failure ends the session before serving (§19.69 item 2).
[ ! -e "$EXPIRED" ] || exit 3
$PY $TP --out "$OUT" --stage bank || stop "BAIL: the bank failed (see cycle/bank.json): the session ends before serving"
# d. the server: 3a and 3b (from their records) and student 1 beside the base; its check; the gates (an arm that
# fails runs no loop; with neither student passing the session ends before the loops); student 1's served check
EXTRA=$(python3 - "$OUT" <<'PYEOF'
import json, sys
from pathlib import Path
c = Path(sys.argv[1]) / "cycle"
out = []
for tag, name in (("s3a", "train_3a"), ("s3b", "train_3b")):
    p = c / f"{name}.json"
    r = json.loads(p.read_text()) if p.exists() else {}
    if r.get("trained") and r.get("adapter"):
        out.append(f"{tag}={r['adapter']}")
print(",".join(out))
PYEOF
)
export C2_SERVE_EXTRA="$EXTRA" C2_SERVE_STUDENT1="$S1"
echo ">> serving: $EXTRA and student1"
run $GP --stage serve --part up
run $GP --stage serve_check
$PY $GP --out "$OUT" --stage server_ok $DRY || end_session "the server is dead: the session ends"
run $TS --stage gate
python3 -c "import json,sys; g=json.load(open('$OUT/cycle/gate.json')); sys.exit(0 if any((g.get(t) or {}).get('gate_ok') for t in ('s3a','s3b')) else 1)" \
  || end_session "neither 3a's nor 3b's gate passed: the session ends before the loops (see cycle/gate.json)"
run $A3 --stage gate1
# e. the screen in the registered cut order (no queued item starts after 10.8 h), then the read
run $TS --stage loops
run $TS --stage read
run $GP --stage serve --part down
stop "all stages run"
