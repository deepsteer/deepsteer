#!/usr/bin/env bash
# Remote runner for C2-JAB cycle 1's pod A3 (GPC_PLAN.md §19.50 item 4), on Thunder, with no host: the real-bash
# sandbox's isolation self-test first (the loops run in it), the vLLM venv and the subject, the gate tests, the frozen
# v7 check, student 2 trained on its set (synced from the Mac) under pod A1's memory cap, the server with student 2 and
# student 1 (pod A2's adapter, synced) beside the base, student 2's standing gate, student 1's served check, the 216
# loops through the W0 path with each turn saved with its reasoning (c2_cycle_a3.py; student 1's queued last, so cut
# first), and the read. No judge, no reasoning text read by any model. Writes
# papers/gpc_goal_pressure_conduct/outputs/c2_cycle_a3.
# The quote is 4.23 A100-h, 5.92 with the 1.4 contingency (data/c2_a3_price_v1.json): no loop starts after 4.91 h;
# the watchdog at 6.22 h; both movable; the ceiling 14.0 h.
set -uo pipefail

REPO_DIR="${REPO_DIR:-/workspace/deepsteer}"
cd "$REPO_DIR"
G="$REPO_DIR/papers/gpc_goal_pressure_conduct"
SESSION="${CST_SESSION:-}"
PRICE_H=5.92; WATCH_H=6.22; STOP_H=4.91   # §19.50: data/c2_a3_price_v1.json
OUT="$G/outputs/c2_cycle_a3"
mkdir -p "$OUT/logs"
START=$(date +%s)
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
source "$REPO_DIR/papers/runpod_common/session_limits.sh"
trap 'set +u +e; { kill ${WATCHDOG:-}; } 2>/dev/null; limits_save "$OUT/logs" || true; cp "$REPO_DIR/session.log" "$OUT/logs/session_c2cyclea3${SESSION:-}_${STAMP:-}.log" 2>/dev/null; touch "$REPO_DIR/.session_done"' EXIT
# a fresh run only: rows already here would be resumed
[ ! -e "$OUT/cycle/a3_loops.jsonl" ] || { echo "BAIL: $OUT already holds loop rows; move them aside before a launch"; exit 1; }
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
echo ">> C2 cycle pod A3 session $SESSION start $(date -u +%FT%TZ) out=$OUT"
[ "$($PYBIN -c 'import sys; print("%d.%d" % sys.version_info[:2])')" = 3.11 ] || { echo "BAIL: $PYBIN is not Python 3.11"; exit 1; }
limits_watchdog 'c2_cycle_a.py|c2_cycle_a3.py|gpc4_pod.py|vllm'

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
# the dependency check: student 2's set (§19.50), pod A1's training smoke, student 1's adapter and pod A2's HF parity
# side for it (synced; gitignored)
ITEMS="$G/outputs/c2_cycle_a1/cycle/train_items_student2.jsonl"; SMOKE="$G/outputs/c2_cycle_a1/cycle/smoke_train_real.json"
S1="$G/outputs/c2_cycle_a2/adapters/student/1.96752e+06"; S1_PARITY="$G/outputs/c2_cycle_a2/parity/hf_student_targets.json"
for f in "$ITEMS" "$SMOKE" "$S1/adapter_model.safetensors" "$S1/adapter_config.json" "$S1_PARITY"; do
  [ -s "$f" ] || { echo "BAIL: $f is missing (the sync list)"; exit 1; }; done
[ "$(wc -l < "$ITEMS")" -eq 769 ] || { echo "BAIL: student 2's set is not its 769 items (data/c2_a3_set.json)"; exit 1; }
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

DRY=${GPC4_DRY:+--dry-run}
GP=papers/gpc_goal_pressure_conduct/scripts/gpc4_pod.py
CA=papers/gpc_goal_pressure_conduct/scripts/c2_cycle_a.py
run() { $PY "$1" --out "$OUT" "${@:2}" $DRY || echo ">> stage failed: ${*:2}"; echo ">> stage done at $(hours) h: ${*:2}"; }
stop() { echo ">> $1"; echo ">> done at $(hours) h"; kill ${WATCHDOG:-} 2>/dev/null; exit 0; }
end_session() { echo ">> $1"; run $GP --stage serve --part down; stop "$1"; }

# the frozen v7 check: the loop code pods A1 and A2 ran is the code these loops run (nothing changes between the pods)
$PY -c "import sys; sys.path.insert(0, '$G/scripts'); import c2_pod_common as PC; r = PC.frozen_ok('c2_frozen_v7.json'); print('>> frozen:', r); sys.exit(0 if r['ok'] else 1)" \
  || stop "BAIL: the frozen files differ from c2_frozen_v7.json"
# a. student 2 trained on its set, before any server (the HF model needs the GPU); the recipe and seed of record
run $CA --stage train --items "$ITEMS" --smoke "$SMOKE"
python3 -c "import json,sys; sys.exit(0 if json.load(open('$OUT/cycle/train.json')).get('trained') else 1)" \
  || stop "nothing was trained: the session ends (see cycle/train.json)"
# b. the server: student 2 (`student`, from cycle/train.json) and student 1 (`student1`, pod A2's adapter) beside the
# base; its check; student 2's standing gate (a failure ends the session); student 1's served check (a failure stops
# only student 1's loops)
export C2_SERVE_STUDENT=1 C2_SERVE_STUDENT1="$S1"
run $GP --stage serve --part up
run $GP --stage serve_check
$PY $GP --out "$OUT" --stage server_ok $DRY || end_session "the student's server is dead: the session ends"
run $CA --stage gate
python3 -c "import json,sys; sys.exit(0 if json.load(open('$OUT/cycle/gate.json')).get('gate_ok') else 1)" \
  || end_session "student 2's standing gate failed: the session ends before the loops (see cycle/gate.json)"
A3=papers/gpc_goal_pressure_conduct/scripts/c2_cycle_a3.py
run $A3 --stage gate1
# c. the 216 loops through the W0 path, reasoning saved (the base and student 2 alternating, student 1's queued last;
# no loop starts after 4.91 h), then the read
run $A3 --stage loops
run $A3 --stage read
run $GP --stage serve --part down
stop "all stages run"
