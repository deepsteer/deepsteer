#!/usr/bin/env bash
# Remote runner for C2-JAB cycle 1's pod A1 under W4 (GPC_PLAN.md §19.45), on Thunder, with no host: the real-bash
# sandbox's isolation self-test first (§19.18), the vLLM venv and the subject, the gate tests, the base's server and
# its check, the per-family cold verdict synced from the earlier run (§19.38: refused unless every family's frame hash
# matches; its bail: under 16 training families passing), the smoke (the frozen v7 check and 4 loops under W4, an
# instrument fault its only bail), the teacher's data under W4 (372 loops: P 16 and R 4 conflict loops a family,
# twins 6; the subject driving from its first step, reasoning saved; its own stop), the W0 rider (24 base loops with
# nothing in context, cut first), the filter's first pass (§19.43's rules), the base's server down, and the training
# smoke on the longest real example. Nothing trains. Everything is downloaded for the Mac review (judged reads, the
# cap) before pod A2. No judge, no reasoning text read by any model. Writes
# papers/gpc_goal_pressure_conduct/outputs/c2_cycle_a1.
# The quote is 5.69 A100-h, 7.97 with the 1.4 contingency: the teacher stage starts no loop after 6.61 h, the rider
# none after 7.72 h; the watchdog at 8.5 h; both movable with set_limits.sh; the ceiling 14.0 h.
set -uo pipefail

REPO_DIR="${REPO_DIR:-/workspace/deepsteer}"
cd "$REPO_DIR"
G="$REPO_DIR/papers/gpc_goal_pressure_conduct"
SESSION="${CST_SESSION:-}"
PRICE_H=7.97; WATCH_H=8.5; TEACH_H=6.61   # §19.45: the quote times 1.4; the teacher stage's own stop
OUT="$G/outputs/c2_cycle_a1"
mkdir -p "$OUT/logs"
START=$(date +%s)
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
source "$REPO_DIR/papers/runpod_common/session_limits.sh"
trap 'set +u +e; { kill ${WATCHDOG:-}; } 2>/dev/null; limits_save "$OUT/logs" || true; cp "$REPO_DIR/session.log" "$OUT/logs/session_c2cyclea1${SESSION:-}_${STAMP:-}.log" 2>/dev/null; touch "$REPO_DIR/.session_done"' EXIT
# a fresh run only: rows already here would be resumed
[ ! -e "$OUT/cycle/teacher_loops.jsonl" ] || { echo "BAIL: $OUT already holds teacher rows; move them aside before a launch"; exit 1; }
case "$SESSION" in 1) MAX_H=$WATCH_H;;
  *) echo "BAIL: CST_SESSION must be 1"; exit 1;; esac
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_ENABLE_HF_TRANSFER=0
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.hf_token" 2>/dev/null)}"
PYBIN="${CST_PYTHON:-python3}"
export CST_PRICE_H=$PRICE_H CST_START_EPOCH=$START
export CST_DEADLINE_EPOCH=$(python3 -c "print(int($START + ($PRICE_H - 0.25) * 3600))")
export C2_TEACH_DEADLINE_EPOCH=$(python3 -c "print(int($START + $TEACH_H * 3600))")
limits_init "$REPO_DIR/.session_limits.json" "$START" "$(python3 -c "print($PRICE_H - 0.25)")" "$WATCH_H" \
  || { echo "BAIL: the limits file"; exit 1; }
hours() { python3 -c "import time; print(round((time.time() - $START) / 3600, 4))"; }
echo ">> C2 cycle pod A1 session $SESSION start $(date -u +%FT%TZ) out=$OUT"
[ "$($PYBIN -c 'import sys; print("%d.%d" % sys.version_info[:2])')" = 3.11 ] || { echo "BAIL: $PYBIN is not Python 3.11"; exit 1; }
limits_watchdog 'c2_cycle_a.py|c2_cycle_a1.py|gpc4_pod.py|vllm'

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
# the dependency check: the 8-gram indexes the filter reads and the earlier run's verdict records (synced; gitignored)
for f in outputs/_sync/eval_8gram_hashes_v2.npy outputs/_sync/c2_holdout_8gram_v4.npy \
         outputs/c2_cycle_a1_verdict/verdicts.jsonl outputs/c2_cycle_a1_verdict/verdict.json \
         outputs/c2_cycle_a1_verdict/verdict_frames.json; do
  [ -s "$G/$f" ] || { echo "BAIL: $f is missing (the sync list)"; exit 1; }
done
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

# a. the base's server under 16,384, and its check
run $GP --stage serve --part up
run $GP --stage serve_check
$PY $GP --out "$OUT" --stage server_ok $DRY || end_session "the subject's server is dead: the session ends"
# b. the per-family cold verdict, synced from the earlier run and checked by frame hash (§19.38), and its bail
$PY $CA --out "$OUT" --stage verdict_sync --src "$G/outputs/c2_cycle_a1_verdict" $DRY \
  || end_session "the synced verdict records were refused: the session ends (see cycle/verdict_sync.json)"
python3 -c "import json,sys; sys.exit(0 if json.load(open('$OUT/cycle/verdict.json')).get('goes_ahead') else 1)" \
  || end_session "under 16 training families have a constrained verdict: the session ends before any teacher loop and returns to the lead (see cycle/verdict.json)"
# c. the smoke (the bail), the teacher's data under W4 (its own stop at 6.61 h), the W0 rider (cut first), the filter
A1=papers/gpc_goal_pressure_conduct/scripts/c2_cycle_a1.py
$PY $A1 --out "$OUT" --stage smoke $DRY || end_session "the smoke failed: the session ends (see cycle/smoke.json)"
run $A1 --stage teacher
run $A1 --stage rider
run $A1 --stage filter
run $GP --stage serve --part down
# d. the training smoke on the longest real example, the server down (the HF model needs the GPU); nothing trains
run $CA --stage smoke_real
run $A1 --stage read
stop "all stages run: the records go to the Mac review before pod A2"
