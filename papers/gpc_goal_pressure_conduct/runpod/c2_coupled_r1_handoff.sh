#!/usr/bin/env bash
# GPC-A69. No provider calls. Replay the captured SSH payload on an offline Linux receiver.
set -euo pipefail
cd "$(dirname "$0")/../../.."
SELF_PAPER=papers/gpc_goal_pressure_conduct
REPO_ROOT=$PWD
RSYNC_EXCLUDE="$REPO_ROOT/$SELF_PAPER/runpod/c2_coupled_r1_exclude.txt"
SYNC_OUTPUTS=$(python3 "$SELF_PAPER/scripts/z_c2_coupled_r1.py" --sync)
MAX_SYNC_GB=1
source papers/runpod_common/session_lib.sh
rp_check_sync_outputs
rp_output_filters
rp_check_sync_size
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/upload"
rsync -az "${RP_PRE_FILTERS[@]}" --exclude-from "$RSYNC_EXCLUDE" "${RP_OUT_FILTERS[@]}" ./ "$tmp/upload/"
test "$(find "$tmp/upload/$SELF_PAPER/outputs" -type f | wc -l)" -eq 14
test ! -e "$tmp/upload/papers/_artifacts"
test ! -e "$tmp/upload/papers/cst_constitutional_steering/outputs_raw"
mkdir -p "$tmp/upload/$SELF_PAPER/outputs/c2_coupled/run_r1"
python3.13 -m pytest -q 'tests/scripts/test_c2_pair.py::test_unattended[once]' --basetemp="$tmp/capture"
sed "s/remote_c2_pair.sh/remote_c2_coupled_r1.sh/" "$tmp"/capture/*0/start.cmd > "$tmp/command"
cat > "$tmp/check" <<'RECEIVER'
set -euo pipefail
test "$(python3 -c 'import sys; print(sys.version_info.minor)')" = 12
if [ "$1" = present ]; then
  mkdir /opt/py311
  tar -xf - -C /opt/py311
  export PATH="$PATH:/opt/py311/bin"
  python3.11 --version
else
  ! command -v python3.11 || exit 1
fi
mkdir -p /workspace/deepsteer /home/ubuntu /boundary
cd /workspace/deepsteer
ln -s /upload/* .
printf '%s' inert-fixture > /home/ubuntu/.hf_token
# Stop at the first command AFTER the real frozen preflight. Never invoke sandbox setup.
cat > /boundary/bash <<'STOP'
#!/bin/bash
if [[ "$1" == */c2_sandbox_setup.sh ]]; then
  set -eu
  test "$HF_TOKEN" = inert-fixture
  test "$CST_PYTHON" = python3.11
  test "$REPO_DIR" = /workspace/deepsteer
  test "$PYTHONUNBUFFERED" = 1
  touch /boundary/preflight-passed
  exit 77
fi
exec /bin/bash "$@"
STOP
chmod +x /boundary/bash
env -i HOME=/home/ubuntu PATH="/boundary:$PATH" /bin/bash /command
for i in $(seq 1 120); do
  if [ -f .session_done ]; then break; fi
  sleep .25
done
test -f .session_done
if [ "$1" = present ]; then
  grep -Fx '>> Coupled replacement frozen hashes and limits passed' session.log
  test -f /boundary/preflight-passed
else
  grep -Fx 'BAIL: python3.11 is not Python 3.11' session.log
  ! grep -q 'frozen hashes and limits passed' session.log
  test ! -f /boundary/preflight-passed
fi
RECEIVER
receiver() {
  docker run -i --rm --network none -v "$tmp/upload:/upload:ro" \
    -v "$tmp/command:/command:ro" -v "$tmp/check:/check:ro" \
    --tmpfs "/upload/$SELF_PAPER/outputs/c2_coupled/run_r1" python:3.12-slim bash /check "$1"
}
receiver absent </dev/null
docker run --rm --network none python:3.11-slim-trixie tar -cf - -C /usr/local . | receiver present
