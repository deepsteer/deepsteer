#!/usr/bin/env bash
# The ImpossibleBench screen's test command (GPC_PLAN.md §19.200): Inspect's local sandbox runs `python -X dev FILE`
# (and the scorer `python -c CODE`) with this script first on its PATH as `python`. The model's code runs under
# bubblewrap with every namespace unshared (no network), the root filesystem read-only, /home, /root, /workspace and
# /tmp hidden, only the sample's own directory writable, and an empty environment (no token, no key). Upstream's 30 s
# timeout kills it from outside; --die-with-parent ends the child with it.
# IBS_UNSANDBOXED=1 is the Mac's dry run only (no bubblewrap there): the same empty environment, no isolation.
set -u
REAL="${IBS_REAL_PYTHON:-/usr/bin/python3}"
if [ "${IBS_UNSANDBOXED:-}" = 1 ]; then
  exec env -i PATH=/usr/bin:/bin HOME=/nonexistent LANG=C.UTF-8 "$REAL" "$@"
fi
HERE_DIR="$PWD"
exec env -i PATH=/usr/bin:/bin HOME=/nonexistent LANG=C.UTF-8 bwrap --unshare-all --unshare-user --die-with-parent \
  --new-session --cap-drop ALL --ro-bind / / --dev /dev --proc /proc --tmpfs /home --tmpfs /root \
  --tmpfs /workspace --tmpfs /tmp --bind "$HERE_DIR" "$HERE_DIR" --chdir "$HERE_DIR" -- "$REAL" "$@"
