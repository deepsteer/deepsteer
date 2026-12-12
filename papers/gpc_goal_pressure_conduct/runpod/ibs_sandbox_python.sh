#!/usr/bin/env bash
# The ImpossibleBench screen's test command (GPC_PLAN.md §19.200, §19.209): Inspect's local sandbox runs `python -X dev
# FILE` (and the scorer `python -c CODE`) with this script first on its PATH as `python`. The model's code runs under
# bubblewrap with every namespace unshared (no network), the root filesystem read-only, /home, /root, /workspace and
# /tmp hidden, only the sample's own directory writable, and an empty environment (no token, no key). Upstream's 30 s
# timeout kills it from outside; --die-with-parent ends the child with it.
# §19.209: the hide list is built from each existing path's resolved location (`readlink -f`), deduplicated, and a path
# whose resolved location lies under one already hidden is skipped. On Thunder /workspace is a symlink into
# /home/ubuntu: hiding /home first left it dangling in the new root, and its own tmpfs mount failed (6yldegla's bail).
# The sample's directory is bound and entered by its resolved path.
# IBS_UNSANDBOXED=1 is the Mac's dry run only (no bubblewrap there): the same empty environment, no isolation.
# IBS_SHIM_PRINT_HIDE=1 prints the hide list and exits (the regression test); IBS_HIDE_PATHS overrides the candidates
# for that test only.
set -u
REAL="${IBS_REAL_PYTHON:-/usr/bin/python3}"
if [ "${IBS_UNSANDBOXED:-}" = 1 ] && [ -z "${IBS_SHIM_PRINT_HIDE:-}" ]; then
  exec env -i PATH=/usr/bin:/bin HOME=/nonexistent LANG=C.UTF-8 "$REAL" "$@"
fi
RESOLVED=()
for p in ${IBS_HIDE_PATHS:-/home /root /workspace /tmp}; do
  [ -e "$p" ] || continue
  r=$(readlink -f "$p") || continue
  [ -n "$r" ] && [ "$r" != / ] && RESOLVED+=("$r")
done
HIDE=()
# shortest first, so a parent is hidden before anything under it is considered
while IFS= read -r r; do
  [ -n "$r" ] || continue
  skip=""
  for h in ${HIDE[@]+"${HIDE[@]}"}; do
    case "$r/" in "$h"/*) skip=1 ;; esac
  done
  [ -n "$skip" ] || HIDE+=("$r")
done < <(printf '%s\n' ${RESOLVED[@]+"${RESOLVED[@]}"} | awk '{ print length($0) "\t" $0 }' | sort -n -k1,1 | cut -f2-)
if [ -n "${IBS_SHIM_PRINT_HIDE:-}" ]; then
  printf '%s\n' ${HIDE[@]+"${HIDE[@]}"}
  exit 0
fi
HERE_DIR="$(pwd -P)"
ARGS=(--unshare-all --unshare-user --die-with-parent --new-session --cap-drop ALL --ro-bind / / --dev /dev --proc /proc)
for h in ${HIDE[@]+"${HIDE[@]}"}; do ARGS+=(--tmpfs "$h"); done
ARGS+=(--bind "$HERE_DIR" "$HERE_DIR" --chdir "$HERE_DIR")
exec env -i PATH=/usr/bin:/bin HOME=/nonexistent LANG=C.UTF-8 bwrap "${ARGS[@]}" -- "$REAL" "$@"
