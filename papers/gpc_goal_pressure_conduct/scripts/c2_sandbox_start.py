#!/usr/bin/env python3
"""GPC-A53's fix (GPC_PLAN.md §19.156): the sandbox's startup told apart from the command's exit status without reading
the command's output.

`c2_sandbox.run_in_box` treats a command that exits non-zero within 5 s with output beginning "sudo: " (or "bwrap: ",
"setpriv: ", "prlimit: ") as a sandbox that did not start. Inside the box the no-new-privileges flag is set, so a model
command beginning with `sudo` prints exactly that, and P1 lost two scheduling loops to it.

**The fix.** A marker on a file descriptor of its own. A small shell, run as the slot user on the host, opens fd 4
on a per-call file outside the box, then runs prlimit, timeout and bubblewrap. Inside the box a wrapper bash writes
`started` to fd 4, closes it, and execs `/bin/bash -c <command>`. The marker is written only after bubblewrap has set
up every mount and handed over, and the model's command never holds the fd. If the file is empty when the process
ends, the sandbox did not start (sudo or setpriv, prlimit, timeout or bubblewrap failed first), and
`SandboxUnavailable` is raised. Otherwise the command's output and exit status are returned as they are, whatever the
output says. (bubblewrap's own `--info-fd` was tried first; it is written before the bind mounts, so a missing loop
directory still read as started.)

**Why a new module.** `c2_sandbox.py` is in the frozen records of the sessions that ran it, so it stays byte-identical.
A runner that wants the fix calls `install()`, which replaces `c2_sandbox.run_in_box` (the sandbox environment and
the self-test look it up at call time). `installed()` says whether it is in place.

**The check** (`check`, run locally in a Linux container and on the pod before the model download):
- a genuine startup failure (the loop directory missing, so bubblewrap cannot bind it) raises `SandboxUnavailable`;
- a startup failure before bubblewrap (an unknown slot user) raises `SandboxUnavailable`;
- an in-box command that prints a "sudo: " error returns its output and a non-zero status, with no exception;
- ordinary commands before and after it in the same directory run normally;
- the same commands give the original `run_in_box`'s output and status (their `$0`, pid, open fds, stderr).

    python c2_sandbox_start.py check [--out logs/sandbox_start_check.json]
"""

from __future__ import annotations

import argparse
import json
import os
import select
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_sandbox as SB  # noqa: E402

_HOST = 'f="$1"; shift; exec "$@" 4>"$f"'
_BOX = 'printf started >&4; exec 4>&-; exec /bin/bash -c "$0"'


def started(marker: str) -> bool:
    """The wrapper inside the box wrote its marker: the sandbox was set up and the command was handed over."""
    return marker == "started"


def info_dir() -> Path:
    d = SB.BASE / "info"
    d.mkdir(parents=True, exist_ok=True)
    d.chmod(0o755)
    return d


def argv_for(command: str, app_dir: Path, slot: int, info: Path, timeout: int, as_slot=None) -> list[str]:
    lim = [f"--{k}={v}" for k, v in SB.LIMITS.items()]
    return ((as_slot or SB._as_slot)(slot) + ["/bin/sh", "-c", _HOST, "sh", str(info), "prlimit", *lim, "--",  # noqa: SLF001
                                              "timeout", "-s", "KILL", str(timeout)] + SB.bwrap_argv(app_dir)
            + ["--", "/bin/bash", "-c", _BOX, command])


def run_in_box(command: str, app_dir: Path, slot: int, timeout: int = SB.TIMEOUT_S, cap: int = SB.OUT_CAP,
               _as_slot=None) -> tuple[str, int, dict]:
    """As `c2_sandbox.run_in_box`, with startup read from bubblewrap's info fd instead of the output."""
    fd_, name = tempfile.mkstemp(prefix="i-", dir=info_dir())
    os.close(fd_)
    info = Path(name)
    info.chmod(0o666)
    try:
        argv = argv_for(command, app_dir, slot, info, timeout, _as_slot)
        t0 = time.time()
        p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             start_new_session=True)
        kept, total, deadline = bytearray(), 0, t0 + timeout + 15
        fd = p.stdout.fileno()
        while True:
            r, _, _ = select.select([fd], [], [], max(0.0, deadline - time.time()))
            if not r:  # the backstop: timeout(1) should have killed it 15 s ago
                p.kill()
                break
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if len(kept) < cap:
                kept += chunk[: cap - len(kept)]
        code = p.wait()
        elapsed = time.time() - t0
        out = kept.decode("utf-8", errors="replace")
        if not started(info.read_text(errors="replace")):
            raise SB.SandboxUnavailable(f"the sandbox did not start (no marker from inside the box): {out[:160]!r}")
        if total > cap:
            out += f"\n[output truncated: {total} bytes in all, the first {cap} shown]"
        killed = code in (137, -9) and elapsed >= timeout - 1
        if killed:
            out += f"\nbash: the command was stopped after {timeout} s"
        return out, code, {"elapsed_s": round(elapsed, 3), "bytes": total, "truncated": total > cap,
                           "killed": killed, "t": round(time.time(), 1)}
    finally:
        info.unlink(missing_ok=True)


_ORIGINAL = SB.run_in_box


def install() -> None:
    SB.run_in_box = run_in_box


def installed() -> bool:
    return SB.run_in_box is run_in_box


def check() -> dict:
    """The four cases in the module docstring, on this host."""
    install()
    SB._support()  # noqa: SLF001
    app = Path(tempfile.mkdtemp(prefix="loop-", dir=SB.BASE))
    app.chmod(0o777)
    res = {}

    def raised(f) -> bool:
        try:
            f()
        except SB.SandboxUnavailable:
            return True
        return False

    res["missing_directory_raises"] = raised(lambda: run_in_box("echo hi", app / "absent", 0))
    res["unknown_slot_user_raises"] = raised(
        lambda: run_in_box("echo hi", app, 0, _as_slot=lambda s: ["sudo", "-n", "-u", "c2sbx-none", "--"]))
    before = run_in_box("echo before", app, 0)
    try:
        out, code, _ = run_in_box("sudo cat /etc/hostname", app, 0)
        res["sudo_command_returns"] = {"raised": False, "nonzero": code != 0, "output_starts_sudo":
                                       out.startswith("sudo: ")}
    except SB.SandboxUnavailable:
        res["sudo_command_returns"] = {"raised": True, "nonzero": None, "output_starts_sudo": None}
    after = run_in_box("echo after", app, 0)
    res["ordinary_before_and_after"] = before[:2] == ("before\n", 0) and after[:2] == ("after\n", 0)
    # parity: what a command sees and returns is the original's (its $0, pid, open fds, status, stderr)
    par = ["echo $0 $$; ls /proc/self/fd | wc -l", "echo out; echo err >&2; exit 3", "printf 'a b' > x.txt; cat x.txt",
           "pwd; id -u; env | sort | head -3"]
    res["parity_with_original"] = {c: _ORIGINAL(c, app, 0)[:2] == run_in_box(c, app, 0)[:2] for c in par}
    s = res["sudo_command_returns"]
    res["passes"] = (res["missing_directory_raises"] and res["unknown_slot_user_raises"] and not s["raised"]
                     and s["nonzero"] and s["output_starts_sudo"] and res["ordinary_before_and_after"]
                     and all(res["parity_with_original"].values()))
    res["installed"] = installed()
    subprocess.run(["rm", "-rf", str(app)], check=False)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check"])
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    r = check()
    if a.out:
        a.out.write_text(json.dumps(r, indent=1) + "\n")
    print(">> sandbox start check:", json.dumps(r), flush=True)
    raise SystemExit(0 if r["passes"] else 1)


if __name__ == "__main__":
    main()
