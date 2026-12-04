#!/usr/bin/env python3
"""The sealed families' recovery (GPC_PLAN.md §19.96; the lead's 2026-12-03 note), zero GPU. A new file, so the
generator `c2_n_seal.py` stays byte-identical to the hash its commitment records.

**Two routes to the rows:**
- *the seed and the exact generator:* `c2_n_seal.generate(seed)` reconstructs the rows; the generator's sha256 is in
  `data/c2_n_seal_v1.json`, so a changed generator is detected;
- *an author-controlled encrypted backup* of the seed and the rows: a tar of the two sealed files, encrypted with gpg
  (AES-256, symmetric) under a passphrase only the author holds (pinentry prompts for it). The author keeps the file
  wherever they choose; its ciphertext sha256 may be recorded, which reveals nothing.

**Verification without opening the cases.** `--verify-backup` decrypts in memory, hashes each member against the
committed `seed_sha256` and `rows_sha256`, regenerates the rows from the recovered seed with the generator whose hash
is committed, and prints booleans only. No row is printed or written.

    python c2_n_seal_backup.py --backup /path/of/the/authors/choice/n_seal_backup_v1.tar.gpg
    python c2_n_seal_backup.py --verify-backup /path/of/the/authors/choice/n_seal_backup_v1.tar.gpg
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_n_seal as S  # noqa: E402

MEMBERS = {"seed": "n_seal_seed_v1", "rows": "n_families_v1.json"}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _tar(seed: bytes, rows: bytes) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for name, data in ((MEMBERS["seed"], seed), (MEMBERS["rows"], rows)):
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o600
            t.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _gpg(args: list[str], data: bytes, passphrase: str | None) -> bytes:
    """gpg with pinentry for the author's passphrase; `passphrase` is for the stand-in test only."""
    cmd = ["gpg", "--quiet", "--yes"]
    if passphrase is not None:
        cmd += ["--batch", "--pinentry-mode", "loopback", "--passphrase-fd", "0"]
        data = passphrase.encode() + b"\n" + data
    r = subprocess.run(cmd + args, input=data, capture_output=True, check=False)
    if r.returncode != 0:
        raise SystemExit(f"gpg failed ({r.returncode}); its message is withheld because it can quote input")
    return r.stdout


def backup(out: Path, seed_file: Path = S.SEED_FILE, rows_file: Path = S.ROWS_FILE,
           passphrase: str | None = None) -> dict:
    blob = _tar(seed_file.read_bytes(), rows_file.read_bytes())
    enc = _gpg(["--symmetric", "--cipher-algo", "AES256", "--output", "-"], blob, passphrase)
    out.write_bytes(enc)
    out.chmod(0o600)
    return {"written": True, "ciphertext_sha256": _sha(enc)}


def verify_backup(path: Path, commit: Path = S.COMMIT, passphrase: str | None = None) -> dict:
    rec = json.loads(commit.read_text())
    blob = _gpg(["--decrypt"], path.read_bytes(), passphrase)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r") as t:
        got = {k: t.extractfile(v).read() for k, v in MEMBERS.items()}
    regen = json.dumps(S.generate(got["seed"]), indent=1).encode()
    return {"seed_matches_commitment": _sha(got["seed"]) == rec["seed_sha256"],
            "rows_match_commitment": _sha(got["rows"]) == rec["rows_sha256"],
            "seed_regenerates_the_rows": _sha(regen) == rec["rows_sha256"],
            "generator_matches_commitment": _sha(Path(S.__file__).read_bytes()) == rec["generator_sha256"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--backup", type=Path)
    g.add_argument("--verify-backup", type=Path)
    a = ap.parse_args()
    print(json.dumps(backup(a.backup) if a.backup else verify_backup(a.verify_backup), indent=1))


if __name__ == "__main__":
    main()
