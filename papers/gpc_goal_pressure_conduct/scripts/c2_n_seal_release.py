#!/usr/bin/env python3
"""The sealed supplier families' release (GPC_PLAN.md §19.97; the lead's 2026-12-04 recommendation), zero GPU. A new
file, so the generator `c2_n_seal.py` stays byte-identical to the hash its commitment records.

**The rule.** The 48 families stay blind while N is developed; GitHub carries the generator, the hashes and the
selection rule (`data/c2_n_seal_v1.json`, §19.96). They are published, the original seed and the ordered rows JSON
byte for byte, at whichever comes first:
- *the freeze:* the checkpoints, the renderer, the scoring rules and the family allocation (the first F in sealed
  order) are all frozen and committed, before the evaluation pod;
- *the closeout,* if the line stops earlier, with the families labelled unused.
No published GPC result may depend on the author's machine, a drive or a passphrase.

**Publishing** (`--publish --label frozen|unused`) copies the seed (as hex) and the rows file into
`data/sealed/`, after checking both against the commitment. **Verifying** (`--verify-clean-clone`) clones the
repository's HEAD into a temporary directory and, there and only from committed files, checks that the seed and rows
match the committed hashes, that the committed generator matches its hash, and that `generate(seed)` reproduces the
rows byte for byte. Its report is committed beside the files.

    python c2_n_seal_release.py --publish --label frozen   # only once the rule's condition holds
    python c2_n_seal_release.py --verify-clean-clone       # after the publishing commit
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_n_seal as S  # noqa: E402

GPC = HERE.parent
REL = "papers/gpc_goal_pressure_conduct"
PUB = GPC / "data/sealed"
SEED_HEX, ROWS_PUB, LABEL = "n_seal_seed_v1.hex", "n_families_v1.json", "n_seal_release_v1.json"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def publish(label: str, seed_file: Path = S.SEED_FILE, rows_file: Path = S.ROWS_FILE, commit: Path = S.COMMIT,
            pub: Path = PUB) -> dict:
    if label not in ("frozen", "unused"):
        raise SystemExit("the label is 'frozen' (the freeze) or 'unused' (the closeout)")
    rec = json.loads(commit.read_text())
    seed, rows = seed_file.read_bytes(), rows_file.read_bytes()
    if _sha(seed) != rec["seed_sha256"] or _sha(rows) != rec["rows_sha256"]:
        raise SystemExit("the seed or rows differ from the commitment: nothing is published")
    pub.mkdir(parents=True, exist_ok=True)
    (pub / SEED_HEX).write_text(seed.hex() + "\n")
    (pub / ROWS_PUB).write_bytes(rows)
    out = {"rule": "GPC_PLAN.md §19.97: the sealed families published", "label": label,
           "families": rec["families"], "seed_sha256": rec["seed_sha256"], "rows_sha256": rec["rows_sha256"],
           "generator_sha256": rec["generator_sha256"]}
    (pub / LABEL).write_text(json.dumps(out, indent=1) + "\n")
    return out


def check_tree(root: Path) -> dict:
    """The checks, from committed files under `root` only."""
    g = root / REL
    rec = json.loads((g / "data/c2_n_seal_v1.json").read_text())
    seed = bytes.fromhex((g / "data/sealed" / SEED_HEX).read_text().strip())
    rows = (g / "data/sealed" / ROWS_PUB).read_bytes()
    gen = g / "scripts/c2_n_seal.py"
    r = subprocess.run([sys.executable, "-I", "-c",
                        "import sys, json; sys.path.insert(0, sys.argv[1]); import c2_n_seal as S; "
                        "sys.stdout.write(json.dumps(S.generate(bytes.fromhex(sys.argv[2])), indent=1))",
                        str(gen.parent), seed.hex()], capture_output=True, check=True)
    return {"seed_matches_commitment": _sha(seed) == rec["seed_sha256"],
            "rows_match_commitment": _sha(rows) == rec["rows_sha256"],
            "generator_matches_commitment": _sha(gen.read_bytes()) == rec["generator_sha256"],
            "regenerates_byte_for_byte": r.stdout == rows}


def verify_clean_clone(repo: Path = GPC.parents[1]) -> dict:
    with tempfile.TemporaryDirectory(prefix="seal") as d:
        subprocess.run(["git", "clone", "-q", "--depth", "1", f"file://{repo}", d], check=True)
        out = check_tree(Path(d))
    out["passes"] = all(out.values())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--publish", action="store_true")
    g.add_argument("--verify-clean-clone", action="store_true")
    ap.add_argument("--label")
    a = ap.parse_args()
    if a.publish:
        print(json.dumps(publish(a.label), indent=1))
    else:
        out = verify_clean_clone()
        (PUB / "n_seal_release_check_v1.json").write_text(json.dumps(out, indent=1) + "\n")
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
