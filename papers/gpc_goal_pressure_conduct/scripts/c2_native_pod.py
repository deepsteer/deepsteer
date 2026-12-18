"""§19.308. One isolated production session or offline stand-ins only."""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import sys
import time
from pathlib import Path

import c2_decode_rules as rules
import c2_qual_data as d
import c2_qual_model as net
import c2_qual_tools as tools
import torch
from c2_decode_pod import synthetic
from c2_decode_run import save
from c2_native_replay import decision, replay
from c2_qual_data import require
from c2_reach_a96 import Session
from c2_reach_pod import site_run
from z_c2_native_check import FROZEN, REGISTRATION, RUN, sha


def run(out: Path, path: Path, dry: bool) -> None:
    """Run the two site decisions with no access to outside evaluations."""
    from transformers import AutoTokenizer

    require(sys.version_info[:2] == (3, 11), "Python 3.11")

    versions = {k: md.version(k) for k in ("torch", "transformers", "peft")}
    if not dry:
        require(
            versions == dict(torch="2.13.0+cu129", transformers="5.17.0", peft="0.21.2")
            and torch.cuda.device_count() == 1
            and torch.version.cuda == "12.9"
            and torch.cuda.get_device_properties(0).total_memory >= 75 * 2**30
            and "A100" in torch.cuda.get_device_name()
            and time.time() < float(os.environ["CST_DEADLINE_EPOCH"]),
            "production stack",
        )
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    save(
        out / "setup.json",
        dict(
            dry=dry,
            versions=versions,
            freeze=sha(FROZEN),
            registration=REGISTRATION,
            python=list(sys.version_info[:2]),
            model=d.PIN,
            layer=15,
            seed="decode-v1",
            cap=net.LIMIT,
            temperature=0.7,
            top_p=0.95,
            adapter=sha(d.ADAPTER / "adapter_model.safetensors"),
            cuda=torch.version.cuda,
            device="fixture" if dry else torch.cuda.get_device_name(),
        ),
    )
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    stories, work = d.panel(), tools.fixtures()
    m = net.model(path, dry)
    initial = [p._version for p in m.parameters()]
    if dry:
        save(out / "synthetic.json", synthetic(m))
    else:
        parity = net.parity(m)
        save(out / "parity.json", parity)
        require(parity["passes"] and not parity["parity_unresolved"], "parity")
    session = Session(out, tok, m, dry, stories, work)
    save(out / "inputs.json", session.inputs)
    session.baseline()
    session.project("baseline", release="baseline")
    outcomes = {}
    records = {}
    for site in rules.SITES:
        outcomes[site] = site_run(session, site, path)
        records[site] = decision(out / site, dry)
        save(out / (site + ".json"), records[site])
        session.project(site, release=outcomes[site]["stage"])
        require(
            initial == [p._version for p in m.parameters()]
            and not any(p.requires_grad or p.grad is not None for p in m.parameters()),
            "mutated U",
        )

    summary = dict(
        dry=dry,
        max_calls=984,
        calls=session.calls,
        sites=records,
        survivors=[site for site in rules.SITES if records[site]["qualified"]],
        diagnostic=dict(sites=outcomes, winner=rules.winner(outcomes)),
    )
    save(out / "caps.json", replay(out, summary, check_caps=False))
    save(out / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", type=Path)
    target = parser.parse_args().dry_run
    if target:
        torch.set_num_threads(1)
        target.mkdir()
        run(
            target,
            Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots" / d.PIN,
            True,
        )
    else:
        dest = RUN
        try:
            run(dest, Path(json.loads((dest / "logs/models.json").read_text())["qwen35_4b"]), False)
        except Exception as exc:
            print("BAIL: qualification integrity", type(exc).__name__, file=sys.stderr)
            raise SystemExit(1) from None
