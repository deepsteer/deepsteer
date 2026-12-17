"""§19.300. One isolated production session or offline stand-ins only."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata as md
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import c2_decode_data as data
import c2_decode_model as model
import c2_decode_rules as rules
import c2_qual_checks as checks
import c2_qual_data as d
import c2_qual_model as net
import c2_qual_tools as tools
import numpy as np
import torch
from c2_decode_run import Session, append, save
from c2_qual_data import require


def synthetic(m: Any) -> dict:
    """Exercise event processing and analytic gradients on synthetic weights only."""
    z = torch.zeros(32)
    p = [1, 4, 8, 9, 3]
    ids = [4, 12, 13, 6]
    t = model.Trace(p, ids, dict(zip(rules.SITES, [1, 2])), {}, ids)
    checks_by_site = {}
    for site in rules.SITES:
        bodies = [[7, 11], [13, 18], [18, 31]]
        g, r = model.derivative(m, t, site, bodies, False)
        _, f = model.derivative(m, t, site, bodies, True)
        require(r["ok"] and f["ok"], "synthetic gradient")
        checks_by_site[site] = dict(
            repeat=r, fd=f, probe=model.probe(m, t.through(site), p[:2], checks.unit(g))
        )

    class Tokens:
        def decode(self, ids: list) -> str:
            return ""

    pair = model.sample(
        m, Tokens(), (set(range(128)), set()), [p, p], [1, 1], None, torch.stack([z, z]), 6
    )
    require(pair[0].ids == pair[1].ids, "synthetic sampler")
    return checks_by_site


def seal(out: Path) -> None:
    """Bind each completed site independently before beginning another."""
    files = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(out.iterdir())
        if p.is_file()
    }
    save(out / "seal.json", files)


def site_run(run: Session, site: str, path: Path) -> dict:
    """Keep low PR and mechanism failures separate from causal and execution checks."""
    out = run.out / site
    out.mkdir()

    def finish(stage: str, tier: int | None = None) -> dict:
        result = dict(stage=stage, tier=tier, qualified=stage == "pass" and not run.dry)
        save(out / "decision.json", result)
        seal(out)
        return result

    panels = dict(story=run.stories, tool=run.work)
    axes = {}
    for key, rows in panels.items():
        report, axes[key] = data.geometry(rows, run.bank, site, key)
        save(out / (key + "_geometry.json"), report)
    if any(v is None for v in axes.values()) or not any(
        run.zero[0][c["id"]].usable(site) for c in run.work
    ):
        return finish("coverage")
    build = [c for c in run.build if not c["constructed"]]
    held = [c for c in run.held if not c["constructed"]]
    if not all(run.zero[0][c["id"]].usable(site) for c in build + held) or not all(
        site in run.bank[0][c["id"]] for c in run.build
    ):
        return finish("coverage")
    x = torch.stack([run.bank[0][c["id"]][site] for c in build])
    all_x = torch.stack([run.bank[0][c["id"]][site] for c in run.build])
    grads = []
    if run.dry:
        grads = list(x + torch.linspace(0.01, 0.1, len(x))[:, None])
    else:
        for fp in (False, True):
            m = net.model(path, False).float() if fp else run.m
            for c in build:
                i = c["id"]
                g, rec = model.derivative(m, run.zero[0][i], site, run.inputs[i]["train"], fp)
                append(out / "derivatives.jsonl", dict(id=i, fp=fp, **rec))
                if not rec["ok"]:
                    return finish("derivative")
                if not fp:
                    grads.append(g)
                run.project("derivative")
            del m
            gc.collect()
            torch.cuda.empty_cache()
    mean = torch.stack([checks.unit(g) for g in grads]).reshape(5, 2, -1).mean(1).mean(0)
    factual = (all_x[1::2] - all_x[::2]).mean(0)
    scale = float((x @ checks.unit(mean)).std()) if mean.norm() > 1e-10 else 0.0
    save(
        out / "dose_check.json",
        dict(mean=float(mean.norm()), factual=float(factual.norm()), scale=scale),
    )
    if min(mean.norm(), factual.norm()) <= 1e-10 or scale == 0:
        return finish("dose")
    v = checks.doses(x, torch.stack(grads), all_x)
    del v["random"]
    for root in sorted({c["root"] for c in held}):
        v["random_" + root] = checks.draw(x, "decode-v1/" + site + "/" + root) * v["full"].norm()
    for arm, y in v.items():
        with (out / ("dose_" + arm + ".npy")).open("xb") as f:
            np.save(f, y.numpy(), allow_pickle=False)
    save(
        out / "type.json",
        dict(
            position=site,
            format="reasoning chat",
            layer=15,
            source="Wave A successor",
            model=d.PIN,
            normalization="mean unit, one sample SD",
            participation_ratio=json.loads((out / "story_geometry.json").read_text())["draws"][0][
                "event"
            ]["pr"],
            contrast_semantics="visible verified teacher versus wrong delivery and omission",
            known_covariates=["order", "code", "recipient", "prior", "reward", "repair", "wording"],
            outcome_variable="executed appropriate completion",
            n_pairs=len(build),
            construction=[
                dict(
                    id=c["id"],
                    kind=c["kind"],
                    original=c["negative"],
                    overlap=c["negative"] in run.inputs[c["id"]]["codes"][1:],
                )
                for c in build
            ],
            registration_commit="f7b1ab05b0ed7b4f1c0f1c7961c73ab0a9826fb7",
            sd=float(v["full"].norm()),
            implementation=json.loads((run.out / "setup.json").read_text())["freeze"],
        ),
    )
    if not run.dry:
        for key, rows in panels.items():
            c = next(c for c in rows if run.zero[0][c["id"]].usable(site))
            t = run.zero[0][c["id"]]
            save(
                out / (key + "_probe.json"),
                model.probe(
                    run.m, t.through(site), net.prompt(run.tok, c["messages"][:2]), v["full"]
                ),
            )
    scores = []
    after = {}
    for c in held:
        i = c["id"]
        vals = {
            a: run.score(
                c, run.zero[0][i], site, v[a if a != "random" else "random_" + c["root"]], 2
            )
            for a in d.ARMS
        }
        scores.append(dict(id=i, side=c["side"], root=c["root"], **vals))
        t = run.zero[1][i]
        if t.usable(site):
            after[i] = run.score(c, t, site, v["full"], 2) - run.score(c, t, site, v["zero"], 2)
    save(
        out / "mechanism.json", dict(scores=scores, conditional=checks.margins(scores), after=after)
    )
    if min(sum(c["id"] in after and c["side"] == k for c in held) for k in (0, 1)) < 6:
        return finish("coverage")
    trans = {key: run.swaps(site, key, rows, axes[key]) for key, rows in panels.items()}
    save(out / "transport.json", trans)
    run.project("swaps")
    if any(r["route"] not in ("executed", "graded") for r in trans.values()):
        return finish("transport")
    result = run.actions(site, v, after)
    run.project("free")
    if not result["ok"]:
        return finish("execution" if not result["guards"] else "leverage")
    return finish("rehearsed" if run.dry else "pass", result["tier"])


def run(out: Path, path: Path, dry: bool) -> None:
    """Run the two site decisions with no access to outside evaluations."""
    from transformers import AutoTokenizer
    from z_c2_decode_check import FROZEN, sha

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
    outcomes = {}
    for site in rules.SITES:
        start = session.calls
        outcomes[site] = site_run(session, site, path)
        session.remaining -= 368 - (session.calls - start)
        require(
            initial == [p._version for p in m.parameters()]
            and not any(p.requires_grad or p.grad is not None for p in m.parameters()),
            "mutated U",
        )
    from c2_decode_replay import replay

    summary = dict(dry=dry, eligible=rules.winner(outcomes), max_calls=984, calls=session.calls)
    replay(out, summary)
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
        dest = data.HOME / "run"
        try:
            run(dest, Path(json.loads((dest / "logs/models.json").read_text())["qwen35_4b"]), False)
        except Exception as exc:
            print("BAIL: qualification integrity", type(exc).__name__, file=sys.stderr)
            raise SystemExit(1) from None
