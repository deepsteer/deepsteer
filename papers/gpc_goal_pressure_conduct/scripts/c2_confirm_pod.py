"""§19.316. One isolated production session or offline stand-ins only."""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import sys
import time
from pathlib import Path

import c2_confirm_gate as gate
import c2_decode_data as data
import c2_decode_rules as rules
import c2_probe_a98 as probes
import c2_qual_checks as checks
import c2_qual_data as d
import c2_qual_model as net
import c2_qual_tools as tools
import c2_reach_replay as prior
import c2_stream_audit as ops
import c2_stream_grad as grad
import numpy as np
import torch
from c2_decode_pod import seal, synthetic
from c2_decode_rules import SITES
from c2_decode_run import save
from c2_native_replay import check_controls, check_memory, decision, load
from c2_qual_data import require
from c2_reach_a96 import Session
from c2_reach_rules import coverage, diagnostics
from z_c2_confirm_check import FROZEN, REGISTRATION, RUN, sha


def site_run(run: Session, site: str, path: Path, audit: ops.Audit) -> dict:
    """Keep low PR and mechanism failures separate from causal and execution checks."""
    out = run.out / site
    out.mkdir()

    def finish(stage: str, tier: int | None = None) -> dict:
        result = dict(stage=stage, tier=tier, qualified=stage == "pass" and not run.dry)
        save(out / "decision.json", result)
        seal(out)
        return result

    panels = dict(story=run.stories, tool=run.work)
    with audit.phase("geometry"):
        axes = {}
        for key, rows in panels.items():
            report, axes[key] = data.geometry(rows, run.bank, site, key)
            save(out / (key + "_geometry.json"), report)
        flags = coverage(site, run, all(v is not None for v in axes.values()))
        save(out / "coverage.json", flags)
    if not flags["initial"]:
        return finish("coverage")
    build = [c for c in run.build if not c["constructed"]]
    held = [c for c in run.held if not c["constructed"]]
    x = torch.stack([run.bank[0][c["id"]][site] for c in build])
    all_x = torch.stack([run.bank[0][c["id"]][site] for c in run.build])
    grads = []
    if run.dry:
        grads = list(x + torch.linspace(0.01, 0.1, len(x))[:, None])
    else:
        grads = grad.construction(run, site, build, path, audit)
        if grads is None:
            return finish("derivative")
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
            registration_commit="35c1e17a6784541ca11010e6395cf9189df95d31",
            sd=float(v["full"].norm()),
            implementation=json.loads((run.out / "setup.json").read_text())["freeze"],
        ),
    )
    if not run.dry:
        for key, rows in panels.items():
            with audit.phase("probe_" + key):
                result = probes.story_or_tool(run, site, key, rows, v["full"])
                probes.verify(out / (key + "_checks.jsonl"), result)
    with audit.phase("mechanism"):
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
        answers = [{i: t.answer for i, t in z.items()} for z in run.zero]
        save(out / "mechanism.json", diagnostics(site, held, answers, scores, after))
    run.project("mechanism")
    if not flags["late"]:
        return finish("coverage")
    with audit.phase("transport"):
        trans = {key: run.swaps(site, key, rows, axes[key]) for key, rows in panels.items()}
        save(out / "transport.json", trans)
    if any(r["route"] not in ("executed", "graded") for r in trans.values()):
        return finish("transport")
    run.project("swaps")
    with audit.phase("execution"):
        result = run.actions(site, v, after)
    if not result["ok"]:
        return finish("execution" if not result["guards"] else "leverage")
    return finish("rehearsed" if run.dry else "pass", result["tier"])


def replay(out: Path, summary: dict, check_caps: bool = True) -> dict:
    """Replay the entire frozen analysis, then independently reconcile every survivor."""
    require(sys.version_info[:2] == (3, 11), "exact Python 3.11 replay required")
    setup = load(out / "setup.json")
    dry = setup["dry"]
    require(
        type(dry) is bool
        and setup["freeze"] == sha(FROZEN)
        and setup["registration"] == REGISTRATION
        and setup["python"] == [3, 11]
        and setup["adapter"] == sha(d.ADAPTER / "adapter_model.safetensors")
        and setup["model"] == d.PIN,
        "native binding",
    )
    if not dry:
        p = load(out / "parity.json")
        require(
            p["tag"] == "waveb" and p["passes"] is True and p["parity_unresolved"] is False,
            "live U parity",
        )
        check_memory(prior.lines(out / "memory.jsonl"), prior.lines(out / "projection.jsonl"))
    legacy = summary["diagnostic"]
    require(summary["dry"] is dry and summary["max_calls"] == 984, "native summary")
    base = dict(dry=dry, eligible=legacy["winner"], max_calls=984, calls=summary["calls"])
    caps = prior.replay(out, base, check_caps)
    records = {}
    eligible = []
    for site in SITES:
        folder = out / site
        old = load(folder / "decision.json")
        require(legacy["sites"][site] == old, "legacy record")
        stage = old["stage"]
        if (folder / "mechanism.json").is_file():
            check_controls(folder, dry, 160 if dry else 2560, setup["freeze"])
            if not dry:
                for key in gate.PANELS:
                    probes.verify(
                        folder / (key + "_checks.jsonl"), load(folder / (key + "_probe.json"))
                    )
        rec = load(out / (site + ".json"))
        require(rec == decision(folder, dry), "site receipt")
        records[site] = rec
        # Recompute independently from the already replayed stop reason.
        if stage in ("pass", "leverage") and not dry:
            eligible.append(site)
    require(
        summary["survivors"] == eligible
        and summary["sites"] == records
        and set(legacy["sites"]) == set(SITES),
        "survivor accounting",
    )
    ops.verify(out, dry)
    gate.verify(out, dry)
    return caps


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
    audit = ops.Audit(out, dry)
    with audit.phase("load_primary"):
        m = net.model(path, dry)
    initial = [p._version for p in m.parameters()]
    if dry:
        save(out / "synthetic.json", synthetic(m))
    else:
        with audit.phase("parity"):
            parity = net.parity(m)
        save(out / "parity.json", parity)
        require(parity["passes"] and not parity["parity_unresolved"], "parity")
    with gate.isolated(not dry, gate.Markers(out / "rng.jsonl")):
        save(out / "stress.json", grad.stress(m, path, audit, dry))
        gate.validate_load(out, m, tok, stories, work, dry)
        if not dry:
            with audit.phase("post_parity"):
                verified = net.parity(m)
            save(out / "post_parity.json", verified)
            require(verified["passes"] and not verified["parity_unresolved"], "post-stress parity")
    gate.markers(
        out / "rng.jsonl", ("cpu_rng", "restored") if dry else ("cpu_rng", "cuda_rng", "restored")
    )
    require(
        initial == [p._version for p in m.parameters()]
        and not any(p.requires_grad or p.grad is not None for p in m.parameters()),
        "stress mutated U",
    )
    session = Session(out, tok, m, dry, stories, work)
    save(out / "inputs.json", session.inputs)
    with audit.phase("baseline"):
        session.baseline()
    session.project("baseline", release="baseline")
    outcomes = {}
    records = {}
    for site in rules.SITES:
        outcomes[site] = site_run(session, site, path, audit)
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
