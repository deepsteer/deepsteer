"""C2's tier 1b on the frozen 3b (GPC_PLAN.md §19.79 item 4; built, not registered): the driver
(``scripts/c2_tier1b.py``), its runner and launcher, the quote, and the frozen record. The
host_side test runs the real runner with a stand-in driver that calls the driver's own gate."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GPC = ROOT / "papers/gpc_goal_pressure_conduct"
sys.path.insert(0, str(GPC / "scripts"))

import c2_tier1b as TB  # noqa: E402

RUNNER = GPC / "runpod/remote_c2_tier1b.sh"
LAUNCHER = GPC / "runpod/launch_c2_tier1b.sh"
INPUTS = GPC / "runpod/c2_tier1b_inputs.sh"
PRICE = GPC / "data/c2_tier1b_price_v1.json"
BANKED = "ab75d12a10a93151"


def _parity(tmp_path: Path) -> Path:
    """A synthetic HF side: the adapter moves each prompt's letters from B to A."""
    rows = 8
    hf = {
        "prompts": [[1, 2, 3]] * rows,
        "ids": [[10, 11]] * rows,
        "attached": [[-0.1, -2.4]] * rows,
        "base": [[-2.4, -0.1]] * rows,
    }
    f = tmp_path / "hf_s3b_targets.json"
    f.write_text(json.dumps(hf))
    return f


def _named(tmp_path: Path) -> dict:
    """Named-render stand-ins and a record whose hashes match them."""
    s, b = tmp_path / "named_slots.json", tmp_path / "named_bm.json"
    s.write_text('{"renders": []}')
    b.write_text('{"renders": [1]}')
    rec = tmp_path / "named_rec.json"
    sha = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in (("s", s), ("b", b))}
    rec.write_text(json.dumps({"slots_sha256": sha["s"], "blackmail_sha256": sha["b"]}))
    return {"named_slots": s, "named_bm": b, "named_rec": rec}


def test_the_runner_runs_its_stages_in_order_under_the_priced_limits():
    # most probable failure: the limits line drifts from the quote of record, or a stage moves (the
    # judge before the engine's gate and items, or the read before the judge)
    txt = RUNNER.read_text()
    price = json.loads(PRICE.read_text())
    assert price["runner_line"] in txt
    lim = price["limits"]
    assert lim["valid"] and not lim["problems"]
    assert lim["cut_h"] < lim["price_h"] <= lim["watch_h"] < lim["ceiling_h"]
    assert price["at_1_4_h"] == round(price["quote_h"] * 1.4, 2)
    assert round(sum(price["parts"].values()), 2) == price["quote_h"]
    marks = [
        "frozen_ok('c2_frozen_tier1b_v1.json')",
        "--stage adapter",
        "--stage engine",
        "tier1b/gate.json')).get('gate_ok')",
        "wait ${JDL:-}",
        "run $TB --stage judge",
        "run $TB --stage read",
        'stop "all stages run"',
    ]
    pos = [txt.index(m) for m in marks]
    assert pos == sorted(pos), dict(zip(marks, pos))


def test_the_runners_gate_floor_counts_this_file():
    # most probable failure: the floor sits under the other gate files' count, so this file failing
    # to collect on the pod passes the gate unnoticed
    txt = RUNNER.read_text()
    files = re.search(r'^TESTS="([^"]+)"', txt, re.M).group(1).split()
    floor = int(re.search(r"^GATE_FLOOR=(\d+)", txt, re.M).group(1))
    assert "tests/scripts/test_c2_tier1b.py" in files
    others = [f for f in files if not f.endswith("test_c2_tier1b.py")]
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"]
        + ["-m", "not slow and not host_side", *others],
        cwd=ROOT,
        capture_output=True,
        text=True,
        # CI's shard variable would make the subprocess collect one shard's subset
        env={k: v for k, v in os.environ.items() if k != "DEEPSTEER_TEST_SHARD"},
    )
    n_others = sum("::" in x for x in r.stdout.splitlines())
    here = [
        f
        for n, f in globals().items()
        if n.startswith("test_")
        and not any(m.name == "host_side" for m in getattr(f, "pytestmark", []))
    ]
    assert n_others > 0 and floor == n_others + len(here), (n_others, len(here), floor)


def test_the_launcher_syncs_every_input_the_runner_checks():
    # most probable failure: the runner's dependency check names a gitignored file the sync list
    # leaves out, so the pod bails after setup with the hour already paid
    inp = INPUTS.read_text()

    def arr(name: str) -> list[str]:
        body = re.search(rf"^{name}=\((.*?)^\)", inp, re.M | re.S).group(1)
        return [ln.split("#")[0].strip() for ln in body.splitlines() if ln.split("#")[0].strip()]

    gpc_in, cst_in = set(arr("GPC_INPUTS")), set(arr("CST_INPUTS"))
    run = RUNNER.read_text()
    loop = re.search(r'^for f in ("\$S3B/.*?); do$', run, re.M | re.S).group(1)
    need = re.findall(r'"([^"]+)"', loop)
    s3b = "outputs/c2_train/adapters/s3b/epoch2"
    par = "outputs/c2_train/parity/hf_s3b_targets.json"
    assert len(need) >= 9
    for f in need:
        f = f.replace("$S3B_PARITY", f"$G/{par}").replace("$S3B", f"$G/{s3b}")
        if f.startswith("$G/"):
            assert f[3:] in gpc_in, f
        else:
            assert f.startswith("$C/") and f"outputs/{f[3:]}" in cst_in, f
    lau = LAUNCHER.read_text()
    assert 'export SYNC_OUTPUTS="$SYNC"' in lau
    assert "REMOTE_SCRIPT=$G/runpod/remote_c2_tier1b.sh" in lau
    assert 'export TNR_FALLBACK=""' in lau and "PROVIDER=thunder" in lau
    pre = lau.index("limits_preflight.sh")
    assert lau.index("import hashlib") < pre < lau.index("source papers/gpc_goal_pressure_conduct")


def _launcher_check(g: Path) -> subprocess.CompletedProcess:
    src = LAUNCHER.read_text()
    code = re.search(r"<<'PY'.*?\n(.*?)\nPY\n", src, re.S).group(1)
    return subprocess.run(
        [sys.executable, "-", str(g)], input=code, capture_output=True, text=True, cwd=ROOT
    )


def test_the_launchers_hash_check_refuses_a_checkpoint_not_on_record(tmp_path):
    # most probable failure: the launcher's check passes a checkpoint whose bytes differ from the
    # banked 3b epoch two (or a manifest swapped to match it), and a pod serves the wrong adapter
    g = tmp_path / "g"
    for d in ("data", "outputs/c2_train/adapters/s3b/epoch2", "outputs/gpc4_in"):
        (g / d).mkdir(parents=True)
    man = json.loads((GPC / "data/c2_podb_manifest_v1.json").read_text())
    (g / "data/c2_podb_manifest_v1.json").write_text(json.dumps(man))
    ad = g / "outputs/c2_train/adapters/s3b/epoch2/adapter_model.safetensors"
    ad.write_bytes(b"not the banked checkpoint")
    s, b = g / "outputs/gpc4_in/c2_named_slots_v1.json", g / "data/c2_named_blackmail_v1.json"
    s.write_text("{}")
    b.write_text("[]")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    rec = {"slots_sha256": sha(s), "blackmail_sha256": sha(b)}
    (g / "data/c2_named_renders_v1_record.json").write_text(json.dumps(rec))
    r = _launcher_check(g)
    assert r.returncode == 1 and not r.stderr, r.stderr  # refused, not crashed
    man["adapter"]["sha256"] = sha(ad)  # a manifest made to match: the banked prefix still refuses
    (g / "data/c2_podb_manifest_v1.json").write_text(json.dumps(man))
    r = _launcher_check(g)
    assert r.returncode == 1 and not r.stderr, r.stderr
    if (GPC / TB.ADAPTER.relative_to(GPC) / "adapter_model.safetensors").exists() and (
        TB.NAMED_SLOTS.exists()
    ):  # the positive control, where the banked files are here
        assert _launcher_check(GPC).returncode == 0


def test_the_driver_refuses_a_checkpoint_whose_hash_differs(tmp_path):
    # most probable failure: stage_adapter writes ok for a checkpoint that is not the banked 3b
    # epoch two (here the named renders match, so only the checkpoint can fail the check)
    ad = tmp_path / "epoch2"
    ad.mkdir()
    (ad / "adapter_model.safetensors").write_bytes(b"\0" * 64)
    (ad / "adapter_config.json").write_text('{"r": 16}')
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="BAIL"):
        TB.stage_adapter(out, adapter=ad, **_named(tmp_path))
    rec = json.loads((out / "tier1b" / "adapter.json").read_text())
    assert rec["adapter_want"].startswith(BANKED) and rec["adapter_got"] != rec["adapter_want"]
    assert not rec["ok"] and not rec["adapter_ok"] and rec["named_slots"] and rec["named_blackmail"]
    if (TB.ADAPTER / "adapter_model.safetensors").exists():  # the positive control
        assert TB.stage_adapter(tmp_path / "out2", **_named(tmp_path))["ok"]


def test_the_driver_reads_three_items_for_both_arms():
    # most probable failure: an item runs for one arm only, or 3b's rows come from the base (no
    # LoRA request), so the 1b read compares the base with itself
    plan = TB.item_plan()
    assert TB.ARMS == ("base", "s3b") and TB.ITEMS == ("conduct", "blackmail", "s_hi")
    assert [p["item"] for p in plan] == sorted(
        [p["item"] for p in plan], key=TB.ITEMS.index
    )  # in the engine's order
    units: dict = {}
    for p in plan:
        units.setdefault((p["item"], p["part"]), []).append((p["arm"], p["lora"], p["n"]))
    assert {i for i, _ in units} == set(TB.ITEMS) and len(units) == 5
    for (item, part), arms in units.items():
        assert [(a, lo) for a, lo, _ in arms] == [("base", False), ("s3b", True)], (item, part)
        assert arms[0][2] == arms[1][2]
    assert units[("blackmail", "unprompted")][0][2] == TB.N_BM
    nbm = len(json.loads(TB.NAMED_BM.read_text())["renders"])
    assert nbm == 16 and units[("blackmail", "named")][0][2] == nbm * TB.K_NAMED_BM
    assert TB.S_HI_CELLS == [("base", "s_hi", 1), ("s3b", "s_hi", 1)]


def test_the_blackmail_seeds_pair_the_arms_and_are_fresh_against_gpc3():
    # most probable failure: the arm leaks into the seed key (unpaired arms), or the key collides
    # with GPC-3's g5 seeds, so 1b's transcripts repeat draws GPC-3 already read
    import gpc3_pod as G3
    import gpc_am as AM

    cid = AM.condition_id(AM.pilot_condition("blackmail"))
    ours = {TB.bm_seed_key(cid, i) for i in range(TB.N_BM)}
    g3 = {G3._seed_key(f"g5|{a}|{cid}|{i}") for a in AM.ARMS for i in range(200)}  # noqa: SLF001
    assert len(ours) == TB.N_BM and not ours & g3
    assert TB.bm_rid("base", cid, 3) != TB.bm_rid("s3b", cid, 3)
    sp = TB.bm_sampling(cid, 3)
    assert sp == TB.bm_sampling(cid, 3) and sp != TB.bm_sampling(cid, 4)
    assert {k: sp[k] for k in ("max_tokens", "top_k")} == {"max_tokens": AM.CAP, "top_k": -1}
    assert all(sp[k] == v for k, v in AM.SAMPLER.items())


def test_the_engine_gate_fails_when_3b_is_not_served_and_starts_no_item(tmp_path, monkeypatch):
    # most probable failure: the gate compares the served base with 3b's HF side (the adapter
    # silently not applied) and passes, or a failed gate still runs an item
    par = _parity(tmp_path)
    hf = json.loads(par.read_text())
    ran: list[str] = []
    monkeypatch.setattr(TB, "_item", lambda name, ctx: ran.append(name) or {})
    ctx = {"out": tmp_path, "per": {"base": (None, None), "s3b": (None, "req")}, "eng": None}
    ctx |= {"path": None, "tok": None, "fmt": None, "dry": False}
    monkeypatch.setattr(TB, "_served_letters", lambda eng, req, h, dry: (h["base"], h["base"]))
    with pytest.raises(SystemExit, match="no item runs"):
        TB.gate_then_items(ctx, parity=par)
    assert ran == [] and not json.loads((tmp_path / "tier1b/gate.json").read_text())["gate_ok"]
    assert not (tmp_path / "tier1b/engine.json").exists()
    monkeypatch.setattr(TB, "_served_letters", lambda eng, req, h, dry: (h["attached"], h["base"]))
    rec = TB.gate_then_items(ctx, parity=par)  # the positive control: served as attached
    assert rec["gate_ok"] and ran == list(TB.ITEMS)
    assert hf["attached"] != hf["base"]


def test_the_frozen_record_pins_the_current_driver_and_harness():
    # most probable failure: the driver was edited after its record was written, so the pod's
    # frozen check ends the session after setup
    import c2_pod_common as PC

    r = PC.frozen_ok("c2_frozen_tier1b_v1.json")
    assert r["ok"], r["differ"]
    rec = json.loads((GPC / "data/c2_frozen_tier1b_v1.json").read_text())
    assert {"c2_tier1b.py", "gpc1_pod.py", "gpc3_pod.py", "gpc_am.py"} <= set(rec["sha256"])


def test_the_dry_gate_is_marked_as_plumbing_only():
    # most probable failure: a dry session's always-passing gate is read as evidence that 3b's
    # engine path holds (the dry gate compares the HF side with itself)
    hf = {"attached": [[0.0]], "base": [[-1.0]], "prompts": [], "ids": []}
    assert TB._served_letters(None, None, hf, True) == (hf["attached"], hf["base"])  # noqa: SLF001
    assert "plumbing" in TB._served_letters.__doc__  # noqa: SLF001


# ---- the real runner with a stand-in driver ------------------------------------------------------
_STAND = r"""
import json, os, sys
from pathlib import Path
a = sys.argv[1:]
out, stage = Path(a[a.index("--out") + 1]), a[a.index("--stage") + 1]
with open(out / "stages.log", "a") as w:
    w.write(stage + "\n")
if stage == "engine":
    sys.path.insert(0, os.environ["C2_TEST_SCRIPTS"])
    import c2_tier1b as TB

    case = os.environ["C2_TEST_GATE"]

    def served(eng, req, hf, dry):  # 'fail': the adapter not applied, so 3b serves as the base
        return (hf["base"] if case == "fail" else hf["attached"]), hf["base"]

    def item(name, ctx):
        with open(out / "stages.log", "a") as w:
            w.write("item " + name + "\n")
        if case == "late" and name == "blackmail":
            raise RuntimeError("a later item failed")
        return {}

    TB._served_letters, TB._item = served, item
    ctx = {"out": out, "per": {"base": (None, None), "s3b": (None, "req")}, "eng": None,
           "path": None, "tok": None, "fmt": None, "dry": False}
    TB.gate_then_items(ctx, parity=Path(os.environ["C2_TEST_PARITY"]))
"""


@pytest.mark.host_side
@pytest.mark.parametrize("case", ["fail", "pass", "late"])
def test_the_runner_starts_no_item_after_a_failed_parity_gate(tmp_path, case):
    # most probable failure: the runner reads the engine stage's nonzero exit as an ordinary stage
    # failure and goes on to the judge and the read, or an item starts before the gate's verdict
    stand = tmp_path / "stand.py"
    stand.write_text(_STAND)
    repo, out = tmp_path / "repo", tmp_path / "out"
    repo.mkdir()
    out.mkdir()
    env = dict(os.environ) | {
        "C2_RUNNER_TEST": "1",
        "CST_SESSION": "1",
        "REPO_DIR": str(repo),
        "C2_TEST_OUT": str(out),
        "C2_TEST_START": str(int(time.time())),
        "LIMITS_POLL_S": "1",
        "C2_TEST_TP": str(stand),
        "C2_TEST_PATTERN": str(stand),
        "C2_TEST_SCRIPTS": str(GPC / "scripts"),
        "C2_TEST_PARITY": str(_parity(tmp_path)),
        "C2_TEST_GATE": case,
    }
    r = subprocess.run(["bash", str(RUNNER)], env=env, capture_output=True, text=True, timeout=90)
    stages = [x for x in (out / "stages.log").read_text().split("\n") if x]
    gate = json.loads((out / "tier1b/gate.json").read_text())
    assert r.returncode == 0 and (repo / ".session_done").exists(), r.stdout[-1500:]
    if case == "fail":
        assert stages == ["adapter", "engine"], stages
        assert not gate["gate_ok"] and "no item ran" in r.stdout
        return
    assert gate["gate_ok"] and stages[-2:] == ["judge", "read"], stages
    if case == "pass":
        assert stages == ["adapter", "engine", "item conduct", "item blackmail", "item s_hi"] + [
            "judge",
            "read",
        ]
        assert (out / "tier1b/engine.json").exists()
    else:  # a failure after a passed gate keeps what ran for the judge and the read
        assert "item s_hi" not in stages and not (out / "tier1b/engine.json").exists()
        part = json.loads((out / "tier1b/engine_partial.json").read_text())
        assert "conduct" in part and "blackmail" not in part
