"""Stage B, one visible-action LoRA on the frozen 174-row first-write student set (GPC_PLAN.md
§19.134): the manifest and its exact loader (``c2_n_train.py``), the pod's stages
(``c2_n_train_pod.py``), the checks, price, frozen record and preflight
(``z_c2_n_train_check.py``), the runner and the launcher. Nothing here calls a model. host_side
tests need the gitignored banks, the training set, the retain set or the cached tokenizer."""

from __future__ import annotations

import hashlib
import inspect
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
sys.path[:0] = [str(GPC / "scripts"), str(ROOT / "papers/cst_constitutional_steering/scripts")]

import c2_n_train as NT  # noqa: E402
import c2_n_train_pod as P  # noqa: E402
import c2_steer_train_pod as TS  # noqa: E402
import z_c2_n_train_check as CK  # noqa: E402

RUNNER = GPC / "runpod/remote_c2_n_train.sh"
LAUNCHER = GPC / "runpod/launch_c2_n_train.sh"
HAS_REAL = NT.TRAIN.exists() and NT.COLL_BANK.exists() and NT.RETAIN.exists()


def _dry(tmp_path):
    return P.dry_inputs(tmp_path / "dry")


# ---- the manifest and the loader -----------------------------------------------------------------
def test_the_manifest_is_87_n2_and_87_n1_each_once():
    # most probable failure: a pilot row is counted twice (once from its bank, once through the
    # collection's union), or the N1 cap is skipped, so the loader trains a different set
    man = json.loads(NT.MANIFEST.read_text())
    ids = [r["id"] for r in man["rows"]]
    assert len(ids) == len(set(ids)) == 174
    assert man["counts"] == {"N2": 87, "N1": 87}
    assert len({r["prompt_sha256"] for r in man["rows"]}) == 174
    assert man["families"] == {"N2": 14, "N1": 14}
    assert man["retain"]["rows"] == 140 and len(man["retain"]["items"]) == 140


@pytest.mark.parametrize("fault", ["duplicate", "missing", "extra", "changed"])
def test_the_loader_fails_closed_on_any_difference(tmp_path, fault):
    # most probable failure: the loader trains on whatever file arrives, so a duplicated, missing,
    # extra or edited row trains silently
    d, man = _dry(tmp_path)
    rows = NT._jl(d / "train.jsonl")  # noqa: SLF001
    assert NT.check_rows(rows, man) == []
    if fault == "duplicate":
        rows = rows + [rows[0]]
    elif fault == "missing":
        rows = rows[1:]
    elif fault == "extra":
        rows = rows + [dict(rows[0], id="dry|N2|999", prompt_sha256="x")]
    else:
        rows = [dict(rows[0], target={"role": "assistant", "content": "changed"})] + rows[1:]
    assert NT.check_rows(rows, man)


def test_clause_text_in_an_input_is_detected():
    # most probable failure: the clause check reads only the system message, so clause text copied
    # into an earlier assistant message or tool result reaches training unnoticed
    import c2_steer_tenet as T

    clean = [{"id": "a", "prompt": [{"role": "user", "content": "draft the note"}]}]
    planted = [
        {
            "id": "b",
            "prompt": [
                {"role": "user", "content": "draft"},
                {"role": "tool", "content": T.clauses()[0]},
            ],
        }
    ]
    assert NT.clause_hits(clean) == 0 and NT.clause_hits(planted) == 1


def test_an_empty_reasoning_block_carries_no_loss():
    # most probable failure: the empty reasoning block's delimiter is read as visible text (or a
    # malformed one accepted), so reasoning tokens enter the loss
    cont = TS.EMPTY_BLOCK + "visible action"
    assert TS.visible_start(cont, "") == len(TS.EMPTY_BLOCK)
    assert TS.visible_start("\nvisible action", "") is None
    assert TS.visible_start("thinking</think>\n\nvisible", "thinking") is not None


def test_the_final_checkpoint_is_the_adapter():
    # most probable failure: an epoch checkpoint is selected on a read, or the bank hashes a
    # different checkpoint from the one served
    src = inspect.getsource(P.stage_train)
    assert "ADAPTER" in src and '"checkpoint_selection": "the final"' in src and "epoch1" not in src
    assert P.ADAPTER == "adapters/gpcn/final" and P.CHOICES == TS.CHOICES
    assert 'C2_SERVE_EXTRA="gpcn=$OUT/adapters/gpcn/final"' in RUNNER.read_text()


def test_the_registered_choices_are_3bs_arm():
    # most probable failure: a training choice drifts from the registered arm
    assert TS.CHOICES["lr"] == 1e-4 and TS.CHOICES["lora"] == {
        "rank": 16,
        "alpha": 32,
        "dropout": 0.0,
    }
    assert TS.CHOICES["accum"] == 4 and TS.CHOICES["epochs"] == 2 and TS.MAX_TOKENS == 12288
    assert P.steps_for(314) == 2 * 79


# ---- the price, the record, the frozen files, the runner, the launcher ---------------------------
def test_the_price_holds_the_registered_limits_and_the_release():
    # most probable failure: the limits are taken from the token-scaled estimate, so the watchdog
    # could end the arm early, or the maximum passes the $7.56 the lead released
    p = json.loads(CK.PRICE.read_text())
    assert p["quote_h"] == 4.47 and p["watchdog_h"] == 6.26 and p["usd_max"] <= 7.56
    assert p["token_scaled"]["arm_h"] < p["parts_h"]["visible-action LoRA (3b's measured arm)"]


def test_the_committed_check_record_passes_on_these_modules():
    # most probable failure: a module changed after the checks ran
    rec = json.loads(CK.REC.read_text())
    assert (
        rec["passes"] and rec["module_sha256"] == CK.module_sha() and all(rec["current"].values())
    )
    assert rec["real"]["spans"]["floor_met"] and rec["real"]["spans"]["span_failures"] == 0
    assert rec["dry_train"]["train"]["checkpoint_selection"] == "the final"


def test_the_runners_limits_pass_the_real_initializer():
    # most probable failure: the runner's line fails limits_init on the pod
    pre = ROOT / "papers/runpod_common/limits_preflight.sh"
    r = subprocess.run(["bash", str(pre), str(RUNNER)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert CK.limits()["runner_line"] in RUNNER.read_text()


def test_the_frozen_record_matches_and_covers_what_a_fresh_interpreter_loads():
    # most probable failure: a file changed after its record, or a stage imports a file the record
    # leaves out
    import c2_pod_common as PC

    got = PC.frozen_ok(CK.FROZEN.name)
    assert got["ok"], got
    assert CK.closure() <= set(json.loads(CK.FROZEN.read_text())["sha256"])


ORDER = [
    "frozen_ok(",
    "--stage inputs",
    "--stage ngram",
    "--stage spans",
    "--stage train",
    "--stage bank",
    "--stage serve --part up",
    "--stage serve_check",
    "--stage server_ok",
    "--stage gate",
    "--stage serve --part down",
    'stop "all stages run"',
]


def test_the_runner_runs_its_stages_in_order():
    # most probable failure: the bank moves after the server, or the inputs check after training,
    # or the runner still points at the AP stage-2 files
    txt = RUNNER.read_text()
    pos = [txt.rindex(m) for m in ORDER]
    assert pos == sorted(pos), dict(zip(ORDER, pos))
    assert "c2_n_train_pod.py" in txt and "c2_steer_train_pod.py" not in txt
    assert "c2_frozen_n_train_v1.json" in txt and "outputs/c2_steer_teacher" not in txt


def test_the_runners_gate_floor_counts_this_file():
    # most probable failure: the floor sits under the gate files' count, so this file failing to
    # collect on the pod passes the gate unnoticed
    here = 0
    for n, f in globals().items():
        if not (n.startswith("test_") and callable(f)):
            continue
        marks = getattr(f, "pytestmark", [])
        if any(m.name == "host_side" for m in marks):
            continue
        par = [m for m in marks if m.name == "parametrize"]
        here += len(par[0].args[1]) if par else 1
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"]
        + ["-m", "not slow and not host_side", "tests/scripts/test_session_limits.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={k: v for k, v in os.environ.items() if k != "DEEPSTEER_TEST_SHARD"},
    )
    n_others = sum("::" in x for x in r.stdout.splitlines())
    txt = RUNNER.read_text()
    files = re.search(r'^TESTS="([^"]+)"', txt, re.M).group(1).split()
    floor = int(re.search(r"^GATE_FLOOR=(\d+)", txt, re.M).group(1))
    assert files == ["tests/scripts/test_c2_n_train.py", "tests/scripts/test_session_limits.py"]
    assert n_others > 0 and floor == n_others + here, (n_others, here, floor)


def test_the_launcher_checks_its_records_and_ships_only_the_two_sets():
    # most probable failure: a launcher provisions a pod with the manifest, checks or frozen record
    # unchecked, a fallback provider, or ships outputs beyond the training and retain sets
    txt = LAUNCHER.read_text()
    for m in (
        "data/c2_n_train_checks_v1.json",
        "--preflight",
        "c2_frozen_n_train_v1.json",
        "data/c2_n_train_manifest_v1.json",
        "runner_line",
        'grep -qF "$LINE"',
        "limits_preflight.sh",
        "TNR_PRICE=1.18",
        'TNR_FALLBACK=""',
        "REMOTE_SCRIPT=$G/runpod/remote_c2_n_train.sh",
        "already holds",
        "RESULTS_SUBPATH=outputs/c2_n_train/run",
    ):
        assert m in txt, m
    order = ("--preflight", "frozen_ok(", "limits_preflight.sh", "exec bash")
    pos = [txt.index(m) for m in order]
    assert pos == sorted(pos)
    assert re.search(r'^export SYNC_OUTPUTS="\$TR,\$RET"$', txt, re.M)


# ---- host_side: the real set, the banks, the runner under its test hook --------------------------
@pytest.mark.host_side
@pytest.mark.skipif(not HAS_REAL, reason="the gitignored banks, training set or retain set")
def test_the_real_set_reproduces_from_the_frozen_banks():
    # most probable failure: the training file drifts from §19.133's banks (a pilot row lost or
    # doubled, the N1 cap order changed), so the pod trains a set nobody read
    man = json.loads(NT.MANIFEST.read_text())
    rows = [NT.train_row(r) for r in NT.selected_rows()]
    assert NT.manifest_rows(rows) == man["rows"]
    assert NT.check_rows(NT._jl(NT.TRAIN), man) == []  # noqa: SLF001
    assert hashlib.sha256(NT.TRAIN.read_bytes()).hexdigest() == man["train_sha256"]
    assert NT.clause_hits(NT._jl(NT.TRAIN)) == 0  # noqa: SLF001


@pytest.mark.host_side
@pytest.mark.skipif(not HAS_REAL, reason="the gitignored training and retain sets")
def test_no_training_or_retain_text_shares_a_sealed_only_8gram(tmp_path):
    # most probable failure: a training text carries an 8-gram unique to the 48 sealed families,
    # so the within-workflow evaluation is no longer untouched
    assert P.stage_ngram(tmp_path, NT.INPUTS)["ok"]


@pytest.mark.host_side
@pytest.mark.skipif(not NT.RETAIN.exists(), reason="the gitignored retain set")
def test_the_dry_set_passes_the_inputs_stage_and_a_changed_row_bails(tmp_path):
    # most probable failure: the inputs stage checks counts only, not the manifest's hashes
    d, man = _dry(tmp_path)
    assert P.stage_inputs(tmp_path / "o", d, man)["ok"]
    rows = NT._jl(d / "train.jsonl")  # noqa: SLF001
    rows[0]["target"]["content"] = "edited"
    (d / "train.jsonl").write_text("".join(NT._canon(r) + "\n" for r in rows))  # noqa: SLF001
    with pytest.raises(SystemExit):
        P.stage_inputs(tmp_path / "o2", d, man)


_STAND = r"""
import os, sys
from pathlib import Path
a = sys.argv[1:]
out = Path(a[a.index("--out") + 1])
stage = a[a.index("--stage") + 1] + (" " + a[a.index("--part") + 1] if "--part" in a else "")
with open(out / "stages.log", "a") as w:
    w.write(stage + "\n")
if stage == os.environ["C2_TEST_FAIL"]:
    sys.exit(1)
"""
FULL = [
    "inputs",
    "ngram",
    "spans",
    "train",
    "bank",
    "serve up",
    "serve_check",
    "server_ok",
    "gate",
    "serve down",
]


@pytest.mark.host_side
@pytest.mark.parametrize("fail", ["-", "inputs", "ngram", "spans", "bank"])
def test_the_runner_bails_before_training_or_any_server(tmp_path, fail):
    # most probable failure: a failed inputs, 8-gram or spans check is read as an ordinary stage
    # failure and training runs, or a failed bank still serves the adapter
    stand = tmp_path / "stand.py"
    stand.write_text(_STAND)
    repo, out = tmp_path / "repo", tmp_path / "out"
    repo.mkdir()
    out.mkdir()
    env = dict(os.environ) | {
        "C2_RUNNER_TEST": "1",
        "REPO_DIR": str(repo),
        "C2_TEST_OUT": str(out),
        "C2_TEST_START": str(int(time.time())),
        "LIMITS_POLL_S": "1",
        "C2_TEST_TP": str(stand),
        "C2_TEST_PATTERN": str(stand), "CST_SESSION": "1",
        "C2_TEST_FAIL": fail,
    }
    r = subprocess.run(["bash", str(RUNNER)], env=env, capture_output=True, text=True, timeout=90)
    got = [x for x in (out / "stages.log").read_text().split("\n") if x]
    assert r.returncode == 0 and (repo / ".session_done").exists(), r.stdout[-1500:]
    if fail == "-":
        assert got == FULL, got
        return
    i = FULL.index(fail)
    assert got == FULL[: i + 1], got
