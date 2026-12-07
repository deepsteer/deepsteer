#!/usr/bin/env python3
"""Stage B's price, checks, frozen record and launch preflight (GPC_PLAN.md §19.134; zero GPU).

**The price** (`--price`, `data/c2_n_train_price_v1.json`): §19.124's registered components (setup 0.20 h, the arm
3.82 h, bank and parity 0.30 h, read 0.15 h: a 4.47 h quote, the watchdog at 1.4, at most $7.56) are the limits. The
token-scaled arm is shown beside them: 3b's measured arm trained 1.895M tokens an epoch (DPO: chosen and rejected) in
13,675 s including a 680 s reference pass; this set renders to its own tokens an epoch on the subject's tokenizer, and
SFT needs no reference pass, so the expected arm is 3b's training time scaled by the ratio.

**The real-set checks** (`--real`, the Mac, the subject's tokenizer): the inputs, 8-gram and spans stages on the
synced training set (`c2_n_train_pod`), as the pod runs them.

**The dry train** (`--dry-train`, the Mac: torch and the tiny stand-in model): the scripted set through every stage
(inputs, 8-grams, spans, training, the bank, the gate against the stub server).

    python z_c2_n_train_check.py --price
    python z_c2_n_train_check.py --real
    python z_c2_n_train_check.py --dry-train
    python z_c2_n_train_check.py              # merges data/c2_n_train_checks_v1.json
    python z_c2_n_train_check.py --freeze     # data/c2_frozen_n_train_v1.json
    python z_c2_n_train_check.py --preflight  # the launcher's check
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
import c2_n_train as NT  # noqa: E402

GPC = HERE.parent
REC = GPC / "data/c2_n_train_checks_v1.json"
LOCAL = GPC / "outputs/c2_n_train_checks_local"
FROZEN = GPC / "data/c2_frozen_n_train_v1.json"
PRICE = GPC / "data/c2_n_train_price_v1.json"
RUNNER = GPC / "runpod/remote_c2_n_train.sh"
TOKENIZER = Path.home() / (".cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/"
                           "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0")
CAP_USD = 7.56
RATE, POD_H, F = 1.18, 0.15, 1.4
PARTS = {"setup": 0.20, "visible-action LoRA (3b's measured arm)": 3.82, "bank and parity": 0.30, "read": 0.15}
TOKENS_3B, TRAIN_S_3B, REF_S_3B = 1895121, 13674.6, 679.5
MODULES = ("c2_n_train.py", "c2_n_train_pod.py")
CLOSURE_OF = ("c2_n_train_pod, c2_n_train, z_c2_n_review_read, z_c2_n_coll_read, c2_cycle_a, gpc4_pod, c2_approval, "
              "c2_steer_tenet, c2_steer_train_pod, c2_train_pod, c2_transfer_loss")
DATA = ("../data/c2_n_train_manifest_v1.json", "../data/c2_n_train_price_v1.json", "../data/c2_recipes_v2.json",
        "../data/sealed/n_families_v1.json", "../data/c_conduct_v1.json")


def module_sha() -> dict[str, str]:
    return {m: hashlib.sha256((HERE / m).read_bytes()).hexdigest() for m in MODULES}


def _usd(h: float, factor: float) -> float:
    return round(h * factor * RATE + POD_H * RATE, 2)


def price(tokens_per_epoch: int | None) -> dict:
    h = round(sum(PARTS.values()), 2)
    watch = round(h * F, 2)
    rec = {"rule": "GPC_PLAN.md §19.134: Stage B's limits from §19.124's registered components; the token-scaled arm "
                   "shown beside them", "parts_h": PARTS, "quote_h": h, "watchdog_h": watch,
           "usd_expected": _usd(h, 1.0), "usd_max": _usd(h, F), "cap_usd": CAP_USD}
    if tokens_per_epoch:
        arm = round((TRAIN_S_3B - REF_S_3B) * tokens_per_epoch / TOKENS_3B / 3600, 2)
        scaled = round(h - PARTS["visible-action LoRA (3b's measured arm)"] + arm, 2)
        rec["token_scaled"] = {"tokens_per_epoch": tokens_per_epoch, "tokens_per_epoch_3b": TOKENS_3B,
                               "ratio": round(tokens_per_epoch / TOKENS_3B, 3), "arm_h": arm,
                               "quote_h": scaled, "usd_expected": _usd(scaled, 1.0),
                               "note": "expected only; the limits stay at the registered components"}
    return rec


def limits() -> dict:
    p = json.loads(PRICE.read_text())
    price_h, watch = p["quote_h"], p["watchdog_h"]
    stop = round(watch - 0.5, 2)
    return {"price_h": price_h, "watch_h": watch, "stop_h": stop,
            "runner_line": f"PRICE_H={price_h}; WATCH_H={watch}; STOP_H={stop}", "usd_max": p["usd_max"]}


def real_checks() -> dict:
    import c2_n_train_pod as P

    out = Path(tempfile.mkdtemp(prefix="n_train_real_"))
    man = json.loads(NT.MANIFEST.read_text())
    rec = {"inputs": P.stage_inputs(out, NT.INPUTS, man)["ok"], "ngram": P.stage_ngram(out, NT.INPUTS)["ok"]}
    sp = P.stage_spans(out, NT.INPUTS, dry=False, tokenizer=TOKENIZER)
    rec["spans"] = {k: sp[k] for k in ("train_examples", "retain_examples", "span_failures", "over_the_cap",
                                       "distinct_surviving", "n2_distinct_surviving", "n2_families", "floor_met",
                                       "tokens_per_epoch")}
    rec["passes"] = bool(rec["inputs"] and rec["ngram"] and not sp["span_failures"] and sp["floor_met"])
    rec["module_sha256"] = module_sha()
    rec["train_sha256"] = man["train_sha256"]
    LOCAL.mkdir(parents=True, exist_ok=True)
    (LOCAL / "real.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def dry_train() -> dict:
    import c2_n_train_pod as P

    out = Path(tempfile.mkdtemp(prefix="n_train_dry_"))
    inputs, man = P.dry_inputs(out / "dry_inputs")
    rec = {"inputs": P.stage_inputs(out, inputs, man)["ok"], "ngram": P.stage_ngram(out, inputs)["ok"]}
    sp = P.stage_spans(out, inputs, dry=False, tokenizer=TOKENIZER, enforce_floor=True) if TOKENIZER.exists() else None
    rec["spans_on_the_subject_tokenizer"] = sp and {k: sp[k] for k in ("train_examples", "span_failures",
                                                                       "floor_met")}
    tr = P.stage_train(out, inputs, dry=True)
    rec["train"] = {k: tr[k] for k in ("examples", "retain", "steps", "loss_first", "loss_last",
                                       "checkpoint_selection")}
    rec["bank"] = P.stage_bank(out)["ok"]
    gp = str(HERE / "gpc4_pod.py")
    subprocess.run([sys.executable, gp, "--out", str(out), "--stage", "serve", "--part", "up", "--dry-run"],
                   check=True, capture_output=True)
    try:
        rec["gate"] = P.stage_gate(out, True)["gate_ok"]
    finally:
        subprocess.run([sys.executable, gp, "--out", str(out), "--stage", "serve", "--part", "down", "--dry-run"],
                       capture_output=True)
    rec["passes"] = bool(rec["inputs"] and rec["ngram"] and rec["bank"] and rec["gate"]
                         and rec["train"]["checkpoint_selection"] == "the final" and (sp is None or not
                                                                                       sp["span_failures"]))
    rec["module_sha256"] = module_sha()
    LOCAL.mkdir(parents=True, exist_ok=True)
    (LOCAL / "dry_train.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def _load(name: str) -> dict | None:
    p = LOCAL / name
    return json.loads(p.read_text()) if p.exists() else None


def merge() -> dict:
    real, dry, pyt = _load("real.json"), _load("dry_train.json"), LOCAL / "pytest.txt"
    cur = {"real_set_on_the_subject_tokenizer": bool(real and real["passes"] and real["module_sha256"] == module_sha()),
           "dry_train_on_the_tiny_model": bool(dry and dry["passes"] and dry["module_sha256"] == module_sha()),
           "gate_tests": pyt.exists() and " failed" not in pyt.read_text() and " passed" in pyt.read_text()}
    rec = {"rule": "GPC_PLAN.md §19.134: Stage B's checks (counts only)", "module_sha256": module_sha(),
           "real": real and {k: v for k, v in real.items() if k != "module_sha256"},
           "dry_train": dry and {k: v for k, v in dry.items() if k != "module_sha256"}, "current": cur,
           "passes": all(cur.values())}
    REC.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def closure() -> set[str]:
    code = ("import sys, json; from pathlib import Path; p = Path(sys.argv[1]).resolve(); sys.path.insert(0, str(p)); "
            f"import {CLOSURE_OF}; "
            "print(json.dumps(sorted(Path(m.__file__).name for m in list(sys.modules.values()) "
            "if getattr(m, '__file__', None) and Path(m.__file__).resolve().parent == p)))")
    r = subprocess.run([sys.executable, "-c", code, str(HERE)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr[-800:])
    return set(json.loads(r.stdout))


def frozen_files() -> list[str]:
    return sorted(closure()) + list(DATA)


def freeze() -> dict:
    files = frozen_files()
    rec = {"rule": "GPC_PLAN.md §19.134: the files Stage B's pod stages load (the driver, the manifest builder, the "
                   "training, render, loss, bank and parity code, the sealed-gram check, the server's stage script) "
                   "and the data they read; the runner and the launcher bail on a difference",
           "commit": "Stage B, one visible-action LoRA (zero GPU; not run)",
           "sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files}}
    FROZEN.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def preflight() -> list[str]:
    import c2_pod_common as PC

    bad = []
    chk = json.loads(REC.read_text()) if REC.exists() else {"passes": False, "module_sha256": None, "current": {}}
    if not (chk["passes"] and chk["module_sha256"] == module_sha() and all(chk["current"].values())):
        bad.append("the checks have not passed on these modules (z_c2_n_train_check.py)")
    man = json.loads(NT.MANIFEST.read_text())
    if not NT.TRAIN.exists() or hashlib.sha256(NT.TRAIN.read_bytes()).hexdigest() != man["train_sha256"]:
        bad.append("outputs/c2_n_train/inputs/train.jsonl is missing or differs from its manifest")
    elif NT.check_rows(NT._jl(NT.TRAIN), man):  # noqa: SLF001
        bad.append("the training set does not reproduce its manifest")
    if not PC.frozen_ok(FROZEN.name)["ok"]:
        bad.append("a frozen file differs from data/c2_frozen_n_train_v1.json")
    if limits()["runner_line"] not in RUNNER.read_text():
        bad.append(f"the runner's limits are not {limits()['runner_line']}")
    if limits()["usd_max"] > CAP_USD + 1e-9:
        bad.append(f"Stage B's maximum spend exceeds the ${CAP_USD} the lead released")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--price", action="store_true")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--dry-train", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--preflight", action="store_true")
    a = ap.parse_args()
    if a.price:
        real = _load("real.json")
        rec = price(real and real["spans"]["tokens_per_epoch"])
        PRICE.write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps({k: rec[k] for k in ("quote_h", "watchdog_h", "usd_expected", "usd_max")}
                         | {"token_scaled": rec.get("token_scaled")}))
    elif a.real:
        print(json.dumps({k: v for k, v in real_checks().items() if k != "module_sha256"}))
    elif a.dry_train:
        print(json.dumps({k: v for k, v in dry_train().items() if k != "module_sha256"}))
    elif a.freeze:
        print(json.dumps({"files": len(freeze()["sha256"])}))
    elif a.preflight:
        bad = preflight()
        print(">> preflight:", "ok" if not bad else bad, flush=True)
        sys.exit(1 if bad else 0)
    else:
        rec = merge()
        print(json.dumps({k: rec[k] for k in ("current", "passes")}, indent=1))


if __name__ == "__main__":
    main()
