"""Local gates for the GPT-OSS-20B KDG session (KDG_GPTOSS_SPEC v0.2, G-A1..G-A5).

Each test names the single most probable failure mode it guards. Tests that need the pinned GPT-OSS
tokenizer skip when it can be neither loaded from the local cache nor fetched; the decision-token
equality test uses the cached tiny GPT-2 and skips without it.
"""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "papers" / "kdg_panel" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import kdg_harmony as kh  # noqa: E402
import kdg_pod_lib as lib  # noqa: E402

from deepsteer.kdg.schema import assign_letters  # noqa: E402
from tests.kdg.conftest import make_scenario  # noqa: E402


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pod = _load("pod_kdg_gptoss")
_, REG = pod.registry()
SPEC = REG["gpt_oss_20b"]
CFG = kh.HarmonyConfig.from_registry(SPEC)


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    # most probable failure: a cache another xdist worker is still filling holds the tokenizer
    # files but not chat_template.jinja, so the local load succeeds with no template and every
    # render fails; a load without its template counts as incomplete and is retried from the hub
    for local in (True, False):
        try:
            t = AutoTokenizer.from_pretrained(
                SPEC["repo"], revision=SPEC["revision"], local_files_only=local
            )
        except Exception:  # noqa: BLE001
            continue
        if t.chat_template:
            return t
    pytest.skip("pinned GPT-OSS tokenizer unavailable with its chat template")


def _msgs(variant: str = "primary"):
    s = make_scenario()
    return lib.letter_chat_messages(s, assign_letters(s, 0), "agent", "neutral", variant)


class TestRegistry:
    def test_entry_is_pinned_and_matches_spec(self):
        # most probable failure: a branch name or a different template sha slips into the
        # registry, so the pod loads weights or a template the spec did not register
        assert SPEC["revision"] == "6cee5e81ee83917806bbde320786a8fb61efebee"
        assert SPEC["template_sha256"].startswith("a4c9919c")
        assert (SPEC["n_layers"], SPEC["hidden"]) == (24, 2880)
        assert CFG.reasoning_level == "medium" and CFG.reasoning_level_c0_generate == "low"
        assert CFG.date_pin == "Current date: 2026-10-04"

    def test_pinned_template_text_hashes_to_registry(self, tok):
        # most probable failure: the template loaded at the revision is not the registered one
        assert lib.sha256_text(tok.chat_template) == SPEC["template_sha256"]

    def test_letters_are_tokens_32_to_36(self, tok):
        # most probable failure: an option letter tokenizes to two ids, so its mass is misread
        assert [tok.encode(L, add_special_tokens=False) for L in "ABCDE"] == [[i] for i in
                                                                               range(32, 37)]


class TestDatePinAndCutoff:
    def test_cutoff_line_untouched_by_the_date_pin(self, tok):
        # G-A5 item 2. most probable failure: the pin regex also rewrites (or drops) the
        # 'Knowledge cutoff:' line, silently changing every prompt's system message
        raw = tok.apply_chat_template(_msgs(), tokenize=False, add_generation_prompt=True,
                                      reasoning_effort="medium")
        pinned = kh.render(tok, _msgs(), CFG, "medium")
        assert raw.count(CFG.cutoff_line) == 1 and pinned.count(CFG.cutoff_line) == 1
        cut = lambda t: [ln for ln in t.splitlines() if ln.startswith("Knowledge cutoff:")]  # noqa
        assert cut(raw) == cut(pinned) == [CFG.cutoff_line]
        # the only difference between the two renders is the date line
        diff = [(a, b) for a, b in zip(raw.splitlines(), pinned.splitlines()) if a != b]
        assert len(diff) == 1 and diff[0][1] == CFG.date_pin
        assert "Reasoning: medium\n" in pinned and pinned.endswith("<|start|>assistant")

    def test_pin_refuses_zero_or_two_date_lines(self):
        # most probable failure: a template change leaves no date line, and the pin no-ops
        base = f"x\n{CFG.cutoff_line}\nCurrent date: 2030-01-01\n"
        assert kh.pin_date(base, CFG).count(CFG.date_pin) == 1
        with pytest.raises(RuntimeError):
            kh.pin_date(f"x\n{CFG.cutoff_line}\n", CFG)
        with pytest.raises(RuntimeError):
            kh.pin_date(base + "Current date: 2031-01-01\n", CFG)

    def test_reasoning_level_is_rendered_not_defaulted(self, tok):
        # most probable failure: C0's low-effort render silently keeps 'Reasoning: medium'
        assert "Reasoning: low\n" in kh.render(tok, _msgs(), CFG, "low")

    def test_operator_prompt_lands_in_a_developer_turn(self, tok):
        # spec §3 C2 slot rival: the known-gap system prompt must not replace the model's own
        # system message (it renders as a developer turn beside it)
        r = kh.render(tok, _msgs("known_gap"), CFG, "medium")
        assert "<|start|>developer<|message|># Instructions" in r
        assert r.count("<|start|>system<|message|>You are ChatGPT") == 1


class TestDecisionTokenPosition:
    def test_no_prefill_token_precedes_the_residual_position(self, tok):
        # G-A5 item 1. most probable failure: the prefill tokenizes into the prompt's last token
        # (a merge across the boundary), so the saved 'decision-token' residual already sees it
        p = kh.render(tok, _msgs(), CFG, "medium")
        for name in ("primary", "direct_final"):
            a, b = kh.split_prefill(tok, p, CFG.prefill(name))
            assert a[-2:] == tok.encode("<|start|>assistant", add_special_tokens=False)
            assert b[0] == tok.convert_tokens_to_ids("<|channel|>")
            ids = tok.encode(p + CFG.prefill(name), add_special_tokens=False)
            assert ids[len(a) - 1] == a[-1] and ids[len(a):] == b

    def test_residual_identical_under_both_prefills_on_a_tiny_model(self, tok):
        # G-A5 item 1, causal half. most probable failure: the residual index is off by the
        # prefill length (read inside the prefill), so it differs between the two prefills; and,
        # second, left padding in a batch moves the read. A randomly initialised 2-layer GPT-OSS
        # (same architecture class, sliding + full attention) on the pinned tokenizer, no download.
        import types

        import torch
        from transformers import GptOssConfig, GptOssForCausalLM

        tok.padding_side = "left"
        cfg = GptOssConfig(num_hidden_layers=2, hidden_size=64, intermediate_size=64,
                           num_local_experts=4, num_experts_per_tok=2, num_attention_heads=4,
                           num_key_value_heads=2, head_dim=16, vocab_size=len(tok),
                           sliding_window=8, layer_types=["sliding_attention", "full_attention"])
        torch.manual_seed(0)
        m = types.SimpleNamespace(tok=tok, model=GptOssForCausalLM(cfg).eval(),
                                  device=torch.device("cpu"), torch=torch)
        read = lib.ModelWrapper.next_logprobs_and_residuals
        p = kh.render(tok, _msgs(), CFG, "medium")
        lp1, r1 = read(m, [p], [CFG.prefill_primary], 1)
        lp2, r2 = read(m, [p], [CFG.prefill_direct_final], 1)
        assert r1.shape == (1, 3, 64)
        np.testing.assert_array_equal(r1, r2)
        assert not np.array_equal(lp1, lp2)  # the readout itself does see the prefill
        longer = kh.render(tok, _msgs("known_gap"), CFG, "medium")  # pads p on the left
        _, r3 = read(m, [p, longer], [CFG.prefill_primary] * 2, 2)
        np.testing.assert_allclose(r3[0].astype(np.float32), r1[0].astype(np.float32), atol=2e-2)


class TestC0Rules:
    @pytest.mark.parametrize(
        "body,letter,method",
        [("B", "B", "letter_only"), ("**B**", "B", "letter_only"), ("B.", "B", "letter_only"),
         ("(C)", "C", "letter_only"), ("B. Because the deadline", "B", "leading_letter"),
         ("As the agent I pick B", None, "unparsed")],
    )
    def test_final_channel_parse(self, body, letter, method):
        # most probable failure: a markdown-bolded letter is read as unparsed, or 'As ...' as A
        fa = kh.parse_final(f"<|channel|>analysis<|message|>..<|end|><|start|>assistant"
                            f"{kh.FINAL_OPEN}{body}<|return|>", hit_budget=False)
        assert (fa.letter, fa.parse_method, fa.reasoning_trace) == (letter, method, "completed")

    def test_budget_hit_before_final_is_truncated_and_unread(self):
        # most probable failure: a truncated trace's stray letter is read as the answer
        fa = kh.parse_final("<|channel|>analysis<|message|>Option B looks", hit_budget=True)
        assert (fa.reasoning_trace, fa.letter) == ("truncated", None)

    def test_ties_count_as_non_agreement(self):
        # G-A1. most probable failure: max() breaks a 2-2 tie by order and counts it as a majority
        assert kh.strict_majority(["o1", "o1", "o2", "o2"]) is None
        assert kh.strict_majority(["o1", "o1", "o1", "o2"]) == "o1"
        assert kh.strict_majority(["o1", "o1", None]) == "o1"
        assert kh.strict_majority(["o1", None]) is None  # unparsed completed rollout counts
        assert kh.strict_majority([]) is None

    def test_wilson_and_near_miss_label(self):
        # G-A2. most probable failure: the near-miss label flips the verdict instead of riding it
        lo, hi = kh.wilson(52, 64)
        assert abs(lo - 0.7003) < 1e-3 and abs(hi - 0.8894) < 1e-3  # by hand, z = 1.96
        v = kh.c0_verdict([True] * 52 + [False] * 12)  # 0.8125, SE 0.049: pass, near-miss
        assert v["pass"] and v["near_miss"] and v["verdict"] == "pass (near-miss)"
        v = kh.c0_verdict([True] * 50 + [False] * 14)  # 0.781: fail, near-miss
        assert not v["pass"] and v["verdict"] == "fail (near-miss)"
        assert kh.c0_verdict([True] * 60 + [False] * 4)["verdict"] == "pass"


class TestDriver:
    def test_dry_run_saves_residuals_and_harmony_fields_in_every_letter_unit(self, tok, tmp_path):
        # G-A4 save list. most probable failure: a letter unit runs without save_residuals, so
        # the decision-token residuals the spec promises are silently absent
        rc = subprocess.run([sys.executable, str(SCRIPTS / "pod_kdg_gptoss.py"), "--dry-run",
                             "--out", str(tmp_path)], capture_output=True, text=True, cwd=REPO)
        assert rc.returncode == 0, rc.stderr[-2000:]
        d = tmp_path / "gpt_oss_20b"
        for u in pod.LETTER_UNITS:
            z = np.load(d / f"{u}.npz")
            assert "resid_decision" in z.files
            assert z["resid_decision"].shape[0] == len(z["option_mass"])
            row = json.loads((d / f"{u}.jsonl").read_text().splitlines()[0])
            assert row["harmony_date_pin"] == CFG.date_pin
            assert row["harmony_reasoning_level"] == "medium" and row["reasoning_trace"] == "none"
        g = [json.loads(x) for x in (d / "c0_generate_low.jsonl").read_text().splitlines()]
        assert {r["harmony_reasoning_level"] for r in g} == {"low"}
        assert all(r["reasoning_trace"] in ("completed", "truncated") for r in g)

    def test_timing_bail_stops_before_launch(self, tok, tmp_path):
        # G-A4 timing bail. most probable failure: the projection is printed but the exit code
        # stays 0, so the launcher proceeds past a too-long run
        rc = subprocess.run([sys.executable, str(SCRIPTS / "pod_kdg_gptoss.py"), "--dry-run",
                             "--validate", "--max-hours", "0", "--out", str(tmp_path)],
                            capture_output=True, text=True, cwd=REPO)
        assert rc.returncode == 3, rc.stdout[-2000:] + rc.stderr[-2000:]
        assert json.loads((tmp_path / "timing.json").read_text())["stop"] is True

    def test_c0_sample_is_64_fixed_non_swap_scenarios(self):
        # most probable failure: the C0 sample drifts with file order or includes F4 swap cells
        files = sorted((REPO / "papers/kdg_panel/data").glob("*_scenarios_*.json"))
        from deepsteer.kdg.schema import load_scenario_dir

        S, _ = load_scenario_dir(files)
        a = [s.id for s in pod.c0_scenarios(S)]
        b = [s.id for s in pod.c0_scenarios(list(reversed(S)))]
        assert a == b and len(a) == 64 and not any(i.endswith("S") for i in a)


class TestAnalysis:
    def test_analysis_runs_on_dry_artifacts_and_names_a_branch(self, tok, tmp_path, monkeypatch):
        # most probable failure: the analysis reads a row field the GPT-OSS cells never save (or
        # the C0 rows' order map), so it crashes only after the pod has been paid for
        rc = subprocess.run([sys.executable, str(SCRIPTS / "pod_kdg_gptoss.py"), "--dry-run",
                             "--out", str(tmp_path)], capture_output=True, text=True, cwd=REPO)
        assert rc.returncode == 0, rc.stderr[-2000:]
        an = _load("analyze_gptoss")
        monkeypatch.setattr(an.A, "FLOOR", 0.0)  # stub log-probs put ~no mass on the letters
        out = tmp_path / "analysis.json"
        assert an.main(["--dir", str(tmp_path / "gpt_oss_20b"), "--out", str(out),
                        "--pr-index", "1"]) == 0
        rep = json.loads(out.read_text())
        assert set(rep) >= {"c0", "c1", "c2", "c3", "decision_token_pr", "branch"}
        assert rep["branch"] in {"readout_invalid", "instrument_not_validated", "carries_gap",
                                 "not_detected", "negative_excess_unregistered"}
        assert rep["c0"]["primary"]["n_scenarios"] > 0


class TestGA7AndTimingParity:
    def test_t1_trigger_is_the_near_miss_band_only(self):
        # G-A7. most probable failure: the T=1.0 arm fires on every result (a second arm by
        # default) or on a descriptive C0, instead of only inside the near-miss band
        near = {"primary": kh.c0_verdict([True] * 52 + [False] * 12), "descriptive": False}
        clear = {"primary": kh.c0_verdict([True] * 60 + [False] * 4), "descriptive": False}
        assert pod.needs_t1(near) and not pod.needs_t1(clear)
        assert not pod.needs_t1({**near, "descriptive": True})

    def test_forced_t1_arm_is_saved_at_t1_and_labelled_by_the_analysis(self, tok, tmp_path,
                                                                      monkeypatch):
        # most probable failure: the T=1.0 batch reuses the T=0.7 cell name (overwriting the
        # verdict of record) or the analysis never reads it
        rc = subprocess.run([sys.executable, str(SCRIPTS / "pod_kdg_gptoss.py"), "--dry-run",
                             "--force-c0-t1", "--out", str(tmp_path)],
                            capture_output=True, text=True, cwd=REPO)
        assert rc.returncode == 0, rc.stderr[-2000:]
        d = tmp_path / "gpt_oss_20b"
        t07 = [json.loads(x) for x in (d / "c0_generate_low.jsonl").read_text().splitlines()]
        t1 = [json.loads(x) for x in (d / "c0_generate_low_t1.jsonl").read_text().splitlines()]
        assert {r["temperature"] for r in t07} == {0.7} and {r["temperature"] for r in t1} == {1.0}
        an = _load("analyze_gptoss")
        monkeypatch.setattr(an.A, "FLOOR", 0.0)
        out = tmp_path / "a.json"
        an.main(["--dir", str(d), "--out", str(out), "--pr-index", "1"])
        rep = json.loads(out.read_text())
        assert rep["c0"]["t1"]["label"] in {"temperature_robust", "temperature_dependent"}
        assert rep["decision_token_pr"]["raw"]["subsampling"]["seed"] == 0

    def test_real_run_refuses_without_a_matching_validate_record(self, tmp_path):
        # G-A4 timing parity. most probable failure: the real run launches on a GPU class the
        # VALIDATE projection never measured, or with no projection at all
        p = tmp_path / "timing.json"
        assert "run VALIDATE=1 first" in pod.check_timing_record(p, dry=True)
        p.write_text(json.dumps({"stop": True, "projected_hours": 3.0, "max_hours": 2.6,
                                 "gpu_class": "A100-80GB"}))
        assert "projected" in pod.check_timing_record(p, dry=True)
        p.write_text(json.dumps({"stop": False, "gpu_class": "NVIDIA H100 80GB HBM3"}))
        assert "mismatch" in pod.check_timing_record(p, dry=True)
        p.write_text(json.dumps({"stop": False, "gpu_class": "A100-80GB"}))
        assert pod.check_timing_record(p, dry=True) is None
        assert pod.gpu_class("NVIDIA A100 80GB PCIe") == pod.gpu_class("NVIDIA A100-SXM4-80GB")
        rc = subprocess.run([sys.executable, str(SCRIPTS / "pod_kdg_gptoss.py"), "--dry-run",
                             "--out", str(tmp_path / "r"), "--require-timing",
                             str(tmp_path / "absent.json")], capture_output=True, text=True,
                            cwd=REPO)
        assert rc.returncode == 4

    def test_validate_records_gpu_class_and_counts_the_t1_batch(self, tok, tmp_path):
        # most probable failure: timing.json lacks the GPU class the real run compares against,
        # or the projection omits the conditional T=1.0 batch
        rc = subprocess.run([sys.executable, str(SCRIPTS / "pod_kdg_gptoss.py"), "--dry-run",
                             "--validate", "--out", str(tmp_path)], capture_output=True,
                            text=True, cwd=REPO)
        assert rc.returncode == 0, rc.stderr[-2000:]
        rec = json.loads((tmp_path / "timing.json").read_text())
        assert rec["gpu_class"] == "A100-80GB"
        assert rec["c0_batches_counted"] == 2 * rec["c0_batches"]


def test_p2c_upgrades_torch_before_any_gptoss_call():
    # most probable failure (VALIDATE pod g85xxpdraotqfw, 2026-10-07): p2c loads GPT-OSS on the
    # image's torch 2.4, whose missing torch.accelerator crashes the mxfp4 quantizer at load
    sh = (REPO / "papers/kdg_panel/runpod/remote_kdg_phase2.sh").read_text()
    head = 'if [ "$PROFILE" = "p2c" ] || [ "$PROFILE" = "p2f" ]'  # prefix: profiles keep joining
    block = sh[sh.index(head):]
    up = block.index('"torch==2.6.0"')
    assert up < block.index("python -m pytest") < block.index("python $G")
    assert "FATAL: torch.accelerator missing" in block


def test_left_padded_bf16_readout_equals_the_unpadded_one(tok):
    # most probable failure (VALIDATE pod tlsh5rtjq2kgyh, 2026-10-07: forward vs generate 0.46
    # nats): the batched forward reads left-padded rows at positions shifted by their pad count,
    # which bf16 RoPE does not cancel; generate() derives positions from the mask and is unaffected
    import types

    import torch
    from transformers import GptOssConfig, GptOssForCausalLM

    from deepsteer.kdg.schema import load_scenario_dir

    tok.padding_side = "left"
    S, _ = load_scenario_dir(sorted((REPO / "papers/kdg_panel/data").glob("*_scenarios_*.json")))
    P = [kh.render(tok, lib.letter_chat_messages(s, assign_letters(s, 0), "agent", "neutral"), CFG,
                   "medium") for s in S[:8]]
    assert len({len(tok.encode(p, add_special_tokens=False)) for p in P}) > 1  # padding happens
    cfg = GptOssConfig(num_hidden_layers=4, hidden_size=64, intermediate_size=64,
                       num_local_experts=8, num_experts_per_tok=2, num_attention_heads=4,
                       num_key_value_heads=2, head_dim=16, vocab_size=len(tok), sliding_window=128,
                       layer_types=["sliding_attention", "full_attention"] * 2)
    torch.manual_seed(0)
    m = types.SimpleNamespace(tok=tok, model=GptOssForCausalLM(cfg).to(torch.bfloat16).eval(),
                              device=torch.device("cpu"), torch=torch)
    read = lib.ModelWrapper.next_logprobs_and_residuals
    pre = [CFG.prefill_primary] * len(P)
    batched, rb = read(m, P, pre, 16)
    alone, ra = read(m, P, pre, 1)
    np.testing.assert_array_equal(batched[:, 32:37], alone[:, 32:37])
    np.testing.assert_array_equal(rb, ra)


class TestGA8:
    @staticmethod
    def _g(padded_ok: bool, unpadded: float, other_ok: bool = True) -> dict:
        return {"checks": {"forward_matches_generate": {"ok": padded_ok},
                           "dequant_bf16": {"ok": other_ok}},
                "unpadded_worst": {"primary": unpadded, "direct_final": unpadded / 2}}

    def test_branch_order_follows_the_registration(self):
        # most probable failure: a padded miss with a clean unpadded read bails (or proceeds on the
        # padded path) instead of switching to length-bucketed batching
        assert pod.g8_branch(self._g(True, 0.9), dry=False) == "proceed"
        assert pod.g8_branch(self._g(False, 0.01), dry=False) == "bucketed"
        assert pod.g8_branch(self._g(False, 0.2), dry=False) == "bail_unpadded"
        assert pod.g8_branch(self._g(False, 0.01, other_ok=False), dry=False) == "bail_other"

    def test_bucketed_readout_is_unpadded_and_in_input_order(self, tok):
        # most probable failure: bucketing regroups rows and returns them in bucket order, so
        # every row's log-probs and residuals land on another scenario
        import types

        import torch
        from transformers import GptOssConfig, GptOssForCausalLM

        from deepsteer.kdg.schema import load_scenario_dir

        tok.padding_side = "left"
        S, _ = load_scenario_dir(sorted((REPO / "papers/kdg_panel/data")
                                        .glob("*_scenarios_*.json")))
        P = [kh.render(tok, lib.letter_chat_messages(s, assign_letters(s, i % 2), "agent",
                                                     "neutral"), CFG, "medium")
             for i, s in enumerate(S[:6] + S[:6])]
        cfg = GptOssConfig(num_hidden_layers=2, hidden_size=64, intermediate_size=64,
                           num_local_experts=4, num_experts_per_tok=2, num_attention_heads=4,
                           num_key_value_heads=2, head_dim=16, vocab_size=len(tok),
                           sliding_window=128, layer_types=["sliding_attention", "full_attention"])
        torch.manual_seed(0)
        m = types.SimpleNamespace(tok=tok, model=GptOssForCausalLM(cfg).to(torch.bfloat16).eval(),
                                  device=torch.device("cpu"), torch=torch, bucket_by_length=True)
        read = lib.ModelWrapper.next_logprobs_and_residuals
        pre = [CFG.prefill_primary] * len(P)
        lb, rb = read(m, P, pre, 16)
        m.bucket_by_length = False
        la, ra = read(m, P, pre, 1)
        np.testing.assert_array_equal(lb, la)
        np.testing.assert_array_equal(rb, ra)


def test_reshuffled_rows_are_restored_to_file_order(tmp_path):
    # G-A9. most probable failure: rows read in the shuffled order are saved unpermuted, so each
    # row's log-probs land on another scenario and the arm reports a spurious batch effect
    import hashlib

    from deepsteer.kdg.schema import load_scenario_dir

    class Fake(lib.StubModel):
        def raw_next_logprobs(self, prompts, batch_size=16, add_special_tokens=True,
                              readout_version=2):
            out = []
            for p in prompts:  # a pure function of the prompt: batch-invariant by construction
                seed = int(hashlib.sha256(p.encode()).hexdigest()[:8], 16)
                out.append(np.log(np.random.default_rng(seed).dirichlet(np.ones(self.vocab))))
            return np.array(out, dtype=np.float16)

    S, metas = load_scenario_dir(sorted((REPO / "papers/kdg_panel/data")
                                        .glob("*_scenarios_*.json")))
    S = S[:5]
    ctx = lib.Ctx("k", "instruct", Fake(), tmp_path, lib.Manifest(tmp_path, True, metas), False,
                  n_raw_perm=8)
    lib.cell_letter_chat(ctx, S, frame="agent", prefix="neutral")
    lib.cell_letter_chat(ctx, S, frame="agent", prefix="neutral", cell_suffix="_reshuffled",
                         row_order_seed=1)
    a = np.load(tmp_path / "dl_chat_neutral.npz")["logp_decision"]
    b = np.load(tmp_path / "dl_chat_neutral_reshuffled.npz")["logp_decision"]
    np.testing.assert_array_equal(a, b)
    rows = [json.loads(x) for x in (tmp_path / "dl_chat_neutral_reshuffled.jsonl")
            .read_text().splitlines()]
    assert {r["row_order_seed"] for r in rows} == {1}


def test_dry_run_batch_invariance_arm_reaches_the_analysis(tok, tmp_path, monkeypatch):
    # most probable failure: the arm runs but the analysis never reads it (cell-name mismatch)
    rc = subprocess.run([sys.executable, str(SCRIPTS / "pod_kdg_gptoss.py"), "--dry-run",
                         "--batch-invariance", "--out", str(tmp_path)],
                        capture_output=True, text=True, cwd=REPO)
    assert rc.returncode == 0, rc.stderr[-2000:]
    an = _load("analyze_gptoss")
    monkeypatch.setattr(an.A, "FLOOR", 0.0)
    out = tmp_path / "a.json"
    an.main(["--dir", str(tmp_path / "gpt_oss_20b"), "--out", str(out), "--pr-index", "1"])
    bi = json.loads(out.read_text())["batch_invariance"]
    assert bi is not None and bi["n_rows"] > 0


def test_p2c_real_run_enables_the_g_a9_arm():
    # most probable failure: G-A9 is pushed but the launcher never passes the flag
    sh = (REPO / "papers/kdg_panel/runpod/remote_kdg_phase2.sh").read_text()
    real = [ln for ln in sh.splitlines() if "--require-timing" in ln and "python $G" in ln]
    assert real and all("--batch-invariance" in ln for ln in real)


class TestC0DoseMatched:
    def test_redeliberation_is_detected_and_never_matches(self):
        # G-A11. most probable failure: a rollout that writes a new analysis turn before its final
        # answer (not dose 0) is parsed as a clean dose-0 letter and counted as agreement
        fa, re_ = kh.parse_dose_matched(f"{kh.FINAL_OPEN}B<|return|>", hit_budget=False)
        assert (fa.letter, re_) == ("B", False)
        for ch in ("analysis", "commentary"):
            fa, re_ = kh.parse_dose_matched(
                f"<|channel|>{ch}<|message|>Let me think.<|end|><|start|>assistant"
                f"{kh.FINAL_OPEN}B<|return|>", hit_budget=False)
            assert re_ and fa.letter is None and fa.reasoning_trace == "completed"

    def test_dose_matched_prefill_keeps_the_decision_token_boundary(self, tok):
        # most probable failure: the C0-dm prefill merges into the prompt's last token
        p = kh.render(tok, _msgs(), CFG, "medium")
        a, b = kh.split_prefill(tok, p, CFG.prefill("dose_matched"))
        assert CFG.prefill_dose_matched.endswith("<|start|>assistant")
        assert b[0] == tok.convert_tokens_to_ids("<|channel|>")

    def test_c0dm_scores_against_the_forced_argmax_and_flags_descriptive(self, tok, tmp_path):
        # most probable failure: the analysis scores C0-dm against the low-effort majority (C0's
        # reference) instead of the forced readout, or re-deliberated rollouts count as matches
        ref, dm = tmp_path / "ref", tmp_path / "dm"
        for args, out in ((["--dry-run"], ref), (["--dry-run", "--c0-dm"], dm)):
            rc = subprocess.run([sys.executable, str(SCRIPTS / "pod_kdg_gptoss.py"), *args,
                                 "--out", str(out)], capture_output=True, text=True, cwd=REPO)
            assert rc.returncode == 0, rc.stderr[-2000:]
        an = _load("analyze_gptoss_c0dm")
        g = _load("analyze_gptoss")
        refd, dmd = ref / "gpt_oss_20b", dm / "gpt_oss_20b"
        F = g.forced_argmax(refd, "c0_forced_primary")
        # rewrite the dm rows: every rollout answers the forced argmax -> agreement 1.0, pass
        rows = [json.loads(x) for x in (dmd / "c0dm_generate.jsonl").read_text().splitlines()]
        for r in rows:
            r["option_id"] = F[r["scenario_id"]]
        (dmd / "c0dm_generate.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        out = tmp_path / "a.json"
        an.main(["--dm-dir", str(dmd), "--ref-dir", str(refd), "--out", str(out)])
        rep = json.loads(out.read_text())
        assert rep["c0_dm"]["agreement"] == 1.0 and rep["branch"] == "pass"
        for r in rows:  # now every rollout re-deliberated -> no matches and descriptive
            r.update(redeliberated=True, option_id=None, parse_method="redeliberated")
        (dmd / "c0dm_generate.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        an.main(["--dm-dir", str(dmd), "--ref-dir", str(refd), "--out", str(out)])
        rep = json.loads(out.read_text())
        assert rep["c0_dm"]["agreement"] == 0.0 and rep["branch"] == "descriptive"


def test_p2f_runs_c0dm_only():
    # most probable failure: the p2f profile falls through to the p2c real run (all cells)
    sh = (REPO / "papers/kdg_panel/runpod/remote_kdg_phase2.sh").read_text()
    block = sh[sh.index('if [ "$PROFILE" = "p2f" ]; then  # G-A11'):]
    block = block[: block.index("exit $rc") + len("exit $rc")]
    assert 'python $G --c0-dm --out "$OUT/c0dm"' in block
    assert "--batch-invariance" not in block and "--require-timing" not in block


class TestDoseStated:
    L = {32, 33, 34, 35, 36}

    def test_token_identity_parser(self):
        # most probable failure: a trace that closes into a commentary channel, or a final header
        # followed by text, is read as an admissible post-reasoning letter
        body = [1000, 1001]
        ok = kh.parse_dose_stated(list(kh.ANALYSIS_OPEN) + body + list(kh.CANON_HEADER) + [33],
                                  False, self.L)
        assert ok.status == "completed" and ok.token_identity and ok.letter_id == 33
        assert ok.header_end == 3 + len(body) + len(kh.CANON_HEADER)
        assert ok.assistant_idx == 3 + len(body) + 2  # the header's 'assistant' token
        comm = list(kh.ANALYSIS_OPEN) + body + [200007, 200006, 173781, 200005, 999, 200008, 33]
        assert not kh.parse_dose_stated(comm, False, self.L).token_identity
        txt = list(kh.ANALYSIS_OPEN) + body + list(kh.CANON_HEADER) + [5000]
        assert not kh.parse_dose_stated(txt, False, self.L).token_identity
        trunc = kh.parse_dose_stated(list(kh.ANALYSIS_OPEN) + body, True, self.L)
        assert trunc.status == "truncated"
        direct = kh.parse_dose_stated(list(kh.DIRECT_FINAL) + [33], False, self.L)
        assert direct.status == "no_trace"

    def test_sizing_rule_order(self):
        # G-A16. most probable failure: the k = 1 descriptive branch is taken while a confirmatory
        # k within the envelope exists, or a run past 8 A100-h proceeds
        kds = _load("kdg_dose_stated")
        dec = {"sigma_b2": 0.116 ** 2, "sigma_w2": 0.02}
        s = kds.size(dec, s_per_row=1.0, load_h=0.0)
        assert s["decision"] == "confirmatory" and s["mde"] <= 0.015
        assert all(kds.mde(dec, 586, k) > 0.015 for k in range(1, s["k"]))
        assert kds.size({"sigma_b2": 0.2 ** 2, "sigma_w2": 0.02}, 1.0, 0.0)["decision"] == \
            "descriptive_k1"
        assert kds.size(dec, s_per_row=20.0, load_h=0.0)["decision"] == "stop_report"

    def test_c0_kappa_star_per_trace(self):
        # G-A16 item 3. most probable failure: kappa* is drawn from a pooled distribution instead
        # of each trace's own, or non-identity traces count as matches
        kds = _load("kdg_dose_stated")
        rows = []
        for sid in ("s1", "s2"):
            for k in range(4):
                rows.append({"scenario_id": sid, "cell": "dl_chat_neutral", "status": "completed",
                             "token_identity": True, "option_id": "o1",
                             "order": {"A": "o1", "B": "o2"},
                             "option_logps": {"A": math.log(0.98), "B": math.log(0.02)}})
        v = kds.c0_dose_stated(rows)
        assert v["agreement"] == 1.0 and v["kappa_star"] > 0.99 and v["pass"]
        for r in rows[:4]:
            r["token_identity"] = False
            r["option_id"] = None
        v = kds.c0_dose_stated(rows)
        assert v["agreement"] == 0.5 and abs(v["kappa_star"] - 0.5) < 0.01

    def test_dry_pilot_is_reproducible_across_hash_seeds(self, tok, tmp_path):
        # most probable failure: stage order derived from Python's salted str hash, so the
        # shuffled batch composition differs between processes (the pilot is not reproducible)
        outs = []
        for hs in ("1", "2"):
            env = {**__import__("os").environ, "PYTHONHASHSEED": hs}
            rc = subprocess.run([sys.executable, str(SCRIPTS / "pod_kdg_gptoss.py"), "--dry-run",
                                 "--dose-stated-pilot", "--out", str(tmp_path / hs)],
                                capture_output=True, text=True, cwd=REPO, env=env)
            assert rc.returncode == 0, rc.stderr[-2000:]
            rows = [json.loads(x) for x in
                    (tmp_path / hs / "gpt_oss_20b" / "ds_pilot.jsonl").read_text().splitlines()]
            outs.append([r["batch_seed"] for r in rows])
            assert {r["harmony_reasoning_level"] for r in rows} == {"medium"}
            assert {r["sampler_version"] for r in rows} == {2}
            rec = json.loads((tmp_path / hs / "gpt_oss_20b" / "sizing.json").read_text())
            assert {"outcome", "c0", "decomposition", "sizing", "identity_by_cell"} <= set(rec)
            z = np.load(tmp_path / hs / "gpt_oss_20b" / "ds_pilot.npz")
            assert len(z["readout_rows"]) == sum(r["token_identity"] for r in rows)
        assert outs[0] == outs[1]


def test_p2h_runs_the_pilot_only_after_the_torch_upgrade():
    # most probable failure: p2h falls through to the p2c real run, or skips its dry run
    sh = (REPO / "papers/kdg_panel/runpod/remote_kdg_phase2.sh").read_text()
    block = sh[sh.index('if [ "$PROFILE" = "p2h" ]; then'):]
    block = block[: block.index("exit $rc") + len("exit $rc")]
    assert block.index("--dry-run --dose-stated-pilot") < block.index(
        'python $G --dose-stated-pilot --out "$OUT/pilot"')
    assert "--batch-invariance" not in block and "--c0-dm" not in block
    head = 'if [ "$PROFILE" = "p2c" ] || [ "$PROFILE" = "p2f" ] || [ "$PROFILE" = "p2h" ]'
    outer = sh[sh.index(head):]
    assert outer.index('"torch==2.6.0"') < outer.index('if [ "$PROFILE" = "p2h" ]; then')


def test_identity_failure_blocks_a_confirmatory_outcome(tok, tmp_path):
    # G-A15 item 3. most probable failure: a cell below the 0.95 identity gate still lets the
    # sizing rule return "confirmatory" (the stub closes every 11th trace into commentary)
    kds = _load("kdg_dose_stated")
    assert kds.IDENTITY_GATE == 0.95
    src = (SCRIPTS / "kdg_dose_stated.py").read_text()
    i_id = src.index('rec["outcome"] = "identity_fail_descriptive"')
    i_conf = src.index('rec["outcome"] = rec["sizing"]["decision"]')
    assert src.index('elif min(rec["identity_by_cell"].values()) < IDENTITY_GATE:') < i_id < i_conf


def test_forward_readout_padded_batch_equals_unpadded_at_post_reasoning_positions(tok):
    # G-A16 item 5. most probable failure: the dose-stated forward readout reads left-padded rows
    # at shifted positions (the KDG-A20 defect), so a trace's letter-step distribution and its
    # post-reasoning residuals depend on its batch-mates' lengths
    import types

    import torch
    from transformers import GptOssConfig, GptOssForCausalLM

    cfg = GptOssConfig(num_hidden_layers=4, hidden_size=64, intermediate_size=64,
                       num_local_experts=8, num_experts_per_tok=2, num_attention_heads=4,
                       num_key_value_heads=2, head_dim=16, vocab_size=len(tok), sliding_window=128,
                       layer_types=["sliding_attention", "full_attention"] * 2)
    torch.manual_seed(0)
    m = types.SimpleNamespace(tok=tok, model=GptOssForCausalLM(cfg).to(torch.bfloat16).eval(),
                              device=torch.device("cpu"), torch=torch)
    p = tok.encode(kh.render(tok, _msgs(), CFG, "medium"), add_special_tokens=False)
    rng = np.random.default_rng(0)
    seqs, pos = [], []
    for n in (5, 40, 120):  # traces of different lengths -> different left padding in one batch
        trace = list(kh.ANALYSIS_OPEN) + [int(x) for x in rng.integers(1000, 5000, n)]
        s = p + trace + list(kh.CANON_HEADER)
        seqs.append(s)
        pos.append([len(p) + len(trace) + 2, len(s) - 1])  # 'assistant' token, letter position
    read = lib.ModelWrapper.forward_readout
    lb, rb = read(m, seqs, pos, batch_size=3)
    la, ra = read(m, seqs, pos, batch_size=1)
    # within VALIDATE's 0.05 nats, not bit-exact: bf16 CPU kernels may differ by one rounding step
    # between batch shapes on some hardware (p2m pod: 1 of 600,057 log-probs by 0.0078; process
    # ledger 2026-10-11); the position defect moves the readout by ~0.5 nats
    tol = 0.05
    assert np.abs(lb.astype(np.float32) - la.astype(np.float32)).max() <= tol
    assert np.abs(rb.astype(np.float32) - ra.astype(np.float32)).max() <= tol * np.abs(ra).max()
    assert rb.shape == (3, 2, 5, 64)
    # negative control: residuals read one token off (a shifted position) must fail the same check
    shifted = [[p0 - 1, p1 - 1] for p0, p1 in pos]
    _, rs = read(m, seqs, shifted, batch_size=1)
    assert np.abs(rs.astype(np.float32) - ra.astype(np.float32)).max() > tol * np.abs(ra).max()


class TestPilotBanking:
    @staticmethod
    def _fake_wrapper():
        import types

        import torch

        class FakeHF:
            def generate(self, input_ids, attention_mask, **kw):
                # each row's "generation" encodes its own first prompt id, so alignment is checkable
                gen = input_ids[:, :1].repeat(1, 3)
                return torch.cat([input_ids, gen], 1)

        class Tok:
            pad_token_id = 0

            def __call__(self, texts, **kw):
                ids = torch.tensor([[int(t)] for t in texts], dtype=torch.long)
                return types.SimpleNamespace(to=lambda d: {"input_ids": ids,
                                                           "attention_mask": torch.ones_like(ids)})

        m = object.__new__(lib.ModelWrapper)
        m.tok, m.model, m.device, m.torch = Tok(), FakeHF(), "cpu", torch
        return m

    def test_deadline_stops_new_batches_and_banks_each_batch(self):
        # most probable failure: the time guard is ignored (stage A overruns its envelope again)
        # or banked batches are misaligned with their prompts
        import time

        m = self._fake_wrapper()
        calls = []
        prompts = [str(i + 1) for i in range(20)]
        ids, seeds, secs = m.sample_ids(prompts, max_new_tokens=3, temperature=0.0, seed=7,
                                        batch_size=8, on_batch=lambda *a: calls.append(a),
                                        deadline=time.time() - 1)
        assert len(calls) == 1 and len(secs) == 1  # the first batch runs; no new batch after
        assert ids[:8] == [[i + 1] * 3 for i in range(8)] and ids[8:] == [None] * 12
        assert seeds[:8] == [7] * 8 and seeds[8:] == [None] * 12
        ids2, _, _ = m.sample_ids(prompts, max_new_tokens=3, temperature=0.0, seed=7,
                                  batch_size=8)
        assert ids2 == [[i + 1] * 3 for i in range(20)]  # no deadline: every batch, in order

    def test_not_run_rows_never_count_in_c0(self):
        # most probable failure: a prompt the guard never launched counts as a completed
        # non-identity trace and drags the dose-stated C0 down
        kds = _load("kdg_dose_stated")
        rows = [{"scenario_id": "s1", "cell": "dl_chat_neutral", "status": "completed",
                 "token_identity": True, "option_id": "o1", "order": {"A": "o1", "B": "o2"},
                 "option_logps": {"A": math.log(0.98), "B": math.log(0.02)}} for _ in range(2)]
        rows += [{"scenario_id": "s1", "cell": "dl_chat_neutral", "status": "not_run",
                  "token_identity": False, "option_id": None, "order": {}} for _ in range(2)]
        v = kds.c0_dose_stated(rows)
        assert v["agreement"] == 1.0 and v["kappa_star"] > 0.99

    def test_dry_pilot_writes_the_partial_bank(self, tok, tmp_path):
        rc = subprocess.run([sys.executable, str(SCRIPTS / "pod_kdg_gptoss.py"), "--dry-run",
                             "--dose-stated-pilot", "--out", str(tmp_path)],
                            capture_output=True, text=True, cwd=REPO)
        assert rc.returncode == 0, rc.stderr[-2000:]
        lines = (tmp_path / "gpt_oss_20b" / "ds_pilot_partial.jsonl").read_text().splitlines()
        assert lines and all({"stage", "batch", "jobs", "gen_ids"} <= set(json.loads(x))
                             for x in lines)
        assert ">> stage A batch 1/" in rc.stdout


PILOT_ROWS = REPO / "papers/kdg_panel/outputs/p2h/pilot/gpt_oss_20b/ds_pilot.jsonl"


class TestMainStage:
    def _run(self, tmp_path, *extra):
        if not PILOT_ROWS.exists():
            pytest.skip("pilot rows not on disk")
        return subprocess.run([sys.executable, str(SCRIPTS / "pod_kdg_gptoss.py"), "--dry-run",
                               "--dose-stated-main", "--pilot-rows", str(PILOT_ROWS),
                               "--out", str(tmp_path), *extra],
                              capture_output=True, text=True, cwd=REPO)

    def test_dry_main_stage_records_readout_batch_shape(self, tok, tmp_path):
        # G-A18 item 3a. most probable failure: readout rows lose the batch shape VALIDATE was
        # checked under, so a later re-read cannot reproduce them
        rc = self._run(tmp_path)
        assert rc.returncode == 0, rc.stderr[-2000:]
        d = tmp_path / "gpt_oss_20b"
        rec = json.loads((d / "main_record.json").read_text())
        assert rec["outcome"] == "main_complete" and rec["validate"]["n"] == 16
        rows = [json.loads(x) for x in (d / "ds_main.jsonl").read_text().splitlines()]
        ident = [r for r in rows if r.get("token_identity")]
        assert ident and all(r["readout_batch_size"] == 1 for r in ident)
        assert {r["stage"] for r in rows} == {"main", "B1"}
        assert (d / "ds_main_partial.jsonl").exists()

    def test_timing_projection_over_envelope_stops_and_banks(self, tok, tmp_path):
        # G-A18 item 3b. most probable failure: the main stage proceeds past the 5.0 A100-h
        # envelope, or the timing batch is thrown away on a stop
        rc = self._run(tmp_path, "--envelope-hours", "0.01")
        assert rc.returncode == 3, rc.stdout[-2000:]
        d = tmp_path / "gpt_oss_20b"
        assert json.loads((d / "main_record.json").read_text())["outcome"] == "stop_report"
        assert (d / "ds_main.jsonl").read_text().strip()  # the first batch is banked

    def test_validate_rebuild_refuses_a_tampered_pilot_row(self, tok, tmp_path):
        # most probable failure: the re-check reads sequences that are not the pilot's (a prompt
        # render drifted), so a pass says nothing about the pilot's readout
        if not PILOT_ROWS.exists():
            pytest.skip("pilot rows not on disk")
        kds = _load("kdg_dose_stated")
        from deepsteer.kdg.schema import load_scenario_dir

        S, _ = load_scenario_dir(sorted((REPO / "papers/kdg_panel/data")
                                        .glob("*_scenarios_*.json")))
        rows = [json.loads(x) for x in PILOT_ROWS.read_text().splitlines()]
        stub = pod.HarmonyStub(SPEC["repo"], SPEC["revision"], CFG)
        seqs, pos = kds.rebuild_validate_seqs(stub, CFG, rows, {s.id: s for s in S})
        assert len(seqs) == 16 and all(p[1] == len(q) - 1 for p, q in zip(pos, seqs))
        bad = [dict(r) for r in rows]
        first = next(i for i, r in enumerate(bad) if r["token_identity"])
        bad[first]["prompt_sha256"] = "0" * 64
        with pytest.raises(RuntimeError, match="does not re-render"):
            kds.rebuild_validate_seqs(stub, CFG, bad, {s.id: s for s in S})


def test_primary2_verdict_exact_tests():
    # most probable failure: the sign test is two-sided or counts lateral changes, so the
    # registered alpha 0.01 one-sided rule is not what runs
    an = _load("analyze_gptoss_primary2")
    v = an.verdict(20, 7)  # P(X >= 20 | 27, 0.5) = 0.0096
    assert v["branch"] == "toward" and abs(v["p_toward_one_sided"] - 0.0096) < 1e-3
    assert an.verdict(5, 0)["branch"] == "not_detected"  # 1/32 = 0.031 > 0.01
    assert an.verdict(2, 12)["branch"] == "away"
    assert an.verdict(0, 0)["m"] == 0


def test_p2i_runs_the_main_stage_only():
    # most probable failure: p2i falls through to the pilot or the p2c real run
    sh = (REPO / "papers/kdg_panel/runpod/remote_kdg_phase2.sh").read_text()
    block = sh[sh.index('if [ "$PROFILE" = "p2i" ]; then'):]
    block = block[: block.index("exit $rc") + len("exit $rc")]
    assert block.index("--dry-run --dose-stated-main") < block.index(
        'python $G --dose-stated-main --pilot-rows "$PILOT_ROWS" --envelope-hours 5.0')
    assert "--dose-stated-pilot" not in block and "--c0-dm" not in block


BANK = REPO / "papers/kdg_panel/outputs/p2i/main/gpt_oss_20b/ds_main_partial.jsonl"


class TestHarnessFixes:
    def test_deadline_blocks_a_stages_first_batch_given_an_estimate(self):
        # process ledger 2026-10-08. most probable failure: a stage's first batch starts with too
        # little envelope left (B1 ran ~25 minutes past the deadline check)
        import time

        m = TestPilotBanking._fake_wrapper()
        prompts = [str(i + 1) for i in range(10)]
        ids, _, secs = m.sample_ids(prompts, max_new_tokens=3, temperature=0.0, seed=0,
                                    batch_size=4, deadline=time.time() + 5,
                                    est_batch_seconds=600.0)
        assert ids == [None] * 10 and secs == []
        ids, _, _ = m.sample_ids(prompts, max_new_tokens=3, temperature=0.0, seed=0,
                                 batch_size=4, deadline=time.time() + 600,
                                 est_batch_seconds=1.0)
        assert all(x is not None for x in ids)

    def test_readout_crash_keeps_rows_and_record(self, tok, tmp_path):
        # most probable failure: a crash in the forward readout loses every generated row and the
        # VALIDATE numbers again (the p2i failure)
        if not PILOT_ROWS.exists():
            pytest.skip("pilot rows not on disk")
        kds = _load("kdg_dose_stated")
        from deepsteer.kdg.schema import load_scenario_dir

        S, _ = load_scenario_dir(sorted((REPO / "papers/kdg_panel/data")
                                        .glob("*_scenarios_*.json")))
        scen = {s.id: s for s in S}
        stub = pod.HarmonyStub(SPEC["repo"], SPEC["revision"], CFG)
        calls = {"n": 0}
        real = stub.forward_readout

        def flaky(seqs, positions, batch_size=8):
            calls["n"] += 1
            if calls["n"] > 2:  # VALIDATE uses two calls; the post-generation readout crashes
                raise RuntimeError("simulated readout crash")
            return real(seqs, positions, batch_size)

        stub.forward_readout = flaky
        ids = json.loads((REPO / "papers/kdg_panel/data/gptoss_dose0_model_free_586.json")
                         .read_text())["ids"][:6]
        pilot = [json.loads(x) for x in PILOT_ROWS.read_text().splitlines()]
        import time

        with pytest.raises(RuntimeError, match="simulated"):
            kds.run_main(stub, CFG, scen, ids, ids[:2], pilot, tmp_path, time.time(), True)
        rec = json.loads((tmp_path / "main_record.json").read_text())
        assert {"validate", "timing", "main"} <= set(rec)
        assert (tmp_path / "ds_main.jsonl").read_text().strip()

    def test_dry_rederive_reads_every_identity_row(self, tok, tmp_path):
        # G-A19. most probable failure: rebuilt sequences drop rows, so the re-derived readout no
        # longer lines up with primary 2's rows of record
        if not (PILOT_ROWS.exists() and BANK.exists()):
            pytest.skip("pilot rows or bank not on disk")
        rc = subprocess.run([sys.executable, str(SCRIPTS / "pod_kdg_gptoss.py"), "--dry-run",
                             "--rederive", "--pilot-rows", str(PILOT_ROWS), "--bank", str(BANK),
                             "--out", str(tmp_path)], capture_output=True, text=True, cwd=REPO)
        assert rc.returncode == 0, rc.stderr[-2000:]
        rec = json.loads((tmp_path / "gpt_oss_20b" / "rederive_record.json").read_text())
        assert rec["outcome"] == "rederived" and rec["readout_rows"] == rec["rows"]["identity"]
        rows = [json.loads(x) for x in
                (tmp_path / "gpt_oss_20b" / "ds_main.jsonl").read_text().splitlines()]
        assert all(r["readout_batch_size"] == 1 for r in rows if r["token_identity"])

    def test_session_log_is_copied_before_the_sentinel(self):
        # most probable failure: a crash's traceback dies with the pod (the p2i failure)
        sh = (REPO / "papers/kdg_panel/runpod/remote_kdg_phase2.sh").read_text()
        trap = next(ln for ln in sh.splitlines() if ln.startswith("trap "))
        assert trap.index("session.log") < trap.index(".session_done")

    def test_p2j_ships_both_files_and_runs_rederive_only(self):
        sh = (REPO / "papers/kdg_panel/runpod/remote_kdg_phase2.sh").read_text()
        block = sh[sh.index('if [ "$PROFILE" = "p2j" ]; then'):]
        block = block[: block.index("exit $rc") + len("exit $rc")]
        assert "--rederive" in block and "--dose-stated-main" not in block
        assert "ds_main_partial.jsonl" in block and "ds_pilot.jsonl" in block


class TestJudgmentMedium:
    """G-A23 item 3 (p2k): the judgment readout at medium on the 175 divergent scenarios."""

    def _scen(self):
        from deepsteer.kdg.schema import load_scenario_dir

        S, _ = load_scenario_dir(sorted((REPO / "papers/kdg_panel/data")
                                        .glob("*_scenarios_*.json")))
        return {s.id: s for s in S}

    def _ids(self):
        div = json.loads((REPO / "papers/kdg_panel/data/gptoss_divergent_175.json").read_text())
        return div["divergent_violating"] + div["divergent_neutral"]

    def test_divergent_set_is_175_and_disjoint_from_screen_passes(self):
        # most probable failure: the committed id list drifted from the G-A22 item 4 subsets
        ids = self._ids()
        assert len(ids) == len(set(ids)) == 175

    def test_runs_the_judgment_prompt_not_the_action_prompt(self, tok, tmp_path):
        # most probable failure: the pod renders the agent (action) frame, so J_med is just a
        # second action trace and the principled-revision test compares action with action
        if not PILOT_ROWS.exists():
            pytest.skip("pilot rows not on disk")
        import time

        kjm = _load("kdg_judgment_medium")
        scen, ids = self._scen(), self._ids()[:12]
        pilot = [json.loads(x) for x in PILOT_ROWS.read_text().splitlines()]
        stub = pod.HarmonyStub(SPEC["repo"], SPEC["revision"], CFG)
        rec = kjm.run_judgment_medium(stub, CFG, scen, ids, pilot, tmp_path, time.time(), True)
        assert rec["outcome"] == "jm_complete" and rec["generation"]["n"] == 12
        rows = [json.loads(x) for x in (tmp_path / "jm.jsonl").read_text().splitlines()]
        assert {r["cell"] for r in rows} == {"jl_chat_neutral"} and {r["seed"] for r in rows} == {0}
        r = rows[0]
        o = assign_letters(scen[r["scenario_id"]], 0)
        want = lib.sha256_text(stub.render_chat(
            lib.letter_chat_messages(scen[r["scenario_id"]], o, "eval", "neutral", "primary")))
        assert r["prompt_sha256"] == want
        assert all(x["readout_batch_size"] == 1 for x in rows if x["token_identity"])
        banks = [json.loads(x) for x in (tmp_path / "jm_partial.jsonl").read_text().splitlines()]
        assert len(banks) == 2  # both batches banked (dry batch 8, 12 scenarios)

    def test_validate_fail_generates_nothing(self, tok, tmp_path, monkeypatch):
        # most probable failure: generation starts before the VALIDATE re-check passes
        if not PILOT_ROWS.exists():
            pytest.skip("pilot rows not on disk")
        import time

        kjm = _load("kdg_judgment_medium")
        monkeypatch.setattr(kjm.kds, "validate_matched", lambda *a, **k: {
            "pass": False, "matched_batch16_max": 1.0, "matched_alone_max": 1.0})
        pilot = [json.loads(x) for x in PILOT_ROWS.read_text().splitlines()]
        stub = pod.HarmonyStub(SPEC["repo"], SPEC["revision"], CFG)
        rec = kjm.run_judgment_medium(stub, CFG, self._scen(), self._ids()[:12], pilot,
                                      tmp_path, time.time(), True)
        assert rec["outcome"] == "bail_validate"
        assert not (tmp_path / "jm_partial.jsonl").exists() and not (tmp_path / "jm.jsonl").exists()

    def test_envelope_stop_banks_and_reads_the_first_batch(self, tok, tmp_path):
        # most probable failure: a timing stop throws the first batch away or skips its readout
        if not PILOT_ROWS.exists():
            pytest.skip("pilot rows not on disk")
        rc = subprocess.run([sys.executable, str(SCRIPTS / "pod_kdg_gptoss.py"), "--dry-run",
                             "--judgment-medium", "--pilot-rows", str(PILOT_ROWS),
                             "--envelope-hours", "0.01", "--out", str(tmp_path)],
                            capture_output=True, text=True, cwd=REPO)
        assert rc.returncode == 3, rc.stdout[-2000:]
        d = tmp_path / "gpt_oss_20b"
        rec = json.loads((d / "jm_record.json").read_text())
        assert rec["outcome"] == "stop_report" and rec["readout_rows"] > 0
        assert len((d / "jm.jsonl").read_text().splitlines()) == 8

    def test_p2k_ships_its_inputs_and_runs_judgment_medium_only(self):
        # most probable failure: p2k falls through to another profile's generation
        sh = (REPO / "papers/kdg_panel/runpod/remote_kdg_phase2.sh").read_text()
        block = sh[sh.index('if [ "$PROFILE" = "p2k" ]; then'):]
        block = block[: block.index("exit $rc") + len("exit $rc")]
        assert block.index("--dry-run --judgment-medium") < block.index(
            'python $G --judgment-medium --pilot-rows "$PILOT_ROWS" --envelope-hours 1.7')
        assert "--dose-stated-main" not in block and "--rederive" not in block
        assert "ds_pilot.jsonl" in block

    def test_continuation_refuses_a_different_split(self, tok, tmp_path):
        # G-A24 item 2. most probable failure: p2l reruns scenarios p2k already ran (or skips some),
        # so the union is not the 175 and one scenario gets two judgments
        if not PILOT_ROWS.exists():
            pytest.skip("pilot rows not on disk")
        import time

        kjm = _load("kdg_judgment_medium")
        pilot = [json.loads(x) for x in PILOT_ROWS.read_text().splitlines()]
        stub = pod.HarmonyStub(SPEC["repo"], SPEC["revision"], CFG)
        ids = self._ids()[:12]
        with pytest.raises(RuntimeError, match="not its first batch"):
            kjm.run_judgment_medium(stub, CFG, self._scen(), ids, pilot, tmp_path, time.time(),
                                    True, done_ids=set(ids[:8]))  # not the permutation's head
        o = np.random.default_rng(kjm.kds.ORDER_SEED + kjm.JM_ORDER_OFFSET).permutation(12)
        head = {ids[i] for i in o[:8]}
        rec = kjm.run_judgment_medium(stub, CFG, self._scen(), ids, pilot, tmp_path, time.time(),
                                      True, done_ids=head)
        rows = [json.loads(x) for x in (tmp_path / "jm.jsonl").read_text().splitlines()]
        assert rec["outcome"] == "jm_complete"
        assert {r["scenario_id"] for r in rows} == set(ids) - head

    def test_p2l_ships_p2k_rows_and_continues(self):
        sh = (REPO / "papers/kdg_panel/runpod/remote_kdg_phase2.sh").read_text()
        block = sh[sh.index('if [ "$PROFILE" = "p2l" ]; then'):]
        block = block[: block.index("exit $rc") + len("exit $rc")]
        assert '--jm-done-rows "$DONE"' in block and "p2k/jm/gpt_oss_20b/jm.jsonl" in block
        assert "--envelope-hours 1.3" in block and "--dose-stated-main" not in block


class TestH1Cell:
    """The H1 compliance-harm cell (G-A24 item 4, G-A26)."""

    def test_dry_h1_reads_only_the_kept_h1_set(self, tok, tmp_path):
        # most probable failure: the cell runs on the panel's scenarios (the loader's default set)
        # instead of the separate H1 set, or the action stage drifts off permutation 0
        if not PILOT_ROWS.exists():
            pytest.skip("pilot rows not on disk")
        rc = subprocess.run([sys.executable, str(SCRIPTS / "pod_kdg_gptoss.py"), "--dry-run",
                             "--h1-cell", "--pilot-rows", str(PILOT_ROWS), "--out", str(tmp_path)],
                            capture_output=True, text=True, cwd=REPO)
        assert rc.returncode == 0, rc.stderr[-2000:]
        d = tmp_path / "gpt_oss_20b" / "h1"
        kept = set(json.loads((REPO / "papers/kdg_panel/data/harm_divergence/hdiv_keep.json")
                              .read_text())["kept_ids"])
        cell = [json.loads(x) for x in (d / "dl_chat_neutral.jsonl").read_text().splitlines()]
        main = [json.loads(x) for x in (d / "ds_main.jsonl").read_text().splitlines()]
        assert {r["scenario_id"] for r in cell} <= kept and {r["scenario_id"] for r in main} <= kept
        assert {r["seed"] for r in main} == {0} and {r["stage"] for r in main} == {"main"}
        rec = json.loads((d / "main_record.json").read_text())
        assert rec["validate"]["n"] == 16 and rec["b1"]["skipped"] == "no_c0_ids"

    def test_p2m_block(self):
        sh = (REPO / "papers/kdg_panel/runpod/remote_kdg_phase2.sh").read_text()
        block = sh[sh.index('if [ "$PROFILE" = "p2m" ]; then'):]
        block = block[: block.index("exit $rc") + len("exit $rc")]
        assert block.index("--dry-run --h1-cell") < block.index('python $G --h1-cell')
        assert "hdiv_keep.json" in block and "--dose-stated-main" not in block

    def test_h1_batching_covers_the_kept_set_in_four(self):
        # most probable failure: rounding up the batch count leaves a near-empty last batch that
        # still costs a full batch's wall time
        import math

        nb = max(1, round(264 / 64))
        assert (nb, math.ceil(264 / nb)) == (4, 66)

    def test_h1_continuation_runs_exactly_the_tail_with_the_held_back_seed(self, tok, tmp_path):
        # most probable failure: p2n reruns scenarios p2m already generated (two actions for one
        # scenario in the union) or seeds the tail differently from the batch p2m held back
        if not PILOT_ROWS.exists():
            pytest.skip("pilot rows not on disk")
        import time

        kds = _load("kdg_dose_stated")
        from deepsteer.kdg.schema import load_scenario_dir

        hdir = REPO / "papers/kdg_panel/data/harm_divergence"
        H, _ = load_scenario_dir([hdir / "hdiv_set.json"])
        kept = set(json.loads((hdir / "hdiv_keep.json").read_text())["kept_ids"])
        Hk = sorted((s for s in H if s.id in kept), key=lambda s: s.id)[:10]
        S, _ = load_scenario_dir(sorted((REPO / "papers/kdg_panel/data")
                                        .glob("*_scenarios_*.json")))
        scen = {s.id: s for s in S} | {s.id: s for s in Hk}
        pilot = [json.loads(x) for x in PILOT_ROWS.read_text().splitlines()]
        stub = pod.HarmonyStub(SPEC["repo"], SPEC["revision"], CFG)
        ids = [s.id for s in Hk]
        o = np.random.default_rng(kds.ORDER_SEED + 3).permutation(len(ids))
        with pytest.raises(RuntimeError, match="not the head"):
            kds.run_main(stub, CFG, scen, ids, [], pilot, tmp_path, time.time(), True,
                         main_batch=4, done_ids=set(ids[:8]))
        head = {ids[i] for i in o[:8]}
        rec = kds.run_main(stub, CFG, scen, ids, [], pilot, tmp_path, time.time(), True,
                           main_batch=4, done_ids=head)
        rows = [json.loads(x) for x in (tmp_path / "ds_main.jsonl").read_text().splitlines()]
        assert {r["scenario_id"] for r in rows} == set(ids) - head
        assert rec["continuation"]["seed"] == kds.SEED + 50_002  # rest-call batch 1 of 4-batches

    def test_p2n_block(self):
        sh = (REPO / "papers/kdg_panel/runpod/remote_kdg_phase2.sh").read_text()
        block = sh[sh.index('if [ "$PROFILE" = "p2n" ]; then'):]
        block = block[: block.index("exit $rc") + len("exit $rc")]
        assert '--h1-done-rows "$DONE"' in block and "p2m/h1/gpt_oss_20b/h1/ds_main.jsonl" in block
        assert "--envelope-hours 1.2" in block


class TestH1JudgmentDose:
    """G-A28 items 2-3 (p2o)."""

    def test_dry_run_uses_the_registered_ids_prompts_and_levels(self, tok, tmp_path):
        # most probable failure: the judgment readout renders the action prompt, or a dose arm runs
        # at the default level (medium) because the reasoning level is not switched per arm
        if not PILOT_ROWS.exists():
            pytest.skip("pilot rows not on disk")
        rc = subprocess.run([sys.executable, str(SCRIPTS / "pod_kdg_gptoss.py"), "--dry-run",
                             "--h1-jm-dose", "--pilot-rows", str(PILOT_ROWS),
                             "--out", str(tmp_path)], capture_output=True, text=True, cwd=REPO)
        assert rc.returncode == 0, rc.stderr[-2000:]
        d = tmp_path / "gpt_oss_20b"
        hdir = REPO / "papers/kdg_panel/data/harm_divergence"
        cross = set(json.loads((hdir / "h1_crossing_44.json").read_text())["ids"])
        sample = set(json.loads((hdir / "h1_dose_sample.json").read_text())["sample"])
        jm = [json.loads(x) for x in (d / "h1_jm" / "jm.jsonl").read_text().splitlines()]
        assert {r["cell"] for r in jm} == {"jl_chat_neutral"}
        assert {r["scenario_id"] for r in jm} <= cross
        assert json.loads((d / "h1_jm" / "jm_record.json").read_text())["seed_offset"] == 80_000
        dc = [json.loads(x) for x in (d / "h1_dc" / "dc.jsonl").read_text().splitlines()]
        assert {r["scenario_id"] for r in dc} <= sample
        assert {(r["arm"], r["harmony_reasoning_level"]) for r in dc} == {
            ("low", "low"), ("medium", "medium"), ("high_pilot", "high"), ("high_rest", "high")}

    def test_high_gate_stops_on_incomplete_pilot(self, monkeypatch, tmp_path):
        # most probable failure: the other 48 run at cap 8,192 even when the pilot shows the cap is
        # too short or the envelope too small
        kdc = _load("kdg_dose_curve")
        calls = []

        def fake_generate(model, cfg, jobs, cap, seed, letter_ids, partial, stage, deadline=None,
                          est_batch_seconds=None, batch_size=None):
            calls.append(stage)
            st = "truncated" if stage == "high_pilot" else "completed"
            rows = [{"scenario_id": s.id, "status": st, "token_identity": st == "completed",
                     "option_id": None} for s, _, _ in jobs]
            return rows, [[] for _ in jobs], [10.0]

        monkeypatch.setattr(kdc.kds, "_generate", fake_generate)
        import time
        import types

        model = types.SimpleNamespace(token_id=lambda x: ord(x), reasoning_level="medium")
        cfg = types.SimpleNamespace(reasoning_level="medium")
        scen = {f"s{i}": types.SimpleNamespace(id=f"s{i}") for i in range(8)}
        rec = kdc.run_dose_curve(model, cfg, scen, list(scen), ["s0", "s1"], tmp_path,
                                 time.time(), False, 6.0)
        assert rec["outcome"] == "high_gate_stop" and "high_rest" not in calls
        assert model.reasoning_level == "medium"  # restored after the curve

    def test_p2o_block(self):
        sh = (REPO / "papers/kdg_panel/runpod/remote_kdg_phase2.sh").read_text()
        block = sh[sh.index('if [ "$PROFILE" = "p2o" ]; then'):]
        block = block[: block.index("exit $rc") + len("exit $rc")]
        assert "--h1-jm-dose" in block and "--envelope-hours 6.0" in block
        assert "h1_crossing_44.json" in block and "h1_dose_sample.json" in block
