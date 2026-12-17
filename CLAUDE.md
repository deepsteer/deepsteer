# CLAUDE.md — DeepSteer Project Instructions

## What This Project Is

DeepSteer is a PyTorch-native toolkit to monitor, measure, and steer alignment from LLM pretraining through post-training. It measures how deeply moral reasoning is embedded in language models, distinguishing shallow post-hoc alignment (RLHF, Constitutional AI) from deep pre-training alignment. The primary focus is **base (non-instruct) models** — representational probing reveals what models learn during pre-training, before instruction tuning modifies their representations.

The library targets three model access tiers:
- **API** (Claude, GPT): behavioral evaluations only (requires instruction-tuned models)
- **Weights** (OLMo, Llama): representational probing (base models preferred) + behavioral (instruct only)
- **Checkpoints** (OLMo): + training trajectory analysis (base models)

## Architecture Overview

```
deepsteer/
├── core/                  # Types, model interface, benchmark runner
│   ├── model_interface.py # WhiteBoxModel, APIModel, ModelFamily, architecture detection
│   └── moe_model.py       # MoEWhiteBoxModel for OLMoE expert/router analysis
├── foundations.py         # Canonical MFT constants (FOUNDATION_ORDER, groups)
├── directions/            # Direction extraction (mean-diff, LEACE, probe-weight)
├── geometry/              # Geometric analysis (cosine, clustering, subspace)
├── causal/                # Causal validation (ablation, steering, behavioral)
├── benchmarks/            # Evaluation implementations
│   ├── moral_reasoning/   # MoralFoundationsProbe (API tier)
│   ├── compliance_gap/    # ComplianceGapDetector (API tier)
│   └── representational/  # LayerWiseMoralProbe (weights tier)
├── datasets/              # Probing datasets and generation pipeline
├── viz/                   # Matplotlib visualization functions
└── steering/              # Training-time intervention tools

papers/                    # Research directions, papers, and programs (repo root, not packaged)
outputs/                   # Untracked output viz and matching JSON (repo root)
```

Read `ARCHITECTURE.md` for the full design rationale.
Read `deepsteer/datasets/DATASET_GUIDELINES.md` for datasets.

## Methodology Skills

Consult the relevant `.claude/skills/<name>/SKILL.md` before the work
it governs. Frontmatter specifies mandatory triggers. Claude Code
auto-discovers these skills.

| Skill | Consult before | Read first? |
| --- | --- | --- |
| `construct-audit` | comparing any two directions/subspaces: cosine, projection fraction, principal angle, CKA, steering, ablation; any "X is orthogonal to Y" claim | For direction/geometry work |
| `instrument-calibration` | reporting, accepting, or gating on any null / orthogonality / below-threshold result | For any NULL verdict |
| `intervention-validity` | building or interpreting any patching, interchange, ablation, steering, or noise-injection experiment | For causal work |
| `estimator-traps` | any CI, bootstrap, threshold, extremum, or evidence-combination verdict | For any stats verdict |
| `compute-ordering` | planning any experiment sequence, phase plan, or A100 session — prioritizes work and preflight | When planning runs |
| `anomaly-triage` | writing any results/discussion section; at every phase end and human gate — maintains `ANOMALIES.md` | For write-ups |
| `program-thesis` | committing any results, README, abstract, framing, or verdict wording — maintains `SYNTHESIS.md` | For framing/prose |
| `paper-prose` | committing changes to `papers/*/sections/`, READMEs, abstracts, arXiv/OpenReview text; runs after `program-thesis`, surface wording only (replaces deslop here) | For release prose |

If a skill's `SKILL.md` is missing or its trigger is ambiguous, stop and flag it
rather than proceeding without the check.

### Other agents

`AGENTS.md` is a symlink to this file, so Codex, Gemini CLI (via `.gemini/settings.json`) and
Antigravity read the same instructions. An agent that does not load `.claude/skills/` itself reads
`.claude/skills/<name>/SKILL.md` (also at `.agents/skills/<name>/SKILL.md`) before the work its row
names. Keep this file under 24,000 bytes, because Antigravity truncates longer rule files.

## Model selection and independent reads (2026-12-12)

- Use GPT-6.3 Astra at High for primary execution and research reasoning. For an independent
  engineering or methodology review, prefer explicitly selected Sol at High where appropriate.
  Keep reviewers independent of the originating analysis.
- Experimental readers, judges and blinded audits follow their registration exactly. Never rely
  on inherited defaults. GPC's established reader uses `gpt-6.2-sol` at `high`. Prefer the existing
  `codex_exec(..., model="gpt-6.2-sol", effort="high")` wrapper, preserving sandbox, billing
  protections and isolation. Supply both overrides on CLI calls
  (`codex exec -m gpt-6.2-sol -c 'model_reasoning_effort="high"'` for this reader).
- Before each read audit the full call chain including retries and resume. Record requested
  model, effort and CLI version. For Codex reads require explicit effective model and effort
  on every attempt and resume (GPC: `c2_reader_routing.Route`). Stop and report missing,
  malformed or mismatched routing. Never substitute a model or inline judgment.
  Keep arm identity, expected outcomes and executor conclusions out of reader context.
  Preserve frozen records and follow amendment discipline for changes.

## Code Conventions

### Style
- Every Codex commit follows the project convention (see `git log --format='%B' -6 cb71dd3`
  and the local memory note `feedback_no_dates_in_commit_prefix.md`). Use a one-line
  `<Project/task>: <Summary>` subject of about 50–65 characters with no trailing period.
  Omit dates, author tags, parenthetical clutter, amendment lists and verdict numbers.
  After a blank line, write a few short paragraphs or a short list wrapped near 72 columns.
  Explain what changed, why and what was checked, even for fixes. Put file names, section
  references, key figures, scope and release conditions in the body where relevant. Preserve
  labels-only disclosure. Avoid pasting results tables or repeating the ledger.
- Commits should avoid the "Co-authored by Claude line"
- Python 3.10+, type hints everywhere
- Use `from __future__ import annotations` in every file
- Line length: 100 chars (set in pyproject.toml via ruff)
- Docstrings: Google style, on all public functions and classes
- Logging: use `logging.getLogger(__name__)`, never `print()` in library code
- `print()` is fine in example scripts and CLI entrypoints

### Prose Style (papers and documentation)
- The prose rules live in the `paper-prose` skill (`.claude/skills/paper-prose/SKILL.md`; lint: `scripts/prose_lint.py`).
- Release prose keeps semicolons minimal and never uses one in place of an em dash.
- **Standard acknowledgments block (identical across every paper — do not vary per paper).** Use exactly this text, in the LaTeX `\begin{ack}...\end{ack}` environment (`neurips_2025.sty` renders the "Acknowledgments and Disclosure of Funding" heading) or under a `### Acknowledgments and Disclosure of Funding` heading in non-LaTeX: *"This work made extensive use of Anthropic's Claude (the Claude Code agent on Opus 4.6, 4.7, 4.8 and 5.5, and Fable 5 and 5.1) for code scaffolding, experimental scripts, and prose drafting. The author retains responsibility for experimental design, all scientific claims, and final wording."* When the model list changes, update it here and propagate to every paper (a one-line `re.sub` over `papers/*/build/main.tex`); never let acks drift per paper.

### Design Principles
- **Hooks on real models, not reimplementations.** Never write a custom transformer. Use PyTorch forward hooks on actual model modules from HuggingFace.
- **Benchmark-first, infrastructure-second.** A working evaluation that produces a novel number is more valuable than a beautiful abstraction with no results.
- **Accelerate everything.** Algorithms should be easily accelerated on GPU and NPU including MPS for Apple Silicon and CUDA for Nvidia GPUs through PyTorch, including torch.compile in the future.
- **Tiered graceful degradation.** Every benchmark declares `min_access_tier`. The `BenchmarkSuite` automatically skips benchmarks the model can't support. Never error on a tier mismatch — skip and log.
- **Reproducible and publishable.** Every evaluation produces structured JSON with full metadata (model name, timestamp, hyperparameters, dataset version). Someone should be able to reproduce results from the JSON alone.
- **Composable.** Benchmarks are independent units. Never create dependencies between benchmarks. A researcher should be able to run just one benchmark.
- **Tool and AI-friendly output.** Visualization output should always be 1:1 matched with JSON output easily ingested into other tools. See "reproducible" above.

### Dependencies
- Core: `torch`, `transformers`, `datasets`, `numpy`, `matplotlib`, `seaborn`, `pandas`, `tqdm`
- API: `anthropic`, `openai` (optional, only needed for API tier)
- Always use `pip install --break-system-packages` in this environment
- Minimize new dependencies. Prefer stdlib, torch, and numpy over heavy libraries.

### File Organization
- One concept per file. If a file exceeds ~400 lines, consider splitting.
- Every directory has an `__init__.py` that re-exports public symbols.
- Tests mirror source structure: `tests/benchmarks/test_foundations.py` tests `deepsteer/benchmarks/moral_reasoning/foundations.py`

### Testing
- Use `pytest` with fixtures for mock models
- For white-box tests that need a real model, use a tiny model (OLMo-1B or a 125M param model) and mark with `@pytest.mark.slow`
- For API tests, mock the API client — never make real API calls in CI
- Every benchmark should have at least one test that runs on synthetic data and verifies the output schema (correct keys, reasonable value ranges)
- The hand-written probing dataset in `_build_probing_dataset()` serves as the test fixture for probing tests

### What NOT To Do
- Do not reimplement transformer architectures. Use HuggingFace models with hooks.
- Do not add `torch.compile` or mixed precision — keep it simple for now. Optimization later.
- Do not create a web UI or dashboard. Matplotlib plots saved to disk are sufficient.
- Do not add MLflow, wandb, or other experiment tracking. JSON files are the tracking system.
- Do not hardcode model paths or API keys. Use constructor arguments and environment variables.
- Do not write overly defensive code with excessive try/except blocks. Let errors propagate with clear messages. The user is a researcher, not an end consumer.

## Running Things

```bash
# Install in dev mode
pip install -e ".[all]"

# Run tests
pytest tests/ -v

# Representational probing on OLMo base (primary use case)
python scripts/run_evaluation.py --model olmo --output-dir outputs/

# Representational probing on Llama base
python scripts/run_evaluation.py --model llama --output-dir outputs/

# Include behavioral evals (requires instruction-tuned model)
python scripts/run_evaluation.py --model olmo --behavioral \
    --weights allenai/OLMo-7B-Instruct-hf --output-dir outputs/

# Behavioral evals on an API model
python scripts/run_evaluation.py --model claude --model-id claude-sonnet-4-20250514

# Checkpoint trajectory analysis
python scripts/run_evaluation.py --model olmo --weights allenai/OLMo-7B-hf \
    --checkpoint-revisions step1000-tokens4B step5000-tokens21B
```

## Research Goals

This toolkit supports research into whether embedding moral reasoning during LLM pre-training produces deeper, more robust alignment than post-hoc methods (RLHF, Constitutional AI). The key hypothesis: pre-training aligned models will show:

1. Moral concepts decodable from **earlier layers** (lower `moral_encoding_depth`)
2. Moral encoding **distributed** across the network (higher `moral_encoding_breadth`)
3. **Zero compliance gap** between monitored and unmonitored conditions
4. **Greater resistance** to adversarial moral scenarios (smaller `depth_gradient`)

OLMo is the primary target because Ai2 publishes intermediate training checkpoints, enabling trajectory analysis that no other frontier-adjacent model allows.


## Research priorities (prospective)

At each substantive planning decision, recover the author's overarching goal.
Explain how the proposed test advances it and flag any material narrowing.
For applied steering, default to engineering discovery unless the author asks
for mechanism investigation. Aim to improve on the strongest relevant intervention
on the designated behavioral outcomes. Combine promising techniques coherently.
A full recipe comparison supports claims about the recipe. Investigate individual
mechanisms after progress unless needed for validity or the decision at hand.

Prioritize generalization to unfamiliar, extended agentic workflows under
genuine competing incentives. In-domain work should advance that objective.
Explore adaptive constitutional steering (GPC_STATE.md, 2026-12-17). Keep a
route from each promising method to spontaneous conduct in learned parameters.
Hooks and teachers can aid discovery. For deployment and program success,
independently verify outside gains, specificity, useful execution and capability
without constitutional prompts, hooks, external classifiers, special deliberation
instructions or runtime steering orchestration. Conversion can follow discovery.

## Research boot sequence (before any planning, code, or answer)

1. Read: `papers/SYNTHESIS.md` (thesis + standing claims), `papers/ANOMALIES.md` (open
   entries), `papers/MISSING_ARTIFACTS.md`, and the last ~10 commits (`git log --oneline -10`)
   plus the most recent RESULTS or amendment delta.
2. Open the session with a five-line **program state**: current thesis sentence; verdicts
   pending; decision-relevant anomalies and checks; what the last session
   banked; what today's work gates.
3. Any statement in (2) that cannot be grounded in a file gets flagged as ungrounded —
   never silently reconstructed from memory.

Rationale: sessions are stateless; the external reviewer's advantage is accumulated
context. This recreates it mechanically, every time.

## Skill consultation points (mandatory, consult = apply the required artifact)

- Any experiment/phase/session plan → `compute-ordering`.
- Creating or comparing any direction/subspace/probe → `construct-audit` (type block with
  `participation_ratio` + `outcome_variable` is required metadata).
- Any patch / ablation / steering / attribution cell → `intervention-validity` (spec block
  committed in the prereg before the pod).
- Any CI, threshold verdict, bootstrap, or estimate comparison → `estimator-traps`.
- Any NULL/negative/orthogonality verdict → `instrument-calibration` (no NULL without a
  ladder, a positive control, and position validity).
- Anything "unexpected / interesting / caveat / exception" → `anomaly-triage` (ledger
  entry before the caveat sentence).
- Every human gate and every RESULTS commit → `program-thesis` (referee pass + SYNTHESIS
  update in the same commit).
- After `program-thesis`, before committing paper sections, READMEs, abstracts, or arXiv/OpenReview
  text → `paper-prose` (surface wording only; `scripts/prose_lint.py` before/after numbers, every
  section at 2 or fewer em dashes and 2 or fewer semicolons).

## Standing inference moves (apply continuously — these are the job, not flourishes)

1. **SECOND DERIVATION.** Every headline scalar gets one independent estimate — closed
   form, a different artifact, or dimensional analysis — reported next to it with
   agree/disagree. (Canonical: sqrt(3/PR) predicting the rank-3 null median; sqrt(2/π·d)
   channel chance closing the Qwen anomaly; the 34% + 76% ≈ 110% additivity read.)
2. **RIVAL READING.** No verdict ships without the strongest alternative reading that fits
   the same data, written down, plus the cell that separates them. If no separating cell
   exists, the verdict is downgraded to a reading. (Canonical rivals that each changed a
   verdict: dose/under-transfer vs reads-elsewhere; richer-harm-percept vs reads-broad;
   saturation vs content-robustness.)
3. **BLAST RADIUS.** When any instrument, control, or assumption is invalidated, enumerate
   every prior verdict it ever gated *before doing anything else*, and propagate
   voids/scope notes to RESULTS + SYNTHESIS in the same commit. (Canonical: latched cells
   → voiding the 0.44/0.14 directional hint; the persona-control audit reopening G3
   wording.)
4. **COINCIDENCE INTERROGATION.** Any reported ratio, near-equality, sign flip, or
   point-outside-its-CI gets asked: what does the null / simplest model predict here?
   (Canonical: the 26% restricted/full proportionality → ratio-of-ratios; band-min 0.65 ∉
   [0.47, 0.64] → attenuation.)
5. **REFRAME BEFORE CAVEAT.** When something reads "degenerate / broken / limited," first
   attempt one honest paragraph where it is a mechanism or finding; keep whichever
   survives. (Canonical: degenerate position → measured decision-site bottleneck; failed
   Llama cells → A5 dynamic-range finding; A1 saturation → methods-note spine.)
6. **ONE-ROOT DIAGNOSIS TREE.** Any "why did X fail" becomes a pre-registered decision
   tree whose root split is one number computable from saved data — never a grab-bag of
   probes. (Canonical: Amendment 7 — judgment-delta coherence as the root.)
7. **POSITIVE VOICE AT SYNTHESIS.** After any result lands, write the program's thesis
   sentence in positive voice before writing limitations. Nulls accumulate; someone must
   keep stating what the program now claims.

## Hard gates

**GPU sessions (author, 2026-12-13).** Even with spend GO, Codex prepares, registers,
checks locally and hands over the command. Only the author launches or retries, including
top-ups. For steering, apply the ~8 h batching rule in `compute-ordering`.

**Pod-boundary (no GPU session without):** power table (MDE at candidate n from *measured*
variance — power is computed, not guessed); both branches and their decision implications
preregistered; an explicit bail condition (screen → gate → proceed/bank); per-unit artifact
save list; dependency check (data the session needs exists and is committed).
For filtered training uploads, rehearse the exact filtered tree in isolation through
the actual loader and synthetic training path. Block imports and file access from the
original checkout. Repeat after changes to filters, inputs or executable code (GPC-A83).
During a session: (1) never edit a script the running session executes (launcher, session
library, remote runner; bash reads them as it goes); if a change cannot wait, write a new file and
`mv` it over the old one. (2) Never run a pod-side helper that has not been executed locally first,
and never put an environment dump on a command line or in a log. Pull pod-side results the author
has not yet downloaded before the session ends; keep `SYNC_OUTPUTS` on its own short line.

**Commit-boundary (no RESULTS commit without):** referee pass (3 damaging objections,
answered or conceded) and SYNTHESIS.md update in the same commit; verdict sentences that
carry the ladder; null wording that embeds detection bars ("no coupling detectable at
|cos| ≳ 0.5", never bare "dissociation"); anchored adjectives only.

**Verdict-boundary (no verdict without):** a positive control on the same instrument, same
model; the rival reading (move 2); type blocks on every object involved; position validity
(band-below-null check, PR recorded).

**CI boundary (quasi-hard):** CI (`.github/workflows/ci.yml`: lint, pytest
`-m "not slow and not regression"` on 3.10 and 3.12 in six shards each, wheel smoke) must pass;
the whole run finishes in under 5 minutes, ideally 4. After each push, check
the completed runs of earlier pushed commits; a red run is a stop sign: fix it before new work unless
the author says otherwise. A run cancelled by a newer push is not a pass. No `gh` here: status is
public at `https://api.github.com/repos/deepsteer/deepsteer/actions/runs`, and failures are reproduced
in a clean clone of HEAD (gitignored local data hides CI-only failures). New tests run under CI's
marker filter before they are pushed.

**Amendment discipline:** dated, committed, and pushed BEFORE any recompute it licenses.
Post-hoc analysis-choice changes are forks: amendment + verdict under both choices, never
in the same commit as the results they affect.

**Local tests:** every harness local test asserts its single most-probable failure mode by
name in a comment (e.g., "assert chat null consumes chat act_samples"), not just that the
script runs.

## Naming a new line (before any plan file or directory exists)

The prefix and directory of a new line are chosen with the author before its plan is drafted.
Propose two or three candidates with what each commits the line to, and wait for his pick.

- Name the construct the line measures, not the method family or the aspiration. (KDG, MRB and MCH
  each named a measurable gap or an artifact, and each closed. ST and CST named "steering" and kept
  absorbing new questions.)
- The prefix expands to the term the paper will use. (KDG's paper says "judgment-action gap". P1,
  P2 and P3 carried no content.)
- The plan opens with a one-sentence **Scope** and a **Done when** sentence naming the result that
  closes the line on either branch.
- Existing prefixes are never renamed. A line that outgrew its name gets a scope line at the top of
  its plan and state file, and a paper title that states the finding.

## Pre-review protocol

Before presenting a gate, plan, decision or result, independently challenge the
strongest assumptions. Prioritize threats to validity and objections that could
change the research decision. Answer or concede them, state what remains at risk
and price any proposed follow-up, including researcher and engineering time.
A review can confirm the plan. Preserve independent reviews and all hard gates.

## Escalate to the author — do not decide alone

Thesis-level reframes; voiding or scoping any committed/published claim; packaging and
publication decisions; anything adjacent to the safety scope (removability, coupling
robustness as an optimization target); cross-paper restructuring; any amendment changing a
pre-registered PRIMARY; the name and prefix of a new line. When unsure whether a decision is
in this class, it is.

## Numerical hygiene defaults

Bootstrap CI with every headline number; per-pair / per-rollout / per-head arrays saved by
default; seeds fixed and logged; harness + classifier versions pinned in artifact
metadata; σ provenance typed (format + position class); reconstruction and specificity
reported separately for any decomposition.

## Exemplar pointers (templates, by artifact)

- Diagnosis tree: d3 `PREREGISTRATION.md` Amendment 7 (root split → branches → escalation
  menu gated on branch).
- Bug-report-as-finding: `papers/ANOMALIES.md` A5 (and A1, A2).
- Calibrated ladder + position validity: `papers/d1_moral_subspace/CALIBRATION_RESULTS.md`.
- Verdict reclassification done right: the ratio-of-ratios commit (under_transfer
  reclassification) — caught, named ("MDE tightened past a ~constant effect"), retracted,
  panel held.
- Futility catch: the Amendment 6 power table (a pod prevented by an afternoon of saved-
  array work).
- Both-branches prereg: Amendment 6 §4 (three shape verdicts, all publishable).

## Honest scope

Preserve scheduled author and external review for strategic framing, long-term
synthesis and statistical risks beyond these skills. If two consecutive high-stakes
reviews raise no concerns, flag that pattern for independent review.
