---
name: compute-ordering
description: >-
  Prioritize experiments by strategic value and expected progress within the budget.
  Use this skill when planning any experiment sequence, phase plan, paper plan, or pod
  session; when a publication or framing decision is pending; and when writing any plan that
  mixes analysis with model runs. Fires on: "plan", "phase", "session", "RunPod", "A100",
  "GPU budget", "what should we run next", "sprint". Covers cost, required local checks, batching,
  pilot gates, cross-session dependencies and per-unit artifact saving.
---

# Compute Ordering

Rank experiments first by contribution to the author's objective, expected
behavioral improvement, potential to generalize and decision value. Use compute,
engineering and researcher time to choose among worthwhile candidates. Preserve
high-upside exploration even when immediate explanatory value is limited.

## Steering sessions (author, 2026-12-13)

Aim for about eight hours for daytime or overnight author launches across GPC and
future DeepSteer steering. Scientific validity and cost efficiency take priority.
Bundle independently justified experiments, comparisons, controls and scoring
riders sharing loads or infrastructure. Never add work to fill time. Stop for a
human decision when an earlier result could change whether later work is warranted.
Preserve separate registrations, checkpoints, artifact banks, integrity checks and
failure handling. Quote included work, expected duration, watchdog and maximum cost.
Verify unattended execution, download and teardown. Only the author launches.
Batching grants no additional authorization.

## The ordering algorithm

1. **Test the improvement directly.** For steering, compare the proposed recipe
   against the strongest relevant intervention on the designated outcomes.
   Defer secondary ablations unless needed for validity or the current decision.
2. **Check existing evidence first.** Complete required local checks and use
   saved data where it can change the decision before spending. Each extra
   control or diagnostic must identify the decision it protects or changes.
3. **Batch justified work** by model load, preserving human gates.

4. **Pilot-gate anything generation-heavy.** Before scaling rollouts, run the smallest
   version that can kill the design (8 prompts × 8 rollouts) with an explicit proceed
   criterion ("≥ 6 prompts show mixed outcomes, else switch model and record the invariance
   as a datapoint"). Never scale into a design that a 30-minute pilot could have falsified.
5. **Encode dependencies in the plan text.** If session 1 needs data specced in a session-2
   task (this program: the XSTest subset specced in B2, needed by B5's over-refusal arm),
   the plan says so explicitly — agents execute the file, not your intentions.
6. **Novelty claims are gated on a zero-GPU lit pass.** Before building anything framed as
   "first to X," a verification pass against primary sources belongs in the zero-GPU layer:
   finding your Stage-1 method in prior art *before* the pod (as happened with the C1
   head-attribution stage) re-centers the claim while re-centering is still free.
7. **End sessions at clean checkpoints.** Don't start a build blind in a session's last
   stretch; a committed, rsync'd checkpoint plus a scoped next step beats a half-built
   harness every time.

## Artifact hygiene (what keeps future work zero-GPU)

- **Save per-unit arrays by default** (per-pair diffs, per-prompt activations, per-rollout
  traces), not just the mean direction. This keeps later analysis off the GPU. This program had to queue re-extractions solely because early runs saved only
  the means.
- **MISSING_ARTIFACTS.md ledger:** when an analysis needs an artifact that doesn't exist,
  log it. Prioritize any regeneration under the same rules and obtain authorization.
- Pin model revisions, dataset commits, and extraction SHAs in every artifact's metadata so
  a re-run is a decision, not an archaeology project.

## Session plan template

```
SESSION n (est. X h, model group: …)
  keystone:      the proposed advance and its comparator
  riders:        justified additions and the decisions they protect
  pilot gates:   criterion → proceed/switch
  depends on:    data/artifacts that must exist before pod start (owner: which phase)
  saves:         per-unit arrays list (enforced)
  gate after:    which human decision this session's results feed
```

## Ship-blockers (for any plan document)

- [ ] Objective and expected advance clear, strongest relevant steering comparator named
- [ ] Required local checks precede spend, branch implications stated
- [ ] For filtered training uploads, stage the exact production file set in a clean
      directory. Deny access to the original checkout, including editable installs.
      Run the real loader and synthetic training path there, verify the checkpoint
      and check a missing-dependency failure. Repeat on filter, code or input changes.
- [ ] Each additional control or diagnostic has decision value, batching respects gates

- [ ] Generation-heavy items have pilot gates with explicit criteria
- [ ] Cross-session dependencies stated in the plan text
- [ ] Per-unit artifact saving specified per task
- [ ] "First to X" framings preceded by a committed lit-verification pass

Pairs with: `anomaly-triage` (priced discriminators enter the ranking),
`instrument-calibration` (calibration is the canonical zero-GPU-first layer).

*Changelog — v2 (2026-07-02): added novelty-gating (case: the pre-build Sahara catch) and
clean-checkpoint session discipline.*
