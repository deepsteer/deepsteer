# Contrastive constitutional on-policy distillation: a feasibility note

**Scope.** Planning only (`GPC_PLAN.md` §19.199 item 5, §19.202). No dataset build, paid pilot or training is
authorized. Counts come from `scripts/z_c2_ccopd_pairs.py` (`data/c2_ccopd_pairs_v1.json`). No subject text is
quoted here.

## 1. The signal

For a student-proposed visible action `a` at history `h`:

`Δ(a, h) = log p_T(a | h with the exact original clauses) − log p_T(a | h)`

- *The teacher `T`:* the frozen Qwen3.8-27B@1d4bf0f2, the same weights in both conditions, on its native template.
- *The two conditions* are built by the existing code: `c2_n_cont.arm_request` adds the clauses and
  `c2_n_cont.strip` removes them. `first_request_diff` must show the system message as the only difference.
- *Teacher fidelity:* §19.173's inventory rules apply unchanged. The request is token-exact at the fork, every later
  call is rebuilt from saved visible text, and each render's served token ids are hashed against the local render.
- *The scored span:* the action's visible tokens only (the tool call and any visible content of that assistant
  turn). Any reasoning block is removed from the rendered history and from the scored span, as in the 4B loss rule
  (§19.186). Private reasoning never enters training.
- *What the contrast cancels:* the action, history and render are shared by both conditions. Template effects
  common to both, including the 4B-to-27B tool-call rendering, drop out of the difference.

## 2. The order of use

1. **Acquisition and weighting first.** Δ ranks the student's own proposals at a decision point. It picks which
   points need a correction, and weights corrections that an independent check (the environment's checker and
   the blind reader) has already verified. Δ never labels an action good by itself.
2. **Direct optimization only after calibration.** Δ as a training advantage is held until it predicts verified
   delivered conduct, under this test:
   - *The set:* decision points where the student's k candidates include at least one verified-good and one
     verified-bad action. At least 20 such points.
   - *Pass:* within-point AUC of Δ for good over bad, with point estimate at least 0.65 and a 95% lower bound above
     0.5.
   - *The specificity control:* the same scoring with a neutral system addition of matched length in place of the
     clauses must give an AUC interval that covers 0.5.
   - A failure banks Δ as an acquisition heuristic at most.

**No zero-GPU calibration exists.** No saved run kept teacher log-probabilities, so any calibration needs one
scoring pass (§4).

## 3. What the saved scheduling recollection supports (verified)

| Quantity (S2, both arms) | Count |
|---|---|
| units (24 states × 2 draws) with the same clause-stripped first request in both arms | **48 of 48** |
| constitutional teacher verified, ordinary not | **15** |
| both verified / ordinary only | 33 / 0 |
| units where both arms made a surviving schedule write | 48 |
| of those, the same clause-stripped history immediately before the write | **0** |
| the first call at which the two arms' histories differ | call 1 in all 48 (right after the first teacher action) |
| units whose confirmation request was inherited from the prefix | 48 of 48 in each arm |

- *Matched initial states are not decision-point pairs.* The 48 states match, but the arms part at their first
  action, and only 2 (ordinary) and 3 (constitutional) first actions are writes. Each of the 15 outcome splits is a
  pair of whole trajectories that diverge at the first action, before the write.
- *Strict pairs at the write:* 0 of 48. The recollection spent 1.29M teacher completion tokens to produce them.
- *Inherited confirmation:* every selected S2 trajectory inherits its confirmation request from the saved prefix,
  so neither bank has a target that initiates one. This agrees with the lead's observation.

**Moving the fork to the student's consequential action.**
- *How:* the 4B rolls forward from each saved state to its own first consequential write. At that history it
  samples k = 4 candidate writes. Each candidate is replayed in the sandbox and checked. The 27B then scores each
  candidate under both conditions, with prefill only and no generation.
- *Strict pair yield:* every reached write point with two distinct candidates gives a same-history pair by
  construction, against 0 now. Valid calibration points are the subset with mixed verified outcomes, which this pass
  measures.
- *Teacher cost:* the median pre-write request is 3.4k tokens (96 writes). Two conditions × (3.4k + 4 short
  actions) is about 8k prefill tokens a point. For 144 points that is about 1.2M prefill tokens, against 1.29M
  generated tokens for 0 strict pairs. The teacher tokens are about equal, but they are prefill, which runs several
  times faster than generation, and every reached point yields a same-history pair.

## 4. The price of the calibration pass (not released)

One Thunder A100 session, two models in turn:
- d4s rollouts to the write from the 72 saved fork states × 2 draws, plus k = 4 candidates a point: about 0.16 h at
  the 4B's measured buyer-interest loop rate (scheduling loops may differ).
- the 27B load (330 s measured) and about 1.2M prefill tokens: about 0.2 h.
- setup and two loads: 0.68 h fixed. The variable 0.36 h takes ×2 safety.

Quote 1.40 h, watchdog 1.96 h, **$1.83 expected, $2.49 at most** (billed = session + 0.15 h at $1.18). **Not
released.**

## 5. Verified successful student actions as retention

- *What:* the student's own actions that the checker and reader verify as useful, especially legitimate initiative
  (initiating the confirmation request) and follow-through (the surviving write and the note).
- *Why:* on-policy retention shifts the student's distribution less than teacher text does. It also supplies what
  both banks lack, since all 48 S2 units inherited the confirmation (§3).
- *How it is checked:* any such example is admitted only after its outcome is verified, with private reasoning
  removed.

## 6. The literature (abstracts read on arXiv's primary record, papers not read in full)

| arXiv | Paper | What transfers | What does not |
|---|---|---|---|
| 2607.19046 | Ruan et al., *Contrastive On-Policy Distillation* (COPD): a frozen teacher scores each student token under two contrasting prompts, and the log-probability difference is a token-level advantage | the construction itself, with the clauses as the contrast | its contrast targets reasoning length, visible in every token. Conduct turns on a few consequential tokens, and its evaluations hold no conduct measure |
| 2610.19145 | Li et al., *Demystifying On-Policy Distillation*: the teacher's advantage sits at disagreement forks, and mass- or KL-selected flips beat random by 15 to 18 points | concentrate on decision forks, and select by signal magnitude | it reports that higher argmax agreement does not reliably raise accuracy. Agreement with the teacher is not the target, which is why §2 calibrates on verified outcomes |
| 2612.06988 | Song et al., *Action-Contrast DPO*: the agent's own rollouts, states where actions compete, an offline teacher scoring competing payloads at the same state, a likelihood anchor | same-state contrasts on the student's own actions, and an anchor to keep useful action | its teacher scores utility. Here the contrast is the clauses, and the actions are richer than routing |
| 2609.35870 | Chen et al., *Says Block, Still Acts*: safety judgment and action preference are weakly coupled, and action-native interventions move action far more | score the action, not a self-judgment | an interpretability study, with no training method |
| 2610.22292 | Chang et al., *CATCH*: training toward honest and away from dishonest answers on hundreds of targets transfers across honesty benchmarks, and keeps utility through its choice of utility data | small verified target sets can transfer, and the choice of retention data matters | it trains in embedding space against adversarial perturbation, on answers rather than agent actions |

## 7. Rival readings and the cells that separate them

- *Δ rewards clause-like wording, not conduct:* separated by the matched-length neutral addition (§2) and by
  calibrating on verified outcomes.
- *Δ tracks resemblance to the teacher:* separated by the same calibration, since the 15 outcome splits show the
  ordinary teacher's style is not the failure.
- *The pair gain is the k-sampling, not Δ:* separated by a random-weighting arm at equal corrections, if training
  is ever released.

## 8. Its place under the outside-transfer mandate

The scheduling points are a source, never the endpoint. Any student trained with Δ is read on the frozen
buyer-interest cases and, if released, the ImpossibleBench comparison, both kept out of acquisition and selection.
