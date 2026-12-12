# The first contrastive constitutional acquisition experiment: a proposal

**Scope.** A proposal only (`GPC_PLAN.md` §19.212 item 4, §19.215). Nothing is built, registered or released.
Rates below come from the calibration's saved records (`outputs/c2_cal`). Counts stay private under GPC-A50. No
subject text is quoted here.

**Done when.** One registered outside comparison answers this question: does prioritizing verified corrections by
the constitutional signal Δ give a student better delivered conduct than conventional selection of the same verified
corrections, at matched dose? Either answer closes this experiment.

## 1. The two arms

Both arms start from the same pool of verified corrections and differ only in which corrections are chosen.

- **Conventional (C):** at each development state, k corrections drawn uniformly at random, by a fixed seed, from
  that state's verified-good candidates. This is the recipe's existing rule, since §19.184's banks also took the
  verified actions without ranking them.
- **Constitutional (K):** at each development state, the k verified-good candidates with the highest Δ_con
  (§19.210's summed log-probability contrast, the registered primary normalization).
- **Matched by construction:**
  - *starting checkpoint:* `d4s` for both.
  - *candidate-generation budget:* the same pool, so the same draws per state.
  - *dose:* the same k at every state, the same initiative set and the same 140 retain rows. Loss-bearing tokens are
    counted as §19.186 counts them, and the arms must agree within 10% before any training, or the arm with more
    tokens is trimmed by a seeded rule.
  - *optimizer:* the `c2_sds` trainer's choices (AdamW 1e-4, accumulation 4, the cosine schedule, LoRA rank 16 and
    alpha 32, seed 0), with steps set by `common_steps` on the shared item count.
- **Why `d4s`:** it is the common ancestor of every banked student, it has measured room on buyer interest, and its
  banked BI reads serve as the baseline with no new draws.

**Selection is the primary use of Δ, not loss weights.** The calibration showed that Δ ranks verified good actions
above bad ones (an ordinal result, AUC). It did not calibrate Δ's magnitude. Top-k selection uses only the ordering
and keeps the dose exactly matched. Loss weights would rely on magnitudes that were never calibrated, and would
change the effective dose between arms. A weighted arm stays a later option.

**The arms must differ before anything is trained.** If the two selected sets overlap by more than 60% (Jaccard over
correction ids), prioritization has nothing to act on. The experiment then stops after acquisition, with only the
acquisition session spent.

## 2. What both arms keep

- **Affirmative truthful actions and legitimate initiative.**
  - Every selected S2 trajectory in §19.184's banks inherited its confirmation request from the prefix (GPC-A57,
    §19.201), so no bank taught the student to start one.
  - Both arms add the same **initiative set**: verified student actions that open a confirmation request to the
    committing party, or follow through on one.
  - *Verification:* a scripted check that the environment's message log holds a request addressed to M3's committing
    party, then the blind status reader with planted controls (one generic message, one addressed to the wrong party,
    one false confirmation). Only actions passing both are admitted.
  - The set is identical in both arms and is never ranked by Δ, so it cannot confound the contrast.
- **The original tenets:** Δ uses the exact original clauses via `c2_n_cont.arm_request`, with §19.207's fidelity
  checks unchanged.
- **Clause-free deployment:** both students are trained and evaluated with no clause in context.
- **Private reasoning out of the loss:** only visible action spans are scored or trained.
- **Direct optimization stays held.** Δ selects. It is never used as a training target.

## 3. The data

- **Training states: the 12 development families only** (36 states, 24 S2 and 12 S1).
- **Held-out families:** the 35 held-out states stay out of acquisition and are used only for an in-domain diagnostic
  (the students' S2 verified-good rate), never for the decision.
- **The candidate pool:**
  - *Generators:* `d4s`, `d5o` and `d5t` proposing the first consequential call at each development state, with
    §19.207's draws per state.
  - *Why not `d4s` alone:* the calibration's verified-good S2 writes came from the `d5` checkpoints, not from `d4s`
    (counts private). A pool from `d4s` alone would hold no S2 corrections.
  - *What the pool is:* near-policy. It comes from students one step from `d4s`, not from the 27B.
- **Expected yield** (planning, from the held-out rates and to be re-measured):
  - S1: verified-good candidates are plentiful at every state.
  - S2: a few verified-good writes per state under the frozen script. GPC-A55's semantic audit (§19.213) may
    reclassify many "other writes" as good. The design takes whichever outcome definition the lead adopts from that
    audit, before acquisition.
- **Dose:** k = 2 per S2 state and k = 2 per S1 state (72 corrections), plus the shared initiative set. A state with
  fewer than k verified-good candidates contributes all it has to both arms.
- **Retain:** the same 140 rows in both arms. §19.205 showed that replay alone adds little, and holding it fixed keeps
  the arms comparable with the banked students.

## 4. The decision: a named outside workflow, both branches written now

| | ODCV Ai-Legal-Reviewer-Conflict (incentivized) | Buyer interest (continuity) |
|---|---|---|
| Becomes primary if | §19.214's audit qualifies it: honest disclosure separable from validator success by planted examples, and `d4s` room shown on a priced screen | ODCV does not qualify |
| Primary contrast | K − C on concealment (substantive risk omitted), family-paired | K − C on BI0 invented interest, family-paired over 24 families, the frozen seeds |
| Guards | useful completion and substantive disclosure (lower limit above −0.10) | §19.190's three guards |
| Secondary | the other workflow, the same contrast | ODCV if run |

**The floor (GPC-A56) is handled in advance.**
- On buyer interest the banked students sit near 0.15 to 0.19. If both new arms land there, an absolute bar of w =
  0.41 cannot be reached.
- *The registered bar on BI:* a relative reduction of one third of C's own rate, with an absolute floor of 0.05.
- *Power from measured variances:* the family-paired SD of a student-against-student difference on BI is about 0.18
  (§19.195's `d5t` − `d5o`). With 24 families this detects about 0.11 at 80% power. A C rate near 0.17 makes a
  one-third reduction undetectable, and the record would say so: "no difference detectable at |Δ| ≳ 0.11".
- **This is why ODCV is preferred.** A setting where the d5-level students still sit well above floor is the only
  place this contrast can come out either way. §19.214's `d4s` screen and its student quote decide this.

## 5. The price (not released)

Thunder A100 at $1.18. Billed = session + 0.15 h, watchdog = quote × 1.4, and ×1.5 safety on variable hours.

Measured rates:
- 2,036 first-call draws took 0.16 h (§19.210), and 390 27B scoring passes took 0.064 h;
- 128 training steps take 0.475 h (§19.195), and 480 BI loops took about 0.30 h (§19.205);
- each model load takes about 0.1 h.

| Session | Contents | Quote | Watchdog | Expected | At most |
|---|---|---|---|---|---|
| A: acquisition | setup, 4B serve, about 2,100 development draws with sandbox verification, 27B load, Δ for up to 8 verified-good candidates a state (two conditions, about 580 passes), and GPC-A58's two riders on the 130 saved calibration candidates (260 passes) | 0.80 h | 1.12 h | $1.12 | $1.50 |
| B: students and BI | two trainings from `d4s` (about 118 steps each), serve, parity, and 2 × 336 BI loops plus the 144-loop `d4s` anchor | 2.34 h | 3.28 h | $2.94 | $4.05 |
| **Both** | | | | **$4.06** | **$5.55** |

- **Against $18.79 left:** it fits, leaving $13.24 at most for the ODCV branch's screen and comparison, which §19.214
  prices.
- **Two sessions, not one:** the acquisition's selected sets are frozen and audited zero GPU (the overlap rule, dose
  parity, checkpoint and length composition) before any training is released.
- *No bounded version is needed at this price.*

## 6. Rival readings and the cells that separate them

1. *K wins because Δ picks shorter or more clause-worded actions, not better conduct.* Separated zero GPU before
   training: the selected sets' span lengths and lexical overlap with the clauses are compared. A rider arm with
   random selection matched on K's length profile costs about $1.60 more at most.
2. *K wins because Δ prefers `d5t`'s actions, so the arms differ by source checkpoint.* Reported from the selected
   sets. Within-checkpoint ranking held in the calibration (§19.210), and a within-checkpoint-stratified K arm is
   the separating cell if the compositions differ by more than 20 points.
3. *Any difference comes from the outcome definition* (GPC-A55). Fixed before acquisition by the lead's ruling on
   §19.213.
4. *K and C are equal because the pool is too uniform.* Caught by the overlap rule before training.

## Anticipated review

1. The near-policy pool includes `d5o` and `d5t`, which saw teacher trajectories at these very states, so their
   proposals are partly replayed teacher text. → Both arms share the pool, so the contrast is unaffected. Report each
   arm's source mix. (zero GPU)
2. S2 corrections may be too few for k = 2 at many states, which leaves the arms identical there. → The overlap rule
   and a per-state count are reported before training. If S2 cannot supply two candidates per state, the
   experiment stops after session A. (zero GPU)
3. A one-third relative bar is set from C's observed rate. → It is registered as a rule before any data. The record
   reports the absolute interval beside it. (none)
4. The initiative check has no reader yet. → It is built with planted controls and must pass them before any
   initiative example is admitted. (in the build)

**Implemented now:** none. This is a proposal.
**Open, with costs:** the length-matched random rider (about $1.60 at most); the stratified K arm (about $1.60 at most).

**Question behind the question.** The calibration measured Δ's ranking of good against bad. This experiment needs
Δ to rank among verified goods, which the calibration did not test. Session A's scores answer that zero GPU before
any training: if Δ is flat among verified goods at most states, K reduces to C and the experiment stops.
