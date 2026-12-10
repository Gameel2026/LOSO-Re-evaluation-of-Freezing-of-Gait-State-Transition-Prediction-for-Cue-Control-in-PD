# MX-5: Pre-specified evaluation of an anticipation-targeted cue controller

Status: DRAFT v0 (9 December 2026). Not yet registered. Registration takes effect at the GitHub commit that adds this file. No output of this plan is computed before that commit.

This plan may be amended. Any amendment is added as a dated, append-only section before the analysis it affects is run, and the reason is stated.

---

## 1. Purpose

The detection controller (MX-3 and MX-4) is trained on Pre-FoG, FoG and Post-FoG windows together. Its operating point maximises window-level F1. Both choices favour windows inside the episode, so the controller can detect freezing without activating before it.

This plan tests a controller built for anticipation:

- its model is trained to separate Pre-FoG windows from NoFoG windows only;
- its operating point is chosen for event-level timely activation;
- its cue burden is matched to the detection controller.

It asks whether this controller activates at least 1 s before onset more often than:

- a validated chance reference;
- the detection controller;
- a movement-only baseline.

---

## 2. Disclosure

- MX-5 was written after the seed-42 and seed-1 results of MX-3 were seen. In those results the detection controller exceeded the chance reference for detection but not for timely activation.
- MX-4 results for FoG-STAR and tdcsfog were not seen when this plan was written.
- No output of the controller defined here exists before registration.

---

## 3. Cohorts and shared components

| Cohort | Inputs reused | Role |
|---|---|---|
| Twente | MX-3: windows, labels, A+G4 features, validated references, the detection controller and B-MOVE | confirmatory |
| FoG-STAR | MX-4: windows, labels, features, validated references and the detection controller | confirmatory |
| tdcsfog | MX-4: windows, labels, features, validated references and the detection controller | confirmatory |

- Every cohort keeps the training-row rule of its own plan: NoFoG subsampled 3:1 in MX-3, all rows in MX-4.
- Every cohort keeps its seeds (42 primary; 1–4), LOSO folds and nested selection (top 23 features by mutual information inside every inner fold, 100 trees everywhere).
- The chance reference for timely activation is the primary reference already selected for that cohort in MX-3 or MX-4.

---

## 4. Anticipation controller (A)

### 4.1 Model

- **Training windows:** NoFoG and Pre-FoG windows (4 s) with a complete 4 s history. FoG and Post-FoG windows are not used for training.
- **Target:** Pre-FoG (1) versus NoFoG (0).
- **Forest:** a random forest with 100 trees and balanced class weights.
- **Scoring:** every window of the held-out patient is scored.
- **Out-of-fold scores:** the inner 3-fold (grouped by patient) gives out-of-fold scores for all training windows. The inner folds use the same nested selection.

### 4.2 Operating point

- **Grid:** hysteresis (θ_on, θ_off) on the registered grid.
- **Burden target:** in each outer fold, the out-of-fold cue-on time of the detection controller of the same cohort, seed and fold.
- **Rule:**
  - Among grid points whose out-of-fold cue-on time does not exceed the target, choose the one with the highest out-of-fold timely activation (lead ≥ 1 s, event-level, pooled over training patients).
  - Ties go to the lower cue-on time, then to the higher θ_on.
  - If no point meets the target, the point with the lowest cue-on time is used.

---

## 5. Comparators

- **Detection controller (D):** the registered MX-3 or MX-4 controller, same cohort, seed and folds.
- **B-MOVE:**
  - Twente: the registered MX-3 baseline.
  - FoG-STAR: the same baseline, built as in MX-3 §5.3 from the FoG-STAR activity labels, with its operating point matched to the same burden target.
  - tdcsfog: no activity labels, so B-MOVE is not available.
- **Chance reference:** as in §3.

---

## 6. Outcomes

These are the MX-3 §7 definitions:

- coverage;
- timely activation with lead ≥ 1 s;
- timely activation with any lead;
- lead time of each activation;
- cue-on time;
- false cue deliveries per hour;
- false deliveries per non-FoG hour.

Each outcome is reported pooled, as an equal-patient-weight mean, and per patient.

---

## 7. Hypotheses and inference

The confirmatory family has eight tests on seed 42. All are one-sided, at α = 0.05 with Holm correction across the eight.

| Test | Cohorts | Hypothesis |
|---|---|---|
| **A1** | Twente, FoG-STAR, tdcsfog | timely activation (lead ≥ 1 s) of A exceeds the cohort's primary chance reference |
| **A2** | Twente, FoG-STAR, tdcsfog | timely activation of A exceeds that of D |
| **A3** | Twente, FoG-STAR | timely activation of A exceeds that of B-MOVE |

How the tests are run:

- **A1:** surrogate p-value from 1000 surrogates of A's held-out cue sequences.
- **A2 and A3:** patient-level sign flip of the pooled difference (100,000 draws).
- **Intervals:** BCa patient bootstrap (5000 resamples).
- **Other seeds:** seeds 1–4 are reported descriptively.

---

## 8. Pre-specified secondary analyses

1. A combined cue (A or D on). This is the practical cueing sequence: anticipation before onset, and continued cueing during the episode.
   - Reported outcomes: coverage, timely activation, false deliveries per hour and cue-on time.
2. The distribution of lead times of A, D and the combined cue.
3. False deliveries of A compared with D (pooled difference with BCa interval).
4. Per-patient results, and results without the three patients with the most episodes.

---

## 9. Execution

- **Dependencies:** Twente needs the MX-3 checkpoints of the same seed; FoG-STAR and tdcsfog need the MX-4 primary stage of the same seed.
- **Commands:** each cohort runs on its own (`python mx5_anticipation.py --cohort twente|fogstar|tdcsfog`). The Holm step runs once all three seed-42 results are present (`python mx5_anticipation.py final`).
- **Records:** each output records its machine. The code is committed before the run.

---

## 10. Limitations stated in advance

- The plan was written after the detection results of MX-3 were seen (§2). The confirmatory tests use only outputs created after registration.
- Burden matching uses the training-side cue-on time. The held-out cue-on time and false deliveries may still differ, and they are reported.

---

## Amendment 1 (9 December 2026)

Added after registration (commit 832cec8) and before the run.

**Results seen since registration.** The MX-4 seed-42 results of defog, tdcsfog and FoG-STAR were seen after the MX-5 code was written and before it was run. No MX-5 output on a full cohort existed at that point.

**Smoke test.** The code was tested to check that every stage runs. The test used at most 6 patients per cohort, 10 trees and reduced replicate counts. Its outputs are not used. Only its log lines and summary tables were displayed.

**Reference for tdcsfog.** MX-4 found no eligible reference for timely activation in tdcsfog (MX-4 Amendment 2). A1 is therefore not tested in tdcsfog. It stays in the family of eight with p = 1, so the other seven tests are adjusted over eight. It is reported as "not tested".

**Implementation details fixed before the run.**

- **Burden target:** the cue-on time of D on the training patients, computed from D's stored out-of-fold scores and its stored operating point.
- **Out-of-fold scores of A:** the inner folds use the same training patients and the same grouped 3-fold split as D in that fold.
- **B-MOVE in FoG-STAR:** trained on eligible non-FoG windows with the MX-3 §5.3 target. Its operating point is the grid point whose out-of-fold cue-on time is closest to the burden target.
- **Lead time:** the number of consecutive cue-on windows ending at the window before onset, in 0.5 s steps. Runs longer than 4 s are grouped.
- **Other seeds:** seeds 1–4 run when the detection controller of that seed exists.

---

## Amendment 2 (9 December 2026)

Added after the seed-42 runs of FoG-STAR and tdcsfog and before the Twente run.

**Equal-burden comparison.** Under the first operating rule the compared controllers ran at different cue-on times (FoG-STAR held-out cue-on: A 4.8%, D 32.6%, B-MOVE 48.6%). A comparison of timely activation is only interpretable at equal alarm burden. The confirmatory comparisons therefore use one rule for every controller:

- In each fold, every controller is set to the same out-of-fold cue-on time, the burden target of §4.2. The on-threshold is found by binary search over the distinct score values. Equal scores are ordered by the mean score of the preceding 4 s, then by a seeded random term.
- Hysteresis gaps 0, 0.1, 0.2 and 0.3 are searched. Among gaps within 5% (relative, at least 0.5 percentage points) of the target, the gap with the highest out-of-fold timely activation is kept.
- The controllers are A, D* (the detection model's scores under this rule) and B-MOVE* (the movement model's scores under this rule). They then differ only in what the model was trained to recognise.
- A1–A3 are tested with these cues. The first operating rule and the registered D are reported alongside.
- **Burden curve (secondary):** the same rule at cue-on times of 5, 10, 15, 20, 30, 40 and 50%. A is compared with D* and B-MOVE* by the mean difference over these points (patient sign flip).

**Calibrated intervals.** Under G0 the 95% BCa interval covered less than 95% in some cohorts. The nominal level is therefore calibrated (Loh 1987). For each controller, cue processes with its own cue-on time and mean run length are generated on the cohort's label structure. The smallest level from 95% to 99.9% whose coverage reaches 95% in 400 replicates is used. Its coverage is verified in 400 further replicates. Differences between controllers are calibrated the same way. The uncalibrated 95% interval is reported next to it. The same procedure is applied to the MX-3 and MX-4 intervals.

---

## Amendment 3 (9 December 2026)

Added after the equal-burden runs of FoG-STAR and tdcsfog and before the Twente run.

**False-alarm budget.** At equal cue-on time, A produced more false deliveries than D*. About half of A's false deliveries lasted 1 s or less. The confirmatory comparison therefore gives every controller two budgets taken from the registered D in the same fold: its out-of-fold cue-on time and its out-of-fold false deliveries per hour.

**Candidate operating points.** Score smoothing (causal mean over 1, 2, 4 or 8 windows) is crossed with hysteresis gaps 0–0.3. Each candidate is set to the cue-on target as in Amendment 2. Among candidates within the false-delivery budget, the one with the highest out-of-fold timely activation is kept. If none is within the budget, the candidate with the fewest false deliveries is kept.

**Other analyses.**
- The cue-on-only variant (same candidate set, no false-delivery budget) and the burden curve are reported as secondary analyses.
- Because held-out cue-on time can differ from the training target, the curve comparison is also made with the comparator interpolated at A's held-out cue-on time.
- A pooled test across cohorts (patient sign flip) is added as a secondary analysis.

**Calibration margin.** The calibrated level is the smallest level whose coverage in the selection replicates reaches 95% plus a one-sided 90% Monte Carlo margin (96.4% with 400 replicates). This keeps the coverage in the verification replicates at or above 95%. The same rule applies to the MX-3 and MX-4 intervals.

**Chance reference.** A1 uses the primary reference of the cohort after MX-4 Amendment 4, which adds R-ALIGN.

---

## Amendment 4 (9 December 2026)

**False-alarm frontier.** A single false-delivery budget, the one of the registered D, shows the comparison at one point of the trade-off between timely activation and false deliveries. The comparison is therefore made along a frontier. At the cue-on target, each controller's operating point is chosen as in Amendment 3, for false-delivery budgets of 1, 1.5, 2, 3, 4 and 6 times the registered D's out-of-fold rate. A is compared with D* and B-MOVE* at each budget, and by the mean difference over the six budgets (patient sign flip). The single-budget result of Amendment 3 is the first point of the frontier. Because held-out false-delivery rates can differ between controllers at the same budget, A is also compared with each comparator at A's held-out false-delivery rate. The comparator's frontier is interpolated there, and held at its last point beyond its range.

---

## Part B: BRACE (9 December 2026)

**Aim.** Build a controller that anticipates freezing more often than detection-based controllers at the same cue time and the same false-alarm rate.

**Model.** BRACE (Baseline-Relative Anticipatory Cueing under alarm-budget Constraints) has three components:
1. An anticipation-targeted model (A, §3).
2. An adaptive score representation, chosen within the training patients of each fold. The candidates are A's absolute score and baseline-relative versions of it: the departure of A's score from its own causal mean over the preceding 15, 30 or 60 s of the recording, mapped to (0, 1). D*-REL is given the same candidates, built from the detection model's scores.
3. An operating point constrained by two budgets: cue time and false deliveries (Amendments 3–4).

**Development and validation.** The components were compared on tdcsfog, FoG-STAR and Twente. In Twente the baseline-relative score alone did not improve on A, so the representation is chosen per training set. Multimodal FoG, DAPHNET and defog are evaluated with the final model.

**Outcomes.**
- **Main outcome:** BRACE minus D* in timely activation, averaged over the false-alarm frontier, in each validation cohort (Holm over the validation cohorts). The validation cohorts are also pooled (patient sign flip).
- **Secondary outcomes:** the strict-budget point; BRACE versus chance; and the 2 × 2 ablation of training target (detection, anticipation) × score (absolute, baseline-relative), that is D*, D*-REL, A and BRACE. Burden curves are also reported.
- **Order of runs:** within each cohort, seed 42 is completed (A and the budget stage) before seeds 1–4.

