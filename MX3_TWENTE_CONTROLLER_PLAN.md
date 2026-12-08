# MX-3: Pre-specified evaluation of the cue controller on the Twente semi-free-living cohort

Status: DRAFT v0 (8 December 2026). Not yet registered. Registration takes effect at the GitHub commit that adds this file. No controller output or event-level metric on Twente is computed before that commit.

This plan may be amended. Any amendment is added as a dated, append-only section before the analysis it affects is run, and the reason is stated.

---

## 1. Purpose

The registered external evaluation showed that, in the home-protocol cohort with a lower-back sensor, neither coverage nor timing exceeded the chance reference. A model-independent bound, computed afterwards, indicates that this cohort carries close to no pre-onset information for that sensor. This plan asks a different question on a different cohort and sensor:

In semi-free-living recordings with a right-ankle accelerometer and gyroscope, does the cue controller (i) detect freezing and (ii) activate before onset more often than validated chance references and a movement-only baseline, under burden metrics that are not driven by segment fragmentation?

The plan applies the evaluation corrections that this work proposes (validated chance references, fragmentation-robust burden metrics, patient-level inference that does not rely on small-sample bootstrap coverage). It also removes the design issues raised in review (non-nested feature selection, ensemble-size mismatch, resampling look-ahead, unvalidated comparators).

---

## 2. Disclosure of prior contact with the data

- Data seen before this plan: every Twente window, label and metadata field. An earlier session inspected only the file structure (`inspect_dataset.py`, `inspect_npz.py`, `twente_inspection*.txt`).
- Exploratory analyses run before this plan (scripts and outputs kept in the project folder):
  - `precheck9_twente.py` to `precheck13_twente_onset.py`: timeline reconstruction, onset recovery, and the pre-onset information bound under unmatched, activity-matched and transition-matched controls.
  - `precheck14_fogstar_leakage.py`: effect of the release filter on pre-onset information, measured on FoG-STAR right-ankle data.
  - `precheck11_filter_leakage.py`: the same check on lower-back data.
- Not computed before this plan: any trained controller, any cue sequence, and any event-level metric (coverage, timing, false alarms, cue-on time) on Twente.
- Choices informed by the exploratory analyses are marked [E] below. They are reported as such in the paper.

---

## 3. Data

### 3.1 Cohort and source

- Twente All-Activities release (Delgado-Terán, 4TU.ResearchData, doi:10.4121/40e06061-f441-43b5-9235-006829206509, v1; method: Delgado-Terán et al., Sensors 2025, 25:1895).
- 21 people with PD who had FoG during recording. Right-ankle Movisens Move 4 sensor: tri-axial accelerometer and gyroscope at 60 Hz.
- The release was band-passed by the data providers (zero-phase 3rd-order Butterworth, 0.3–15 Hz) and windowed (2 s windows, FoG step 0.25 s, non-FoG step 1 s).
- The Walking-Turning release is not used.
- The mapping from file names to the patient codes inside the metadata is reported in a supplementary table, because the two differ.

### 3.2 Timeline reconstruction

Consecutive windows are joined where their samples overlap exactly (procedure in `precheck13_twente_onset.py`). A window that does not overlap its predecessor starts a new segment. Segments shorter than 8 s are dropped. The number of links, segments and hours per patient is reported.

### 3.3 Onset and offset

- Episode times are recovered from the release labelling rule: a 2 s window is labelled FoG when at least 25 % of it is FoG.
- For each run of FoG windows, the onset t0 and offset t1 are the medians of all values consistent with three conditions:
  - every FoG window of the run overlaps the episode by at least 30 samples;
  - the neighbouring windows on the FoG grid overlap it by fewer than 30;
  - every non-FoG window overlaps it by fewer than 30.
- Exploratory result [E]: all 1300 runs were feasible, and the median onset uncertainty was 0.23 s.
- The width of the feasible interval is reported.
- Episodes whose feasible onset width exceeds 0.5 s are kept but flagged. Section 9 analyses them separately.

### 3.4 Activity annotation

- Activity comes from the release metadata (Sitting, Standing, Walking, turning, small steps, Lying).
- Pre-onset windows covered only by FoG windows have no activity in the release. They take the last annotated activity of the same segment [E: 1065 windows].
- Activity is used only to train the movement-only baseline (§5.3), to build the activity-locked null and reference (§6), and to define strata (§9).
- Activity is never an input to the controller.

### 3.5 Signal processing and windows

- Native 60 Hz is kept: no resampling, so no interpolation look-ahead.
- A causal 4th-order Butterworth band-pass (0.5–20 Hz) is applied per segment.
- The signal is cut into non-overlapping 0.5 s windows (30 samples). A window is FoG when at least 0.3 s of it is FoG.
- Labels use four classes: NoFoG, Pre-FoG (4 s before onset), FoG, and Post-FoG (3 s after offset), as in the registered pipeline.
- The release filter is zero-phase and cannot be undone. Its effect was measured on raw FoG-STAR right-ankle data passed through the same filter [E]: the change in pre-onset divergence was at most 0.02 at every lead. The primary timing outcome (§7) counts only activations at least 1 s before onset, beyond the reach of that filter's look-ahead.

---

## 4. Features

- The 24 registered features per axis are computed for the accelerometer (72) and the gyroscope (72) of each window, using `fast_features.py`. It is verified identical to the pipeline extractor.
- The primary representation is A+G4 [E]: features of the current window plus their mean and standard deviation over the last 8 windows (4 s, causal), 432 inputs.
  - Rationale: it uses the full sensor and a history equal to the Pre-FoG horizon.
  - It was chosen after the exploratory bound analysis. ACC-only (72) and A+G (144) are reported as pre-specified secondary representations.
- Every window used for training or testing has a complete 4 s history inside its segment. Earlier windows are scored but excluded from training, and their cue state is reported.

---

## 5. Models and controllers

### 5.1 Evaluation design

- Leave-one-subject-out (LOSO) over the 21 patients.
- Seeds 42 (primary), 1, 2, 3, 4. All seeds are reported.

### 5.2 Cue controller

- **Score.** A random forest with 100 trees gives P(Pre-FoG ∪ FoG ∪ Post-FoG), with balanced class weights and no oversampling.
- **Fully nested feature selection** (answers the non-nested selection comment):
  - In every inner fold, the top 23 features are ranked by mutual information on that inner fold's training patients only.
  - The final model of the outer fold ranks again on all outer-training patients.
  - Mutual information uses at most 15,000 randomly drawn training rows, as in the registered pipeline.
- **Same ensemble everywhere.** The inner folds (3-fold, grouped by patient) and the final model use the same 100 trees. This removes the calibration/test ensemble mismatch.
- **Training rows (compute rule).** All non-NoFoG windows are kept. NoFoG windows are subsampled at random to three times the number of non-NoFoG windows, in every inner and outer training set. Scores are produced for all windows.
- **Decision layer.**
  - Hysteresis (θ_on, θ_off) on the registered grid.
  - The operating point is selected on the out-of-fold inner scores by maximum window-level F1, subject to specificity ≥ 0.70 (registered rule).
  - No hold and no alternative selection rule: the larger-ensemble and hold variant evaluated earlier is not used here.
- **Single-threshold variant.** Same scores, with θ_on = θ_off selected by the same rule. This gives the hysteresis contrast.

### 5.3 Movement-only baseline (B-MOVE)

- **Purpose:** to show whether the controller does more than switch on with movement.
- **Training target:** windows annotated as locomotion (Walking, turning, small steps) plus the 4 s before each transition into locomotion. FoG windows are excluded from training.
- **Model:** same features, forest, nesting and compute rule as §5.2.
- **Operating point:** chosen on the inner scores so that the out-of-fold cue-on time matches the controller's out-of-fold cue-on time in the same outer fold (closest grid point). The two are therefore compared at equal training-side burden.
- At test time it uses the signal only.

### 5.4 Freeze-index comparator in its published configuration

- Freeze index as in Bächlin et al. (2010): power 3–8 Hz over power 0.5–3 Hz, plus a total-power gate, on 4 s windows advanced every 0.5 s.
- **Axis:** the accelerometer axis with the largest locomotor-band power in the training patients of each fold.
- **Thresholds:** the freeze-index and power thresholds are selected on the training patients by the same rule as §5.2.
- It is reported as a pre-specified secondary comparator.

---

## 6. Chance references: validation before use

No reference is applied to the controller until it passes this stage. The stage runs on the Twente label structure only, before any controller is trained.

### 6.1 Synthetic cue generators

All generators are built on the real Twente segments and episodes:

- **G0 (stationary null):** a two-state Markov cue, independent of labels, with run lengths matched to a 20–40 % cue-on range.
- **G-ACT (activity-locked null):** the cue switches on at annotated transitions into locomotion and at random times during locomotion. It stays on for durations drawn from the G0 run-length distribution, and contains no FoG information beyond activity.
- **G-ANT (anticipating positive control):** G0 plus a cue starting 1–3 s before a random 40 % of onsets.

### 6.2 Candidate references

- **R-CS:** within-segment circular shift, as registered. Segments shorter than 16 windows are left unshifted, and the share of time affected is reported.
- **R-J4:** bounded jitter. The whole cue sequence of a segment is shifted by a random offset within ±4 s.
- **R-ACT:** activity-stratified transplant. Each cue run is moved to a random start in the same patient where the annotated activity equals the activity at its original start. Its length is preserved.

### 6.3 Eligibility rule

- A reference is eligible for a metric when its one-sided false-positive rate at α = 0.05 does not exceed 0.05 plus two Monte-Carlo standard errors, under both G0 and G-ACT.
- Each null is run 400 times with 200 surrogates per test.
- **Primary reference:** the eligible reference with the highest power under G-ANT. Ties go to R-ACT.
- If no reference is eligible, H1 and H2 are not tested against chance. This is stated, and the movement-only comparison (H3) carries the claim.

### 6.4 Interval calibration

The coverage of the patient-level bootstrap interval for the pooled metrics is estimated under G0 and reported next to every interval.

---

## 7. Outcomes

### 7.1 Event metrics

Event definitions follow the registered pipeline. A tolerance zone covers Pre-FoG, FoG and Post-FoG. Zones that overlap are merged.

- **Coverage:** episodes with any cue inside the episode.
- **Timely activation (lead ≥ 1 s):** the cue is on at the window before onset, and its run started 2 to 8 windows before onset. This is the primary timing outcome.
- **Timely activation (any lead within 4 s):** reported for continuity.
- **Cue-on time:** percentage of all windows.

### 7.2 Burden

This addresses the run-based false-alarm comments.

- **Primary: false cue deliveries per hour.**
  - Cue runs separated by less than 2 s are merged into one delivery.
  - A delivery is false when it touches no tolerance zone.
- **Also reported:**
  - false deliveries per non-FoG hour;
  - the registered run-based false alarms per hour;
  - two fragmentation references: continuous cueing, and a random cue at matched cue-on time.

### 7.3 Pre-specified secondary outcomes

- Per-patient results.
- An equal-patient-weight mean for every metric.
- Results for episodes shorter than 2 s.

---

## 8. Hypotheses and inference

The confirmatory family has four tests. All are one-sided, at α = 0.05 with Holm correction across the four. Seed 42 is primary; the other seeds are reported.

| Test | Hypothesis |
|---|---|
| **H1 (detection)** | Controller coverage exceeds the primary chance reference |
| **H2 (anticipation)** | Controller timely activation (lead ≥ 1 s) exceeds the primary chance reference |
| **H3 (beyond movement)** | Controller timely activation (lead ≥ 1 s) exceeds B-MOVE at matched training-side cue-on time |
| **H4 (hysteresis)** | Hysteresis gives fewer false deliveries per hour than the single-threshold variant on the same scores |

How each test is run:

- **H1 and H2:** surrogate p-values from 1000 surrogates of the test-set cue sequences, pooled over patients.
- **H3 and H4:** the statistic is the pooled difference. The null distribution comes from patient-level sign flips (100,000 draws), which treat the patient as the unit and do not use bootstrap coverage.
- **What H4 costs:** for H4, the difference in timely activation is reported with its interval. No margin is used.

Rules on interpretation:

- Point estimates come with patient-level bootstrap intervals (BCa, 5000 resamples) and their calibrated coverage (§6.4).
- Everything outside the confirmatory family is labelled exploratory or pre-specified secondary. It is reported without claims of significance.
- No non-inferiority margins are used.

---

## 9. Pre-specified secondary and sensitivity analyses

These are reported in full, whatever their direction.

1. Freeze-index comparator (§5.4) on all event and burden metrics.
2. Secondary representations ACC and A+G.
3. Specificity floor 0.60 and 0.80 (answers the request to summarise the floor alternatives).
4. Pre-FoG horizon 2 s and 6 s.
5. Onset definition:
   - union onset (1.25–1.5 s earlier);
   - recovered onset ± 0.125 s;
   - flagged episodes excluded.
6. Strata:
   - pre-onset activity (standing vs walking);
   - FoG type from the release (shuffling, trembling, akinesia, festination);
   - episodes shorter than 2 s.
7. Delivery-merge gap 1 s and 4 s, and the run-based definition.
8. Per-patient table, and the same metrics without the three patients with the most episodes.
9. **External transfer (secondary):**
   - The controller is trained on all 21 Twente patients with seed 42 and frozen.
   - It is applied once to FoG-STAR right-ankle data (22 people, 60 Hz, raw). FoG-STAR is converted to the Twente units (g to m/s²) and passed through the Twente release filter, then the pipeline above.
   - Axis orientation may differ between devices. An orientation check (correlation of per-axis locomotor-band power between cohorts) is reported before the result.
   - Pre-specified orientation-invariant variant: the same pipeline is run with features computed on the accelerometer and gyroscope magnitudes only (48 window features, plus 4 s mean and SD), trained on Twente and transferred in the same way. Both transfers are reported.
   - Event metrics are reported with the eligible reference. The result is outside the confirmatory family.

---

## 10. Reporting rules fixed in advance

- **Bound for the paper.** The pre-onset information bound reported for Twente is the transition-matched, A+G4, recovered-onset value, averaged over 30 control draws (already computed [E], file TW7). The activity-matched and unmatched values appear alongside it.
- **Core results in the main text.** These include the cohort description, the reference-validation table, the four hypotheses, the per-patient summary and the burden table. Supplementary material holds only the extended tables.
- **Claim language:**
  - "Semi-free-living" is used, never "home".
  - Anticipation is described only to the lead at which H2 and H3 hold.
  - No claim attributes the difference from the lower-back home cohort to the sensor alone.
- **Runtime.** Hardware and wall-clock time per fold and in total are reported.
- **Code and outputs.** The code is committed before the run. Outputs are committed with the run's commit hash. Everything is archived with the paper.

---

## 11. Known limitations stated in advance

- The data come from one site with 21 patients, and medication state is not given in the release.
- Onset times are recovered from the windowing rule, not taken from the annotation files.
- The release filter is non-causal. Its effect is bounded on another cohort, not on Twente itself.
- The pre-onset activity of some windows is carried forward from the last annotation.
- The exploratory analyses in §2 used the same patients. The confirmatory part is limited to the controller outcomes in §8.

---

## Amendment 1 (8 December 2026)

Added after registration (commit 8e45203) and before any stage was run on the full cohort. While the code was being written, it was smoke-tested on 6 of the 21 patients with 10 trees and reduced replicate counts, to check that every stage runs. The smoke-test outputs are not used. Only the stage log lines were displayed: the reference eligibility of the 6-patient test, and the H1–H4 verdict line of the 6-patient, 10-tree test.

**A1.1 R-ACT redefined (§6.2).**
- The transplant form changed the cue-on time, because transplanted runs can overlap and merge. In the smoke test it rejected the stationary null G0 in most replicates.
- R-ACT is now an activity-stratified circular shift. The cue values are circularly shifted along the time-ordered windows of each (patient, annotated activity) group. This keeps the cue-on time exactly, and each cue value stays within the same annotated activity.
- For this reference only, windows without an annotation (including FoG windows) take the last annotated activity of their segment. Windows before the first annotation take the next annotation.
- The eligibility rule (§6.3) is unchanged.

**A1.2 Interval calibration (§6.4).** G0 is run with a fixed cue-on of 0.30, so the true value is defined. The calibration uses 2000 resamples per interval. Reported intervals use 5000.

**A1.3 FoG-STAR transfer (§9.9).**
- Recordings are split at missing samples as well as at time gaps, because some recordings contain missing values.
- The orientation check compares the share of locomotor-band (0.5–3 Hz) power per axis. The share is computed separately within the accelerometer and within the gyroscope.

**A1.4 Implementation details fixed before the run.**
- **Freeze-index thresholds:** the freeze-index grid is the training-set quantiles 0.50 to 0.98 in steps of 0.04. The power grid is the quantiles 0, 0.1, 0.2, 0.3, 0.4 and 0.5. Windows in the first 4 s of a segment use zero padding.
- **B-MOVE:** a transition into locomotion requires a known non-locomotion activity in the preceding window.
- **Onset sensitivity (§9.5):** evaluation-only. The primary cue sequences are scored against the alternative onsets.
- **Pre-FoG horizon sensitivity (§9.4):** the controller is retrained.
- **Seeds:** the secondary analyses (§9) use seed 42. Seeds 1–4 run the controller, the single-threshold variant and B-MOVE. The freeze index has no seed dependence.
- **Equal-patient-weight means:** patients without episodes are left out of the episode-based metrics.
- **H3 statistic:** the pooled difference is expressed in percentage points of all episodes.
- **Features:** infinite or undefined values are set to 0, as in the pipeline extractor. The mode is computed without `scipy.stats.mode`, and the results were verified identical to the pipeline extractor.

**A1.5 Exploratory leakage check.** `precheck14_fogstar_leakage.py` was rerun with the same missing-sample split. The result was unchanged: the mean change in pre-onset divergence was at most 0.02 at every lead.
