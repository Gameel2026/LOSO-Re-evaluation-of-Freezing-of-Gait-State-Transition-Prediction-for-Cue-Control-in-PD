# MX-4: Pre-specified evaluation of the cue controller on five public cohorts

Status: DRAFT v1 (9 December 2026). Not yet registered. Registration takes effect at the GitHub commit that adds this file. No output of this plan is computed before that commit.

This plan may be amended. Any amendment is added as a dated, append-only section before the analysis it affects is run, and the reason is stated.

---

## 1. Purpose

This plan defines the complete evaluation of the hysteresis cue controller on five public cohorts: DAPHNET, Multimodal FoG, FoG-STAR, tdcsfog (laboratory) and defog (home). It uses the same evaluation framework and controller as MX-3 (Twente cohort), so the six cohorts are analysed in one consistent way.

For every cohort it asks whether the controller:

- detects freezing more often than a validated chance reference;
- activates at least 1 s before onset more often than a validated chance reference;
- produces fewer false cue deliveries with hysteresis than with a single threshold on the same scores.

The plan supersedes the earlier analysis plans for these cohorts in this repository.

---

## 2. Disclosure of prior contact with the data

- **Earlier analyses:** the authors analysed these cohorts earlier with a different pipeline (repository history).
- **Exploratory analyses run before this plan:**
  - chance-reference calibration on the label structure (`precheck_chance_calibration.py`, `precheck2` to `precheck5`);
  - the pre-onset information bound (`precheck6` to `precheck8`);
  - filter leakage (`precheck11`).
- **Not computed before this plan:** any output of the controller defined here.
- **Marking:** choices informed by those analyses are marked [E].

---

## 3. Data and signal processing

### 3.1 Cohorts

| Cohort | Sensor site | Channels | Native rate |
|---|---|---|---|
| DAPHNET | shank | accelerometer | 64 Hz |
| Multimodal FoG (Li 2021) | shank (left, or right where left is missing) | accelerometer, plus gyroscope if the release provides it for that sensor | 500 Hz |
| FoG-STAR | ankle (side with fewer missing samples) | accelerometer and gyroscope | 60 Hz |
| tdcsfog | lower back | accelerometer | 128 Hz |
| defog | lower back | accelerometer | 100 Hz |

The sensor site is the lower limb where the cohort records one. Otherwise it is the only site recorded, which is the lower back for tdcsfog and defog.

### 3.2 Labels and validity

- **Kaggle cohorts (tdcsfog, defog):**
  - labelled training files only;
  - FoG is StartHesitation, Turn or Walking (Event for recordings without a type);
  - defog samples with Valid or Task equal to false are excluded;
  - FoG stretches separated by less than 2 s within a valid stretch are merged.
- **Multimodal:**
  - task files from "Filtered Data";
  - rows where the selected sensor is all zero are excluded.
- **FoG-STAR:**
  - FoG from the fog column;
  - samples within 10 samples of a missing value are excluded.
- **Units:** mg for the accelerometer where the source gives g; otherwise as released.

### 3.3 Native-rate processing

- No resampling is applied, so there is no look-ahead from interpolation.
- Each annotated stretch of at least 1.5 s is band-passed with a causal 4th-order Butterworth filter (0.5–20 Hz) at the native rate.
- Each stretch is then cut into non-overlapping 0.5 s windows. A window is FoG when at least 0.3 s of it is FoG.
- The Multimodal release was filtered by its providers with an undocumented filter. This is stated as a limitation.

### 3.4 Labels for training

Four classes: NoFoG, Pre-FoG (4 s before onset), FoG and Post-FoG (3 s after offset). They are assigned within each segment, and Pre-FoG has priority.

### 3.5 Features

These are the same as in MX-3:

- 24 features per axis for each sensor channel group (`fast_features.py`, at the native rate);
- the current window plus the causal mean and SD over the last 8 windows (4 s) [E].

Windows without a complete 4 s history inside their segment are scored but not used for training.

---

## 4. Controller

### 4.1 Evaluation design

- Leave-one-subject-out within each cohort.
- Seeds 42 (primary), 1, 2, 3, 4.

### 4.2 Model and selection

- A random forest with 100 trees gives P(Pre-FoG ∪ FoG ∪ Post-FoG). Classes have balanced weights, and there is no oversampling.
- **Fully nested selection:**
  - the top 23 features by mutual information (at most 15,000 rows) are selected inside every inner fold (3-fold, grouped by patient), on that fold's training patients only;
  - the final model of each outer fold selects again on all outer-training patients.
- The inner and final models use the same 100 trees.

### 4.3 Decision layer

Hysteresis (θ_on, θ_off) on the grid θ_on = 0.30–0.90 in steps of 0.05, with θ_off = 0.10 up to θ_on in steps of 0.10. The operating point maximises window F1 subject to specificity ≥ 0.70 on the out-of-fold inner scores. If no point reaches the floor, it maximises balanced accuracy.

### 4.4 Comparators on the same data

- **Single threshold:** θ_on = θ_off on the same scores, selected by the same rule.
- **Freeze index:** the published configuration of Bächlin et al. (2010), as specified in MX-3 §5.4 and Amendment 1.

---

## 5. Chance references: validation before use

This follows MX-3 §6 and Amendment 1, applied to each cohort. It runs on labels and protocol information only, before any controller is trained.

### 5.1 Generators

- **G0:** stationary Markov null.
- **G-TASK:** a protocol-locked null.
  - In each replicate, one random offset is drawn. The cue then starts at that offset after the start of every protocol element.
  - Protocol elements: the defog task, the tdcsfog test, the FoG-STAR task, the Multimodal task file, and the DAPHNET run.
  - Each cue run lasts a G0 run length. G0 background is added to reach 20–40 % cue-on.
- **G-ACT:** FoG-STAR only. Activity-locked, as in MX-3.
- **G-ANT:** anticipating positive control.

### 5.2 References

- **R-CS:** within-segment circular shift.
- **R-J4:** bounded ±4 s shift.
- **R-STRAT:** circular shift of the cue values along the windows of each (patient, protocol element) group. FoG-STAR uses its activity label instead.

### 5.3 Eligibility and primary reference

- A reference is eligible for a metric when its false-positive rate stays within 0.05 plus two Monte-Carlo standard errors under every null available for that cohort.
- **Primary reference per cohort and metric:** the eligible reference with the highest power under G-ANT. Ties go to R-STRAT.
- **Replicate counts:**
  - 400 replicates per null;
  - 200 surrogates per test.
- **Interval calibration:** as in MX-3 Amendment 1.

---

## 6. Outcomes

These are the definitions of MX-3 §7:

- coverage;
- timely activation with lead ≥ 1 s (primary timing outcome);
- timely activation with any lead within 4 s;
- cue-on time;
- **false cue deliveries per hour** (primary burden outcome): runs closer than 2 s are merged, and a delivery is false when it touches no tolerance zone;
- false deliveries per non-FoG hour.

The run-based count of false alarms per hour is also recorded, together with the continuous-cue and random-cue references. These are used to show how strongly the run-based count depends on segment fragmentation.

Each outcome is reported pooled, as an equal-patient-weight mean, and per patient.

---

## 7. Hypotheses and inference

The confirmatory family has 15 tests, three per cohort:

| Test | Hypothesis |
|---|---|
| **K1** (detection) | controller coverage exceeds the primary chance reference |
| **K2** (anticipation) | controller timely activation (lead ≥ 1 s) exceeds the primary chance reference |
| **K3** (hysteresis) | hysteresis gives fewer false deliveries per hour than the single threshold |

How the tests are run:

- All tests are one-sided at α = 0.05, with Holm correction across all 15.
- **K1 and K2:** surrogate p-values from 1000 surrogates of the held-out cue sequences, pooled over patients.
- **K3:** patient-level sign flip (100,000 draws). The difference in timely activation is reported with its interval as the cost.
- **Intervals:** BCa patient bootstrap (5000 resamples), reported with the coverage calibrated under G0.
- Seed 42 is primary; the other seeds are reported.
- No non-inferiority margins are used.
- Everything outside the family is labelled pre-specified secondary.

---

## 8. Pre-specified secondary analyses

These are reported in full, whatever their direction.

1. Freeze index (§4.4) on all outcomes.
2. Window features without the 4 s history.
3. Specificity floor 0.60 and 0.80, re-selected on the stored inner scores.
4. Pre-FoG horizon 2 s and 6 s, retrained.
5. **Strata:**
   - medication state in tdcsfog and defog (metadata);
   - annotated FoG type in tdcsfog and defog;
   - FoG-STAR severity type;
   - episodes shorter than 2 s.
6. Merge gaps of 1 s and 4 s.
7. Per-patient tables, and results without the three patients with the most episodes in each cohort.

---

## 9. Reporting rules fixed in advance

- **Home cohort:** the defog result is reported whatever its direction. It is read together with the pre-onset information bound computed for this cohort [E] (`precheck8_saturation.py`, T1). The bound is reported for all six representations.
- **Runtime:** hardware and wall-clock time per fold are reported.
- **Code and outputs:** the code is committed before the run, and the outputs with the run's commit hash.
- **Two machines:** the cohorts may run on two machines. Each output records its machine.

---

## 10. Known limitations stated in advance

- The Multimodal and Twente releases were filtered by their providers.
- Cohorts without activity labels have protocol-level nulls only.
- The exploratory analyses in §2 used the same cohorts. The confirmatory part is limited to §7.

---

## Amendment 1 (9 December 2026)

Added after registration (commit 317c15f) and before any stage was run on a full cohort.

While the code was being written, it was smoke-tested to check that every stage runs. The test used at most 6 patients per cohort, 10 trees and reduced replicate counts. Its outputs are not used. Only the stage log lines were displayed: the reference choices and the K1–K3 verdict line of that test.

**Implementation details fixed before the run.**

- **Multimodal sensor columns:** the release stores 7 columns per IMU. The selected shank IMU therefore gives the accelerometer in its columns 1–3 and the gyroscope in columns 4–6, so the gyroscope is used (§3.1).
- **G-TASK:** a protocol element starts at the first window of each contiguous block of the same element within a segment, and at every segment start. The offset is drawn uniformly from 0 to 20 windows (0–10 s).
- **Freeze index:** each 4 s window uses the next power of two as nfft. The locomotor axis is chosen from 4 s Welch spectra of the training patients. The threshold grids are those of MX-3 Amendment 1.
- **Window annotations:** the FoG type of a window is the most frequent annotated type among its FoG samples. Medication state comes from the recording's metadata. defog recordings without an event type have no FoG type and are left out of the type strata.
- **FoG-STAR:** task recordings shorter than 2 s are skipped.
- **Running the cohorts:** each cohort runs on its own and writes to its own folder. The `final` stage applies the Holm correction once the seed-42 results of all five cohorts are present.

---

## Amendment 2 (9 December 2026)

Added after the reference and primary stages of defog, tdcsfog and FoG-STAR were run, and before the `final` stage. The seed-42 results of these three cohorts had been seen.

**Reference eligibility in tdcsfog.** No reference met the eligibility rule of §5.3 for timely activation in tdcsfog. All three exceeded the tolerance under G-TASK. K2 is therefore not tested against chance in tdcsfog, following the rule of MX-3 §6.3. The validation table is reported in full.

**Holm family.** A hypothesis that cannot be tested stays in the family of 15 with p = 1. The other hypotheses are therefore adjusted over all 15, as §7 states. It is reported as "not tested".

---

## Amendment 3 (9 December 2026)

**Calibrated intervals.** Intervals are also reported with a calibrated nominal level, as in MX-5 Amendment 2. The calibration uses cue processes with each controller's own cue-on time and mean run length on the cohort's label structure. The uncalibrated 95% interval is reported next to it.

---

## Amendment 4 (9 December 2026)

**Protocol-aligned reference (R-ALIGN).** In tdcsfog no reference was eligible for timely activation, because all three exceeded the tolerance under the protocol-locked null (G-TASK). R-ALIGN gives each task-element instance the cue of another instance of the same element type, from another patient where possible, aligned by time since element start. A protocol-locked cue keeps its timing under this surrogate. A cue that anticipates a patient's own episodes does not.

R-ALIGN is validated in every cohort with the generators and tolerance of §5.3 and added to the candidate references. The primary reference is selected again by the same rule. K1 and K2 are re-tested only where the primary reference changed. The first validation table, primary references and hypothesis table are kept and reported.
