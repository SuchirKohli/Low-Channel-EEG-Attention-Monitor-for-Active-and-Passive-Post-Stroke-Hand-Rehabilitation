# Low-Channel EEG Attention Score — project record (Group 10)

This file records **what we did, why, and what came out**, in enough detail to
write the final report from it. The code is in [code/](code/), with its developer
guide in [code/README.md](code/README.md). Results are in [results/](results/).
The supplementary material is in [docs/supplementary/](docs/supplementary/).

| | |
|---|---|
| Team | Tanishq Agarwal, Suchir Kohli, Sean Hong, Risha Na |
| Proposal | Group 10 final project proposal (course document, not included) |
| ML model + public-data analysis | Suchir |
| UI demo | Sean & Risha. They use the files in `results/demo/` (Section 10). |
| 3D model, paper, presentation | Tanishq |

---

## 1. Goal, and what changed

**Proposal goal:** a real-time 0–100 *attention* score from 8 EEG channels,
validated during **active and passive** hand movement, each done *focused* or
*distracted* by silent serial subtraction (Aim 1). A second goal was the fewest
channels that keep it accurate (Aim 2).

**Pivot (Dec 2026):** we could not record our own EEG. The project now
delivers:
1. the **complete ML pipeline** (preprocessing → features → score with
   uncertainty → real-time update), implemented as proposed;
2. **validation of each component on real public EEG**: the attention score on
   mental arithmetic (EEGMAT), the movement indicator on executed hand
   movement (PhysioNet EEGMMIDB), and an external check on distraction during a
   motor task (Brandl);
3. a **demo flow** (score streams replayed from real data) for the UI.

What we **cannot** claim: the score works during *passive* movement, or during
*our* 2×2 task. That test needs the planned recordings and is the main
limitation (Section 8).

---

## 2. Datasets: audit and suitability

Each dataset's documentation and files were checked one by one. The facts below
come from the files themselves (`code/scripts/final_01_dataset_audit.py` →
`results/tables/final_dataset_audit.csv`) and from the official pages, checked
2026-12-01.

### 2.1 EEGMAT: EEG during mental arithmetic (Zyma et al., 2019)
- **Source:** <https://physionet.org/content/eegmat/1.0.0/> · paper:
  <https://www.mdpi.com/2306-5729/4/1/14>
- **Licence:** PhysioNet page: Open Data Commons Attribution v1.0. The paper
  says ODC PDDL. Both are permissive; cite Zyma 2019 and Goldberger 2000.
- **Content:** 36 subjects. Each has a `_1` background (rest) recording
  (stored 180 s; Subject31 only 80 s) and a `_2` recording of 60 s of
  **silent** serial subtraction (4-digit minus 2-digit, given orally).
- **Recording:** 500 Hz, 19 EEG channels (10-20), linked-ear reference,
  0.5–45 Hz, 50 Hz notch. Segments are **already artifact-free and
  ICA-cleaned** by the authors. Extra channels `A2-A1` and `ECG` are dropped.
- **Eye state:** the paper says rest was recorded **with eyes closed**. The
  task's eye state is **not stated**. See confound C1 in Section 8.
- **Documentation errors found:**
  - The PhysioNet README says "high-pass 30 Hz". The paper and the spectrum
    show 0.5–45 Hz, so the README is wrong.
  - Group sizes: README and paper say **24 good / 12 poor** counters, but
    `subject-info.csv` gives **26 / 10**. We use the CSV, because it is the
    per-subject label, and report the discrepancy.
- **Imbalance:** all 7 subjects recorded in 2012 are good counters, so
  recording year and group are partly confounded. This is checked in
  Section 5.
- **Role in our project:** the **attention score** (Aim 1 proxy) and its
  channel ladder (Aim 2 proxy). It uses the same distractor as our design
  (serial subtraction).
- **Limits:** no movement; rest and task are **separate recordings**
  (session effect); only 60 s of task per person; no FCz/CP3/CP4, so the
  8-channel step uses a symmetric 9-channel equivalent (Fz F3 F4 C3 Cz C4 P3
  Pz P4; team decision).

### 2.2 PhysioNet EEG Motor Movement/Imagery (EEGMMIDB; Schalk et al., 2004)
- **Source:** <https://physionet.org/content/eegmmidb/1.0.0/>
- **Licence:** Open Data Commons Attribution v1.0. Cite Schalk 2004 and
  Goldberger 2000.
- **Content:** 109 subjects, 64 channels (all 8 target channels present), 160
  Hz, EDF+.
  - We use run 1 (eyes-open baseline) and runs 3/7/11: **executed** left/right
    fist open-close, cued by a screen target, ~4.1 s per movement.
  - Annotations: T0 = rest, T1/T2 = left/right movement.
- **Excluded:** S088, S092, S100 (128 Hz, verified in the files) and S104
  (known bad annotations), leaving **N = 105**.
- **Role:** the **movement indicator** ("is the hand moving?"), the motor
  channel ladder, and the real-time latency test.
- **Limits:** no EMG channel (scalp EMG proxy used instead); no attention
  manipulation; rest periods follow movement, so they contain beta rebound.

### 2.3 Brandl & Blankertz 2020: BCI under distraction
- **Source:** <https://doi.org/10.14279/depositonce-9827.2> (TU Berlin
  DepositOnce) · code: <https://github.com/stephaniebrandl/bci-under-distraction>
- **Licence:** **CC BY-NC-ND 4.0**. Results can be reported with citation;
  modified data must not be redistributed (the `results/cache/` derivatives
  stay local).
- **Content:** 16 participants, 63 channels, 1000 Hz (we resample to 250 Hz),
  nose reference.
  - A clean calibration run (72 trials).
  - 6 feedback runs of left/right **motor imagery** under 5 secondary tasks
    plus a clean control, in shuffled 4-trial blocks.
  - Eyes-open/eyes-closed rest trials.
- **Role:** the **external realism check**. It is the only dataset with
  distraction *during* a motor task, and it has the **exact 8-channel montage**.
- **Distractor selection (decided in advance):**
  - **News** (auditory), **flicker** (visual) and **vibrotactile
    stimulation** are the main tests.
  - **Eyes closed** and **number search** (visual search and reading aloud)
    are reported separately as known confounds: eye state and EMG/speech.
- **Limits:** imagined, not executed, movement; no arithmetic distractor.

---

## 3. Preprocessing (per dataset)

| Step | EEGMAT | EEGMMIDB | Brandl |
|---|---|---|---|
| Channels | 19 EEG (T3/T4/T5/T6 → T7/T8/P7/P8) | 64 EEG (standardised names) | 63 EEG |
| Resample | 500 → 250 Hz | none (160 Hz) | 1000 → 250 Hz |
| Notch | 50 Hz | 60 Hz | 50, 100 Hz |
| Band-pass | 1–40 Hz | 1–40 Hz (causal IIR for detector/online) | 1–40 Hz |
| Reference | linked ears (as recorded) | as recorded | nose (as recorded) |
| Artifact cleaning | none extra (authors' ICA) | none extra | none extra |
| Window rejection | peak-to-peak > 150 µV (logged) | same | same |
| Rest baseline | early part of the rest file | run 1 (eyes open) | eyes-open rest trials |
| Extra copy for EMG proxy | 1 Hz high-pass only | 1 Hz high-pass only | 1 Hz high-pass only |

Filtering is per channel, so channel subsets are taken *after* filtering
without changing results. Nothing spatial (ICA, re-referencing) is applied
before a subset is taken.

---

## 4. The model

### 4.1 Attention score (0–100)
1. **Windows:** 2 s. Training/calibration windows overlap (0.5 s step); test
   windows don't (2 s step).
2. **Core features (9),** Welch log-power:
   - Fz theta (4–8 Hz), Pz alpha (8–12 Hz), and Fz theta − Pz alpha;
   - mu (8–13) and beta (13–30) at C3, Cz, C4.
3. **Normalisation:** z-score each feature against the subject's rest windows.
4. **Classifier:** shrinkage LDA (Ledoit–Wolf, `models.slda`).
5. **Score** = 100 × P(focused), Platt-calibrated (logistic regression on the
   LDA output). 50 = undecided.
6. **Uncertainty:** an ensemble of 50 models.
   - Pre-training: bootstrap over training subjects.
   - Calibration: block bootstrap over the subject's calibration windows.
   - Display score = ensemble mean; **band = 10th–90th percentile**;
     `uncertain = 1` when the band spans 50.
7. **Display:** 3 s causal moving average, updated 4×/s.
8. **Three ways of using it:**
   - **zero-shot:** pre-trained on other subjects only;
   - **calibrated** (the proposal's method): pre-trained weights, Platt refit
     on the subject's calibration data;
   - **subject-only:** sLDA trained on the subject alone.

Code: `code/neurorehab/engagement.py` (`score_features`, `Baseline`,
`AttentionScore`).

### 4.2 Connectivity add-ons (tested, not assumed)
Each candidate is **added** to the core set and kept only if it passes the
decision rule (Section 5.6):
- θ and α **wPLI** for Fz–C3, Fz–C4 and Fz–Pz (segment-averaged cross-spectra;
  Vinck 2011);
- **imaginary coherence** for the same pairs (Nolte 2004);
- **PDC**: partial directed coherence (Baccalá & Sameshima 2001; used for
  arithmetic distraction by Perera 2022), from an MVAR on Fz C3 Cz C4 Pz over
  4 s windows, order chosen per subject by BIC (≤ 10), θ and α bands;
- **Fz alpha**, an extra band-power feature suggested by Wang et al. 2018.

### 4.3 Movement indicator
- Log theta/mu/beta power on the 8 target channels (2 s window, 0.25 s
  steps, causal filter), z-scored to rest.
- Shrinkage LDA posterior P(moving); "moving" when > 0.5.
- Code: `MovementDetector`.

---

## 5. Validation plan (fixed 2026-12-01, *before* the final analyses were run)

Seed 42. Every number is written by the scripts to `results/tables/final_*`
and summarised in `results/tables/final_numbers.md`.

### 5.1 EEGMAT within-subject (mirrors the proposal: calibrate early, test later)
- **Segments:** rest = last 62 s of the rest file (closest to the task); task
  = the whole 62 s task file; baseline = rest before that.
- **Split:** each recording is split in time. The **last 50% is the fixed
  test set**, with 2 s discarded before it as a gap. Calibration uses data
  from the start.
- **Learning curve:** calibration with **0% (zero-shot), 15%, 30% and 48%**
  (all data before the gap). Reported: the minimum calibration giving AUC ≥
  0.70.
- **Metrics per subject:**
  - AUC with a block-bootstrap 95% CI;
  - balanced accuracy;
  - number of subjects with AUC ≥ 0.70.
- **Why this split:** with only ~31 task windows, the training set is
  small. Overlapping training windows, pre-training on other subjects and the
  learning curve address this, without letting test windows overlap training.

### 5.2 EEGMAT across subjects
- **Leave-one-subject-out:** zero-shot, and pre-trained plus calibrated.
- **Group test:** sign-flip randomisation of (AUC − 0.5) across subjects
  (10,000 flips; assumes a symmetric null), plus a Wilcoxon signed-rank test.
  A within-subject label permutation is **not valid** here: each subject has
  exactly one rest recording and one task recording.

### 5.3 Good vs. poor counters (confound check)
- **(a) Balance** of age (Mann-Whitney), gender (Fisher) and recording year
  (χ²) by group.
- **(b) AUC by group** (Mann-Whitney), and an OLS of AUC on group + year +
  age.
- **(c) Rest-state** Fz theta and Pz alpha by group.
- **(d) Sensitivity:** zero-shot pre-training restricted to **good counters
  only**, and **without the 2012 subjects**.
- **Interpretation, fixed in advance:**
  - lower AUC in poor counters = less task engagement, a dose–response result
    consistent with validity;
  - it is a **confound** only if the group effect vanishes once year is
    controlled for, or if the groups differ at rest after normalisation.

### 5.4 Controls
- **C-drift:** the same subject-only pipeline trained to separate *early
  rest* from *late rest*. Its AUC is the floor for "session drift alone".
- **C-artifact:** subject-only LDA on 30–45 Hz power (all channels), the
  muscle/high-frequency proxy.
- **C-Pope:** Pope's β/(α+θ) (Cz, Pz, P3, P4) used directly as a score.
- **C-eyes:** occipital (O1/O2) alpha change from rest to task, plus the score
  with **alpha features removed** (theta + mu/beta only), as an eye-state
  sensitivity analysis.
- **Validity:** score drop (rest − task) vs. number of subtractions
  (Spearman).
- Holm correction across the planned group-level tests.

### 5.5 Uncertainty validation
On held-out windows, pooled and per subject:
- Expected Calibration Error (10 bins), Brier score, reliability table;
- accuracy vs. band width (accuracy should be higher where the band is
  narrow);
- fraction of `uncertain` windows.

### 5.6 Connectivity decision rule
- Compare **calibrated** within-subject AUC (48% calibration) of core vs.
  core + candidate, with a paired Wilcoxon across the 36 subjects, Holm across
  the 4 candidates.
- **Keep** a candidate only if it is significantly better on EEGMAT *and* not
  worse (median ΔAUC ≥ 0) on Brandl. Otherwise drop it and report a negative
  result.

### 5.7 Channel ladder (Aim 2 proxy)
- Fixed, region-based order, keeping frontal, parietal and sensorimotor
  coverage. Data-driven selection with few subjects would fit noise.
  - **EEGMAT attention:** 19 → 9 (Fz F3 F4 C3 Cz C4 P3 Pz P4) → 5 (Fz C3 Cz
    C4 Pz) → 4 (Fz C3 C4 Pz) → 2 (Fz Pz).
  - **Brandl attention:** 63 → 16 → **exact 8** (Fz FCz C3 Cz C4 CP3 CP4 Pz)
    → 5 → 4 → 2.
  - **EEGMMIDB movement:** 64 → 16 → **exact 8** → 5 → 4 → 2 (C3 C4).
- Every subset uses the same per-channel log theta/alpha/beta power and a
  subject-only sLDA, so subsets are directly comparable.
- **Random baseline:** 50 random channel sets per size.
- **Success:** the 8 (or 9)-channel set is within **0.05 AUC** of the full cap
  and above the random-set median.

### 5.8 Movement detector (EEGMMIDB)
- Leave-one-run-out within subject (3 runs).
- Continuous causal replay of the held-out run, measuring:
  - window AUC and balanced accuracy;
  - **detection latency** (cue → first "moving" window);
  - **false-positive rate** during rest.
- EMG-proxy null (45–57 Hz).

### 5.9 Brandl external test
- **Zero-shot:** score pre-trained on all of EEGMAT (core features), z-scored
  to Brandl eyes-open rest.
- **Calibrated:** Platt on the first half of the blocks of clean + each
  distractor; tested on the second half.
- **Subject-only:** the same split.
- **EMG proxy:** 55–95 Hz on peripheral channels, same split.
- Clean vs. news, flicker and stimulation (main tests); eyes and numbers
  reported separately as confounds.

### 5.10 Real-time
Per-update compute time (median and p95) for the full attention + movement
update on 8–9 channels, from replayed data. Target < 50 ms.

---

## 6. Decision log

| # | Decision | Why | Source |
|---|---|---|---|
| D1 | Single 0–100 *attention* score, plus a separate movement indicator (not a 2-axis index) | Simpler to explain and display; matches the proposal | Team decision (proposal) |
| D2 | Distraction lowers the score | It is an attention score: more focused = higher | Team decision |
| D3 | Features: Fz θ, Pz α, θ−α, mu/beta C3/Cz/C4 | Frontal θ/parietal α track cognitive load (Klimesch 1999; Wang 2018); ERD tracks motor engagement (Pfurtscheller 1999); in preliminary data Pz α (dz −0.85) and θ−α (dz 0.92) were the strongest EEGMAT markers, and distraction weakened ERD in Brandl | Literature + preliminary analysis |
| D4 | Pope's β/(α+θ) not used (kept only as control C-Pope) | It rose during arithmetic in preliminary data; reported to invert in motor therapy (Manjunatha 2023) | Preliminary + literature |
| D5 | Connectivity tested as add-ons with a fixed rule, not assumed | The literature review's fronto-motor-decoupling claim had no source; θ-wPLI rose (not fell) under distraction in Brandl; PDC beat band power for arithmetic distraction while driving (Perera 2022) | Lit review + Tanishq's review + preliminary |
| D6 | Shrinkage LDA | Robust with few training windows; probabilistic; interpretable weights | Blankertz 2011 |
| D7 | Bootstrap-ensemble uncertainty band | The score should show how sure it is; a bootstrap captures uncertainty from limited calibration data | Team request (plan review) |
| D8 | Pre-train, then subject calibration | Arithmetic while moving differs from arithmetic alone, so per-person calibration is needed | Wang 2018; proposal |
| D9 | Chronological split, test = last 50%, 2 s gap, overlapping train windows only | Prevents temporal leakage; a learning curve answers "is the training set too small?" | Plan review |
| D10 | Sign-flip group test, not within-subject permutation | Only one rest and one task recording per EEGMAT subject | Statistics |
| D11 | Good/poor counter and recording-year checks | Groups unbalanced (2012 = good only); documentation disagrees on group sizes | Dataset audit |
| D12 | Region-based fixed channel order | Data-driven selection with few subjects overfits | Plan review / proposal |
| D13 | 9-channel equivalent on EEGMAT; exact 8 on EEGMMIDB and Brandl | EEGMAT lacks FCz/CP3/CP4; a symmetric set avoids arbitrary left/right picks | Team decision |
| D14 | Brandl: news/flicker/stimulation as main tests | Eyes-closed (alpha) and number search (speech/EMG) are known confounds from preliminary data | Preliminary analysis |
| D15 | Eye-state sensitivity (no-alpha model) | EEGMAT rest is eyes closed; task eye state unknown | Dataset audit (Zyma 2019) |
| D16 | No extra artifact cleaning on EEGMAT | Already ICA-cleaned by the authors; cleaning twice could remove signal | Dataset documentation |
| D17 | Demo session composited from real segments, labelled as such | No dataset has attention *and* movement together | Pivot |

### Decisions and deviations made while running (2026-12-01)

| # | Decision | Why |
|---|---|---|
| D18 | **EEGMMIDB and Brandl artifact rejection:** subject-adaptive robust threshold (window peak-to-peak > median + 5 MAD on the 8 target channels) instead of the planned fixed 150 µV | 150 µV rejected ~100% of EEGMMIDB windows: typical 2 s peak-to-peak is 200–400 µV after 1–40 Hz filtering, a dataset amplitude scale. EEGMAT keeps 150 µV. Rejected: EEGMMIDB 281 / 13,915, Brandl 671 / 13,814, EEGMAT 320 windows. |
| D19 | **PDC: reported, but not in the main or demo model**, although it formally passed the D5 rule | Its EEGMAT gain (+0.115) matches the recording-level confound: core+PDC separates rest vs. task *perfectly* (subject-only AUC 1.00, like the 30–45 Hz control) but not early vs. late rest in the same recording (0.56, n.s.). Its within-session gain on Brandl is small (+0.025). It stays a candidate for the real study. |
| D20 | **Movement detector uses equal class priors** | Training has ~2 movement windows per rest window. The default prior inflated false "moving" alarms. |
| D21 | **Movement replay scored only on windows lying entirely within one state**; transition windows are excluded as ambiguous | A 2 s window that straddles a cue has no single true label. |
| D22 | **Cue-locked P(moving) reported instead of "first detection" latency** | Because P(moving) carries over from the previous movement, "first window > 0.5 after the cue" often fired at 0 s. The median of 0.70 s was misleading. |
| D23 | **Ensemble prediction vectorised** (one matrix multiply) | Same numbers (difference < 1e-13), but the update fell from ~98 ms to ~4.6 ms. |
| D24 | **Added controls:** relative-power model (C-gain), θ/α-only ladder, PDC drift check (`final_02b_pdc_check.py`) | The 6-subject test run showed 30–45 Hz power alone separates EEGMAT rest from task, so recording-level confounds needed explicit tests. |
| D26 | **Tested Brandl as the *training* set** (`final_04b_brandl_training.py`, added 2026-12-03 after the team asked) | Brandl is the only dataset with distraction during a motor task, so training on it was a natural alternative. Result in Section 7.2: it is slightly better on Brandl itself and fails on EEGMAT. EEGMAT stays the training set and Brandl the external test. |
| D27 | **Sample-size estimate for our own study** (`final_07_sample_size.py`, 2026-12-05) | Resampling the 36 EEGMAT per-person AUCs: with N = 4 a group test cannot reach p < 0.05 (minimum sign-flip p = 1/16). With N = 8 and person-specific models, power is 0.93 and P(≥ 6/8 reach AUC 0.70) = 0.68. Recommendation: 8 participants, person-specific calibration (~30 s per condition). |
| D28 | **Event-locked (ERD) and Riemannian features for mild distraction** (`final_08_brandl_erd_riemann.py`, 2026-12-05) | Tested because the band-power score missed Brandl's mild distractors. ERD: no change under any main distractor. Riemannian (8-30 Hz covariance, tangent space + LR): detects flicker and vibro-tactile stimulation, but these are explained by the stimulus itself (20 Hz SSVEP from the flicker video; mu suppression from tactile input), and they are also detected before the cue. News (the only rhythm-free, mild distractor): modest, movement-period-specific detection (8 ch 0.57, 63 ch 0.64; pre-cue at chance). Not added to the model; motivates the probe-based design for our own study. |
| D25 | **Demo uses a typical subject**, the median AUC (EEGMAT Subject09). An upper-quartile subject (Subject04) is provided as a labelled extra | Avoids cherry-picking while giving the UI a clearer optional example. |

---

## 7. Results

Numbers are from `results/tables/final_numbers.md`. Figures are in
`results/figures/Fig_final_*.png`.

### 7.1 Attention score: EEGMAT (N = 36, held-out last half of each recording) — `Fig_final_attention`
| Model | Median AUC (IQR) | Subjects ≥ 0.70 | Group test |
|---|---|---|---|
| Zero-shot (other 35 subjects only) | 0.719 (0.589–0.818) | 19/36 | p < 0.001 |
| **Pre-trained + calibrated (48%), the proposal method** | **0.736 (0.609–0.833)** | **20/36** | p < 0.001 |
| Subject-only (48%) | 0.800 (0.719–0.848) | 27/36 | p < 0.001 |

All three are significant after Holm correction.
- **Learning curve:** calibrated 0.69 / 0.73 / 0.74 at 15 / 30 / 48% of
  each recording. Subject-only rises from 0.69 to 0.80 with more data.
  Pre-training gives a usable score **without any calibration** (median ≥
  0.70 at 0%). A subject's own data helps most once ≥ 30% of a recording is
  available.
- **Uncertainty is meaningful:**
  - expected calibration error 0.04, Brier 0.215 (calibrated);
  - windows with a narrow band are correct 70% of the time vs. 60% for wide
    bands;
  - 54% of windows are flagged `uncertain`, an honest reflection of
    single-window ambiguity.
- **Controls:**

  | Control | Median AUC | Reading |
  |---|---|---|
  | Shuffled labels | 0.53 | Pipeline has no leakage |
  | Early vs. late rest (same recording) | 0.52 | No slow drift within a recording |
  | 30–45 Hz power only | **1.00** | **Rest and task recordings differ in high-frequency power** (muscle tension during arithmetic, and/or recording differences). Confound C2 is real. |
  | Relative power (gain-free) | 0.69 (p < 0.001) | The effect is not just a gain/offset change |
  | No alpha features | 0.70 (vs. 0.74, n.s.) | Not driven only by alpha / eye state |
  | Occipital alpha task − rest | −0.55 log, 30/36 decrease | Consistent with eyes opening for the task (C1), or arithmetic |
  | Pope β/(α+θ) as score | 0.35 | Works *backwards*, confirming D4 |
  | Score drop vs. number of subtractions | ρ = +0.09, n.s. | No dose–response with performance |
- **Good vs. poor counters:**
  - **(a) No group difference:** AUC 0.73 vs. 0.74 (p = 0.93), and none at
    rest (Fz θ p = 0.12, Pz α p = 0.99).
  - **(b) Recording year** predicts AUC in the OLS (2012 p = 0.002).
  - **(c) Excluding 2012 or poor counters from pre-training** doesn't change
    zero-shot AUC (p = 0.28 and 0.61).

  Conclusion: group isn't a confound, and year is a minor batch effect.
- **Connectivity:**
  - Fz alpha, wPLI and imaginary coherence add nothing (ΔAUC ≈ 0).
  - PDC raises EEGMAT AUC to 0.92 (Holm p < 0.001), but tracks the
    recording-level difference (D19).
  - On Brandl (within session): PDC +0.025 (p = 0.012), wPLI −0.011,
    imaginary coherence −0.007.
- **Channel ladder (EEGMAT): criterion not met.** 9 channels give 0.92 vs.
  1.00 with all 19, and random sets beat the region-based sets. The same
  happens with θ/α only (0.86 vs. 0.96). The ladder here is dominated by the
  recording-level difference that peripheral channels pick up best, so it
  isn't an informative test of the montage. See Brandl.

### 7.2 External test: Brandl, distraction during motor imagery (N = 16) — `Fig_final_brandl`
| Distractor | Zero-shot | Calibrated | Subject-only | EMG proxy |
|---|---|---|---|---|
| News | 0.47 | 0.52 | 0.54 | 0.54 |
| Flicker | 0.47 | 0.54 | 0.55 | 0.51 |
| Vibration | 0.52 | 0.52 | 0.51 | 0.60 |
| Eyes closed (confound) | **0.21** | 0.79 | 0.90 | 0.89 |
| Number search (confound) | 0.73 | 0.78 | 0.96 | **0.98** |

- **Mild distraction during a motor task was essentially not detectable:**
  0/16 participants reached 0.70. Calibrated p = 0.02–0.09, n.s. after Holm.
- **The EEGMAT model does not transfer** (zero-shot ≈ 0.47).
- **Eyes closed inverts the score:** high alpha reads as "focused".
- **Number search is detectable, but EMG alone explains it.**
- **Channel ladder:** 8 channels 0.54 vs. full 0.57, so "within 0.05" holds
  only trivially, because everything is near chance.

**Training on Brandl instead** (leave-one-participant-out, 15 → 1):

| Distractor | Brandl-trained, zero-shot | EEGMAT-trained, zero-shot |
|---|---|---|
| News | 0.57 | 0.47 |
| Flicker | 0.56 | 0.47 |
| Vibration | 0.54 | 0.52 |

- A Brandl-trained model is significantly above chance, but still far from
  0.70.
- Training the model on each participant's *own* Brandl data does no better
  (0.51–0.55).
- The other direction fails: Brandl-trained → EEGMAT gives 0.45, vs. 0.72
  for the EEGMAT-trained model.

The two datasets' "distraction" signatures are different, and Brandl's is
weak in *any* training set-up.

This is the most realistic test, and its result is the main scientific
finding of the public-data phase: **the attention markers detect a strong,
sustained cognitive load (EEGMAT) but not mild, interleaved distraction
during a motor task (Brandl).** It supports the proposal's planned
recordings, which use sustained serial subtraction during movement, and
argues against claiming a general "distraction detector".

### 7.2b Can mild distraction be detected with ERD or Riemannian features? (Brandl, N = 16) — D28
Held-out blocks; clean MI ("focused") vs MI under each distractor; sign-flip test, Holm over the 3 main distractors.

| Median AUC (n ≥ 0.70 of 16) | news | flicker | stimulation |
|---|---|---|---|
| Band-power score, person-specific (7.2) | 0.54 (0) | 0.55 (1) | 0.51 (1) |
| ERD per trial (mu/beta, C3/Cz/C4), sLDA | 0.51 (0) | 0.54 (0) | 0.52 (0) |
| Riemannian, target8, MI window | **0.57** (0) | 0.66 (6) | 0.71 (9) |
| Riemannian, target8, pre-cue (no MI) | 0.49 (0) | 0.59 (1) | 0.63 (6) |
| Riemannian, 63 ch, MI window | **0.64** (5) | 0.88 (13) | 0.93 (12) |
| Riemannian, 63 ch, pre-cue | 0.51 (0) | 0.72 (10) | 0.79 (10) |

- Sanity check: Riemannian left- vs right-hand MI on clean trials, median AUC 0.69 (target8) and 0.70 (63 ch). The pipeline works.
- **ERD did not change** under news, flicker or stimulation (all Holm p > 0.4). The contralateral ERD was small even in clean trials after common-average referencing over target8.
- **Flicker and stimulation are stimulus-driven, not attention.** Flicker adds a 20 Hz SSVEP (+5.7 dB occipital, +1.6 dB on target8, 16/16 participants, plus 10 and 15 Hz components). Stimulation lowers baseline mu at the contralateral sensorimotor site (13/16 participants; Holm p = 0.002) and raises broadband 30–40 Hz power. Both are also detected before the cue.
- **News** (auditory, no rhythmic input) is the cleanest test of mild distraction. Riemannian features detected it only during the MI period (8 ch 0.57, p = 0.004; 63 ch 0.64, p < 0.001) and not before the cue (chance). This is a weak but movement-specific effect, the only one in this dataset.
- Conclusion: none of the methods reliably detects mild distraction at 8 channels. Covariance features carry a small movement-period signal worth testing with better ground truth (probes, graded load) in our own study.

### 7.3 Movement indicator: EEGMMIDB (N = 105, leave-one-run-out, causal replay) — `Fig_final_movement`
- **Window AUC 0.80** (IQR 0.72–0.89); 0.81 with 1-s smoothing. Balanced
  accuracy 0.71.
- **False "moving" during rest:** 32% (30% smoothed).
- **Timing:** cue-locked mean P(moving) crosses 0.5 **1.5 s after the cue**
  and falls back ~2 s after the movement ends, a lag of about the 2 s window.
  98.8% of movements are flagged at some point within the movement + 1 s.
- **EMG-proxy null:** 0.60. The detector isn't mainly reading muscle.
- **Channel ladder, criterion met:** full 64 = 0.836, 16 = 0.816, **exact 8
  = 0.812**, 5 = 0.791, 4 = 0.788, 2 = 0.739. Every region-based set beats
  the median of random sets of the same size (8: 0.812 vs. 0.767).

### 7.4 Real-time and demo
- **Update compute time:** attention (5 channels, 50-model ensemble) median
  2.1 ms (p95 3.8); movement (8 channels) median 2.6 ms (p95 5.9). Total
  ≈ 4.6 ms per 0.25 s update (target < 50 ms).
- **Demo replay of EEGMAT Subject09** (typical): mean score ~49 during rest
  vs. ~38 during arithmetic (test-part AUC 0.735). Upper-quartile Subject04:
  ~60 vs. ~44.

### 7.5 What this means for each aim
| Aim | Public-data evidence | Status |
|---|---|---|
| Aim 1: score separates focused vs. distracted, AUC ≥ 0.70, < 50 ms | EEGMAT median 0.74 calibrated (20/36 ≥ 0.70), 4.6 ms | **Met on EEGMAT**, with confounds C1–C2. **Not met** for mild distraction during motor imagery (Brandl). Passive movement is untested. |
| Aim 2: 8 channels within 0.05 AUC of full, above random | Movement: met (0.812 vs. 0.836, above random). Attention: not met on EEGMAT, trivial on Brandl | **Supported for motor features**; open for attention features |

---

## 8. Limitations and confounds

- **C1, eye state (EEGMAT):** rest was eyes closed; the task's eye state is
  unknown. If participants opened their eyes for the task, part of the
  Pz-alpha drop reflects eye opening, not attention. Mitigation: control
  C-eyes (Section 5.4).
- **C2, session (EEGMAT):** rest and task are separate recordings, so drift
  between them can look like an attention effect. Mitigation: C-drift.
- **C3, no passive movement and no movement + attention in one dataset:**
  the proposal's central test is not reproduced. Brandl is the closest, but
  uses imagined movement.
- **C4, EMG:** EEGMMIDB has no EMG channel, and Brandl's number search
  involves reading aloud. Scalp EMG proxies are used.
- **C5, group/year imbalance (EEGMAT):** Section 5.3.
- **C6, healthy young adults only:** no stroke patients.
- **C7, mild vs. strong distraction:** the score only works for sustained
  cognitive load (serial subtraction). Brandl's auditory, visual and
  vibrotactile distractors were not detectable (Section 7.2).
- **C8, the movement indicator lags by ~1.5 s and false-alarms ~30% of rest
  windows.** That's acceptable for a therapist display. A robot's position
  sensor would do better in deployment.
- **C9, scores sit near 50 for a typical person.** The probabilities are
  well calibrated, but one 2 s window is weak evidence. Displays should
  emphasise trends and the uncertainty band.

---

## 9. How to run


```bash
cd code
./run_final.sh            # runs every step in order (cached steps are skipped)
# or individually:
./run.sh scripts/final_01_dataset_audit.py
./run.sh scripts/final_02_attention_eegmat.py
./run.sh scripts/final_02b_pdc_check.py           # PDC: attention or recording change?
./run.sh scripts/final_03_movement_eegmmidb.py
./run.sh scripts/final_04_brandl_external.py
./run.sh scripts/final_04b_brandl_training.py      # Brandl as the training set (D26)
./run.sh scripts/final_05_demo_stream.py          # add --live to stream over LSL
./run.sh scripts/final_07_sample_size.py          # participants needed for our study (D27)
./run.sh scripts/final_08_brandl_erd_riemann.py   # ERD / Riemannian test for mild distraction (D28)
./run.sh scripts/final_06_figures.py
./run.sh scripts/final_09_supp_figures.py         # extra supplementary figure
```
Environment: Python 3.11 with `requirements.txt`; set `NEUROREHAB_PY` to choose the interpreter.

---

## 10. Demo files for the UI

See [results/demo/README.md](results/demo/README.md). The files are CSV and
JSON at 4 Hz with columns `t_s, attention_0_100, attention_lo, attention_hi,
uncertain, attention_raw, moving, condition_label, latency_ms`.
