# Attention score on EEGMAT (final_02)

## Learning curve (held-out AUC, last 50% of each recording)

| mode | calibration | median AUC | IQR | mean AUC | n ≥ 0.70 / N |
|---|---|---|---|---|---|
| calibrated | 15% | 0.694 | 0.528–0.814 | 0.664 | 18 / 36 |
| calibrated | 30% | 0.729 | 0.552–0.831 | 0.690 | 20 / 36 |
| calibrated | 48% | 0.736 | 0.609–0.833 | 0.708 | 20 / 36 |
| subject_only | 15% | 0.690 | 0.561–0.856 | 0.677 | 16 / 36 |
| subject_only | 30% | 0.779 | 0.624–0.887 | 0.742 | 23 / 36 |
| subject_only | 48% | 0.800 | 0.719–0.848 | 0.769 | 27 / 36 |
| zero_shot | 0% | 0.719 | 0.589–0.818 | 0.680 | 19 / 36 |

## Group tests (sign-flip randomisation of AUC − 0.5; Wilcoxon)

| model | mean AUC − 0.5 | p sign-flip | p Wilcoxon |
|---|---|---|---|
| zero_shot (0%) | +0.180 | 0.0001 | 5.4e-05 |
| calibrated (48%) | +0.208 | 0.0001 | 5.6e-06 |
| subject_only (48%) | +0.269 | 0.0001 | 7.1e-07 |

**Minimum calibration with median AUC ≥ 0.7:** 0% of each recording

## Uncertainty / probability calibration (held-out windows, pooled)

| model | ECE | Brier | % uncertain | acc. narrow band | acc. wide band |
|---|---|---|---|---|---|
| calibrated | 0.042 | 0.215 | 53.9% | 0.702 | 0.600 |
| zero_shot | 0.044 | 0.231 | 23.0% | 0.637 | 0.650 |

## Controls

| control | median AUC | compared with | p |
|---|---|---|---|
| C-drift: early vs late rest (subject-only) | 0.516 | rest vs task subject-only 0.796 (n=35) | 5.7e-06 |
| C-artifact: 30–45 Hz power (subject-only) | 1.000 | subject-only 0.800 | 1.1e-06 |
| C-Pope: β/(α+θ) as score (>0.5 = works) | 0.353 | EI rest 0.086 vs task 0.103 | – |
| C-eyes: no-alpha model (calibrated) | 0.695 | core calibrated 0.736 | 0.2 |
| C-gain: relative-power model (calibrated) | 0.691 | core calibrated 0.736; AUC>0.5 | 3.2e-05 |
| C-gain: total 1–40 Hz power change task−rest (log) | -0.11 | 15/36 increase | – |
| C-eyes: occipital alpha change task−rest (log) | -0.55 | 30/36 decrease | – |
| Validity: score drop vs. number of subtractions | ρ = +0.09 | Spearman | 0.6 |

## Good (G) vs. poor (B) counters

Groups from subject-info.csv: G = 26, B = 10 (README says 24/12).

| measure | G median | B median | p (Mann-Whitney) |
|---|---|---|---|
| auc_calibrated | 0.731 | 0.736 | 0.93 |
| auc_zero_shot | 0.700 | 0.729 | 0.96 |
| rest_logtheta_Fz | -26.301 | -26.008 | 0.12 |
| rest_logalpha_Pz | -25.547 | -25.546 | 0.99 |

OLS auc_calibrated ~ good + year + Age: good β = +0.036 (p = 0.6); year terms p = year_f[T.y2011]: 0.063, year_f[T.y2012]: 0.0016
- Sensitivity pretrain_good_only: median zero-shot AUC 0.736 vs 0.719 with all subjects (Wilcoxon p = 0.61)
- Sensitivity pretrain_no2012: median zero-shot AUC 0.728 vs 0.719 with all subjects (Wilcoxon p = 0.28)

## Connectivity add-ons (calibrated 48%, ΔAUC vs core)

| candidate | median AUC | median ΔAUC | n improved | p (Wilcoxon) | p Holm |
|---|---|---|---|---|---|
| fz_alpha | 0.740 | +0.000 | 14/36 | 0.91 | 0.99 |
| wpli | 0.724 | +0.000 | 17/36 | 0.49 | 0.99 |
| imcoh | 0.718 | -0.009 | 16/36 | 0.25 | 0.74 |
| pdc | 0.922 | +0.115 | 27/36 | 0.00014 | 0.00058 |

PDC: median fraction of unstable MVAR fits 2.6%; MVAR order (BIC) median 10.

## Channel ladder (subject-only, per-channel theta alpha beta power)

| set | n ch | median AUC | random sets of same size: median (IQR) | above random median |
|---|---|---|---|---|
| full | 19 | 0.998 | – | – |
| eegmat9 | 9 | 0.916 | 0.958 (0.865–0.989) | no |
| core5 | 5 | 0.837 | 0.916 (0.822–0.963) | no |
| four | 4 | 0.827 | 0.886 (0.770–0.937) | no |
| attn_two | 2 | 0.796 | 0.820 (0.686–0.858) | no |

Full median AUC 0.998; eegmat9 0.916; criterion (within 0.05): not met.

## Channel ladder (subject-only, per-channel theta alpha only power)

| set | n ch | median AUC | random sets of same size: median (IQR) | above random median |
|---|---|---|---|---|
| full | 19 | 0.962 | – | – |
| eegmat9 | 9 | 0.860 | 0.934 (0.828–0.969) | no |
| core5 | 5 | 0.836 | 0.883 (0.798–0.943) | no |
| four | 4 | 0.820 | 0.878 (0.717–0.934) | no |
| attn_two | 2 | 0.809 | 0.816 (0.641–0.890) | no |

Full median AUC 0.962; eegmat9 0.860; criterion (within 0.05): not met.

## Holm-corrected planned tests

| test | p | p Holm |
|---|---|---|
| zero_shot AUC>0.5 | 0.0001 | 0.0005 |
| calibrated AUC>0.5 | 0.0001 | 0.0005 |
| subject_only AUC>0.5 | 0.0001 | 0.0005 |
| rest-vs-task > drift control | 5.7e-06 | 4e-05 |
| relative-power model AUC>0.5 | 3.2e-05 | 0.00019 |
| score drop ~ subtractions | 0.6 | 1 |
| AUC G vs B | 0.93 | 1 |

Preprocessing: rejected windows (>150 µV) total rest 138, task 92, baseline 90.
## PDC check: attention or recording change? (subject-only, 48%)

| comparison | core | core+PDC | ΔAUC median | p (Wilcoxon) |
|---|---|---|---|---|
| rest_vs_task | 0.787 | 1.000 | +0.200 | 7.9e-07 |
| early_vs_late_rest | 0.516 | 0.556 | +0.022 | 0.13 |
