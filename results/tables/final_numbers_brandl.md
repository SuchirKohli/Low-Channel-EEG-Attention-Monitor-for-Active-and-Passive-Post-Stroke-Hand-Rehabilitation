# External test on Brandl & Blankertz 2020 (final_04)

N = 16; focused = clean MI, distracted = MI + secondary task; test = second half of the blocks.

| distractor | zero-shot | calibrated | subject-only | EMG proxy | n subj. calibrated ≥ 0.70 | p calibrated > 0.5 (sign-flip) |
|---|---|---|---|---|---|---|
| news | 0.470 | 0.524 | 0.535 | 0.535 | 0/16 | 0.048 |
| flicker | 0.467 | 0.542 | 0.545 | 0.506 | 0/16 | 0.023 |
| stimulation | 0.520 | 0.524 | 0.514 | 0.604 | 0/16 | 0.088 |
| eyes (confound) | 0.208 | 0.794 | 0.896 | 0.890 | 14/16 | 0.0001 |
| numbers (confound) | 0.726 | 0.778 | 0.961 | 0.983 | 12/16 | 0.0001 |

Holm-corrected p (calibrated, main distractors): news: 0.096, flicker: 0.07, stimulation: 0.096

## Connectivity add-ons on Brandl (subject-only, ΔAUC vs core; main distractors pooled over subjects × distractors)

| candidate | median ΔAUC | n improved / N |
|---|---|---|
| fz_alpha | +0.002 | 29/48 |
| wpli | -0.011 | 14/48 |
| imcoh | -0.007 | 17/48 |
| pdc | +0.025 | 27/48 |

## Channel ladder (clean vs news/flicker/stimulation) (subject-only, per-channel theta alpha beta power)

| set | n ch | median AUC | random sets of same size: median (IQR) | above random median |
|---|---|---|---|---|
| full | 63 | 0.571 | – | – |
| sixteen | 15 | 0.542 | – | – |
| target8 | 8 | 0.540 | 0.556 (0.539–0.569) | no |
| core5 | 5 | 0.525 | 0.549 (0.526–0.559) | no |
| four | 4 | 0.540 | 0.546 (0.515–0.550) | no |
| attn_two | 2 | 0.534 | 0.524 (0.501–0.532) | yes |

Full median AUC 0.571; target8 0.540; criterion (within 0.05): met.

## Channel ladder (clean vs news/flicker/stimulation) (subject-only, per-channel theta alpha only power)

| set | n ch | median AUC | random sets of same size: median (IQR) | above random median |
|---|---|---|---|---|
| full | 63 | 0.543 | – | – |
| sixteen | 15 | 0.526 | – | – |
| target8 | 8 | 0.521 | 0.534 (0.507–0.562) | no |
| core5 | 5 | 0.517 | 0.526 (0.503–0.554) | no |
| four | 4 | 0.524 | 0.531 (0.501–0.551) | no |
| attn_two | 2 | 0.509 | 0.520 (0.495–0.528) | no |

Full median AUC 0.543; target8 0.521; criterion (within 0.05): met.

Rejected windows (robust rule, target8): 671 of 13814.
## What if Brandl were the training set? (final_04b)

| distractor | EEGMAT-trained zero-shot | Brandl-trained zero-shot (LOSO) | EEGMAT-trained calibrated | Brandl-trained calibrated | subject-only (Brandl, own data) |
|---|---|---|---|---|---|
| news | 0.470 | 0.568 (p=0.0014) | 0.524 | 0.570 | 0.535 |
| flicker | 0.467 | 0.558 (p=0.014) | 0.542 | 0.558 | 0.545 |
| stimulation | 0.520 | 0.541 (p=0.033) | 0.524 | 0.526 | 0.514 |
| pooled | 0.491 | 0.527 (p=0.037) | 0.527 | 0.501 | 0.532 |

Reverse transfer, Brandl-trained → EEGMAT held-out halves: median AUC 0.451 (EEGMAT-trained zero-shot on the same windows: 0.719).
