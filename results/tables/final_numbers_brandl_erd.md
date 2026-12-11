# Brandl: ERD and Riemannian test for mild distraction (final_08)

Participants: 16; trials rejected (robust ptp): 197 of 6907.

Sanity check, left vs right MI on clean trials (Riemannian, held-out blocks): target8 median AUC 0.69, full63 0.70.

## Clean vs distracted, held-out blocks (median [IQR], n >= 0.70, sign-flip p, Holm over main)

| method | distractor | median AUC | IQR | n>=0.70 | p | p Holm |
|---|---|---|---|---|---|---|
| auc_subject_only | news | 0.54 | 0.52-0.58 | 0/16 | 0.0018 | 0.0036 |
| auc_subject_only | flicker | 0.55 | 0.52-0.63 | 1/16 | 0.0004 | 0.0012 |
| auc_subject_only | stimulation | 0.51 | 0.51-0.56 | 1/16 | 0.0067 | 0.0067 |
| auc_subject_only | eyes | 0.90 | 0.83-0.96 | 15/16 | 0.0001 |  |
| auc_subject_only | numbers | 0.96 | 0.92-0.97 | 16/16 | 0.0001 |  |
| auc_erd_lda | news | 0.51 | 0.48-0.57 | 0/16 | 0.0879 | 0.2637 |
| auc_erd_lda | flicker | 0.54 | 0.47-0.56 | 0/16 | 0.0935 | 0.2637 |
| auc_erd_lda | stimulation | 0.52 | 0.49-0.54 | 0/16 | 0.2033 | 0.2637 |
| auc_erd_lda | eyes | 0.58 | 0.53-0.63 | 3/16 | 0.0021 |  |
| auc_erd_lda | numbers | 0.63 | 0.56-0.68 | 3/16 | 0.0034 |  |
| auc_riemann_target8_mi | news | 0.57 | 0.51-0.63 | 0/16 | 0.0039 | 0.0039 |
| auc_riemann_target8_mi | flicker | 0.66 | 0.60-0.73 | 6/16 | 0.0001 | 0.0003 |
| auc_riemann_target8_mi | stimulation | 0.71 | 0.55-0.91 | 9/16 | 0.0006 | 0.0012 |
| auc_riemann_target8_mi | eyes | 0.98 | 0.94-1.00 | 16/16 | 0.0001 |  |
| auc_riemann_target8_mi | numbers | 1.00 | 0.99-1.00 | 16/16 | 0.0001 |  |
| auc_riemann_target8_precue | news | 0.49 | 0.45-0.55 | 0/16 | 0.5858 | 0.5858 |
| auc_riemann_target8_precue | flicker | 0.59 | 0.56-0.61 | 1/16 | 0.0001 | 0.0003 |
| auc_riemann_target8_precue | stimulation | 0.63 | 0.47-0.78 | 6/16 | 0.0032 | 0.0064 |
| auc_riemann_target8_precue | eyes | 0.81 | 0.77-0.88 | 15/16 | 0.0001 |  |
| auc_riemann_target8_precue | numbers | 0.67 | 0.60-0.75 | 7/16 | 0.0001 |  |
| auc_riemann_full63_mi | news | 0.64 | 0.54-0.74 | 5/16 | 0.0003 | 0.0004 |
| auc_riemann_full63_mi | flicker | 0.88 | 0.77-0.91 | 13/16 | 0.0001 | 0.0003 |
| auc_riemann_full63_mi | stimulation | 0.93 | 0.79-1.00 | 12/16 | 0.0002 | 0.0004 |
| auc_riemann_full63_mi | eyes | 1.00 | 0.99-1.00 | 16/16 | 0.0001 |  |
| auc_riemann_full63_mi | numbers | 1.00 | 1.00-1.00 | 16/16 | 0.0001 |  |
| auc_riemann_full63_precue | news | 0.51 | 0.47-0.55 | 0/16 | 0.3538 | 0.3538 |
| auc_riemann_full63_precue | flicker | 0.72 | 0.67-0.80 | 10/16 | 0.0001 | 0.0003 |
| auc_riemann_full63_precue | stimulation | 0.79 | 0.69-0.92 | 10/16 | 0.0002 | 0.0004 |
| auc_riemann_full63_precue | eyes | 0.89 | 0.84-0.92 | 16/16 | 0.0001 |  |
| auc_riemann_full63_precue | numbers | 0.75 | 0.68-0.80 | 11/16 | 0.0001 |  |
| auc_emg_proxy | news | 0.53 | 0.50-0.66 | 1/16 | 0.0075 | 0.0150 |
| auc_emg_proxy | flicker | 0.51 | 0.48-0.54 | 2/16 | 0.2358 | 0.2358 |
| auc_emg_proxy | stimulation | 0.60 | 0.55-0.79 | 7/16 | 0.0011 | 0.0033 |
| auc_emg_proxy | eyes | 0.89 | 0.81-0.95 | 14/16 | 0.0001 |  |
| auc_emg_proxy | numbers | 0.98 | 0.93-0.99 | 16/16 | 0.0001 |  |

## ERD (log power ratio MI/pre-cue; negative = desynchronisation)

| feature | distractor | clean | distracted | diff | n diff>0 | p (two-sided) | p Holm |
|---|---|---|---|---|---|---|---|
| beta_base_contra | eyes | -1.909 | -1.751 | +0.159 | 15/16 | 0.0002 |  |
| beta_base_contra | flicker | -1.909 | -1.884 | +0.025 | 10/16 | 0.1914 | 0.3828 |
| beta_base_contra | news | -1.909 | -1.884 | +0.025 | 13/16 | 0.2124 | 0.3828 |
| beta_base_contra | numbers | -1.909 | -1.792 | +0.117 | 13/16 | 0.0036 |  |
| beta_base_contra | stimulation | -1.909 | -1.975 | -0.065 | 3/16 | 0.0308 | 0.0924 |
| beta_contra | eyes | -0.080 | -0.008 | +0.072 | 12/16 | 0.0068 |  |
| beta_contra | flicker | -0.080 | -0.069 | +0.011 | 8/16 | 0.6197 | 0.8099 |
| beta_contra | news | -0.080 | -0.028 | +0.052 | 9/16 | 0.1528 | 0.4584 |
| beta_contra | numbers | -0.080 | 0.011 | +0.091 | 9/16 | 0.1018 |  |
| beta_contra | stimulation | -0.080 | -0.066 | +0.015 | 11/16 | 0.4050 | 0.8099 |
| beta_cz | eyes | -0.019 | 0.037 | +0.055 | 8/16 | 0.0970 |  |
| beta_cz | flicker | -0.019 | -0.010 | +0.008 | 9/16 | 0.7361 | 0.7807 |
| beta_cz | news | -0.019 | 0.004 | +0.023 | 10/16 | 0.3904 | 0.7807 |
| beta_cz | numbers | -0.019 | -0.011 | +0.008 | 9/16 | 0.9275 |  |
| beta_cz | stimulation | -0.019 | -0.052 | -0.034 | 5/16 | 0.0668 | 0.2004 |
| beta_ipsi | eyes | -0.051 | 0.014 | +0.066 | 10/16 | 0.0278 |  |
| beta_ipsi | flicker | -0.051 | -0.047 | +0.004 | 6/16 | 0.8235 | 1.0000 |
| beta_ipsi | news | -0.051 | 0.016 | +0.068 | 9/16 | 0.1094 | 0.3282 |
| beta_ipsi | numbers | -0.051 | 0.026 | +0.077 | 10/16 | 0.2356 |  |
| beta_ipsi | stimulation | -0.051 | -0.052 | -0.000 | 10/16 | 0.9837 | 1.0000 |
| mu_base_contra | eyes | -0.618 | -0.262 | +0.356 | 16/16 | 0.0002 |  |
| mu_base_contra | flicker | -0.618 | -0.620 | -0.001 | 8/16 | 0.9717 | 0.9717 |
| mu_base_contra | news | -0.618 | -0.548 | +0.070 | 11/16 | 0.0230 | 0.0460 |
| mu_base_contra | numbers | -0.618 | -0.656 | -0.038 | 9/16 | 0.5961 |  |
| mu_base_contra | stimulation | -0.618 | -0.799 | -0.180 | 3/16 | 0.0006 | 0.0018 |
| mu_contra | eyes | -0.005 | 0.260 | +0.265 | 14/16 | 0.0012 |  |
| mu_contra | flicker | -0.005 | -0.027 | -0.022 | 9/16 | 0.4612 | 1.0000 |
| mu_contra | news | -0.005 | 0.011 | +0.015 | 9/16 | 0.7117 | 1.0000 |
| mu_contra | numbers | -0.005 | 0.044 | +0.049 | 9/16 | 0.3070 |  |
| mu_contra | stimulation | -0.005 | -0.022 | -0.017 | 8/16 | 0.7463 | 1.0000 |
| mu_cz | eyes | 0.003 | 0.271 | +0.269 | 13/16 | 0.0042 |  |
| mu_cz | flicker | 0.003 | 0.081 | +0.079 | 11/16 | 0.0468 | 0.1404 |
| mu_cz | news | 0.003 | 0.066 | +0.064 | 11/16 | 0.0502 | 0.1404 |
| mu_cz | numbers | 0.003 | -0.089 | -0.092 | 7/16 | 0.2478 |  |
| mu_cz | stimulation | 0.003 | 0.017 | +0.014 | 9/16 | 0.6403 | 0.6403 |
| mu_ipsi | eyes | 0.085 | 0.304 | +0.219 | 12/16 | 0.0032 |  |
| mu_ipsi | flicker | 0.085 | 0.055 | -0.030 | 6/16 | 0.3430 | 0.7853 |
| mu_ipsi | news | 0.085 | 0.136 | +0.051 | 8/16 | 0.2618 | 0.7853 |
| mu_ipsi | numbers | 0.085 | 0.110 | +0.025 | 8/16 | 0.7297 |  |
| mu_ipsi | stimulation | 0.085 | 0.035 | -0.050 | 6/16 | 0.2620 | 0.7853 |
