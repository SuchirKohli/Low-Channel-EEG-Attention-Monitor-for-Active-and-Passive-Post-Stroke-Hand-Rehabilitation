# Low-Channel EEG Attention Score for Hand Rehabilitation

A real-time, 8-channel EEG pipeline that gives therapists a **calibrated 0–100 attention score with an uncertainty band**, plus a movement indicator. It was validated on three public EEG datasets (157 people).

Group 10 · Neural and Rehabilitation Engineering · Department of Biomedical Engineering, Johns Hopkins University
Suchir Kohli, Sean Hong, Risha Na, Tanishq Agarwal

![Summary of the public-data validation](results/figures/Fig_final_summary.png)

## Key results

| Component | Dataset | Result |
|---|---|---|
| Attention score | EEGMAT, n = 36 (rest vs. serial subtraction) | Held-out AUC **0.72** zero-shot, **0.74** calibrated, **0.80** person-specific (all p < 0.001); expected calibration error 0.04 |
| Movement indicator, channel pruning | PhysioNet EEGMMIDB, n = 105 (executed hand movement) | 8 channels **0.812** vs. 64 channels 0.836; beats random 8-channel sets (0.767) |
| Real time | replayed data | **4.6 ms** per 0.25 s update (budget 50 ms) on a 2014 laptop CPU |
| Distraction during a motor task | Brandl & Blankertz, n = 16 (motor imagery) | Mild distractors **not detected** (AUC 0.51–0.55); the open question for our prospective study |

The score detects sustained cognitive load, not mild, interleaved distraction. On EEGMAT, part of the separation may come from differences between the rest and task recordings, because 30–45 Hz power alone separates them. See [docs/supplementary/supplementary.pdf](docs/supplementary/supplementary.pdf) for the full methods, results and limitations, and [PROJECT_RECORD.md](PROJECT_RECORD.md) for the decision log, including every deviation from the pre-specified plan.

## How the score works

Each update (every 0.25 s) does the following:

1. Take the last **2 s** of EEG.
2. Apply a causal notch filter and a 1–40 Hz band-pass, then reject windows with excessive peak-to-peak amplitude.
3. Compute **9 log band powers**: Fz θ, Pz α, Fz θ − Pz α, and μ and β at C3, Cz and C4.
4. Z-score them to the person's own rest recording.
5. Classify with **shrinkage LDA** (an ensemble of 50 bootstrap models).
6. Apply **Platt scaling** to get P(focused), and report 100 × P(focused) with a 10–90% band.
7. Smooth the display with a 3 s causal moving average.

The main code is in [code/neurorehab/engagement.py](code/neurorehab/engagement.py).

## Repository layout

```
code/
  neurorehab/          library: config, loaders, preprocessing, features, models, evaluation
  scripts/final_*.py   one script per analysis step (see below)
  run.sh               runs a script with the right Python
  run_final.sh         runs the whole analysis end to end
results/
  tables/              every number, written by the scripts (start with final_numbers.md)
  figures/             report figures (PNG + PDF)
  demo/                4 Hz score streams for the dashboard demo (see results/demo/README.md)
  models/              attention model trained on all of EEGMAT
docs/supplementary/    supplementary material (LaTeX source, figures, PDF)
demo/                  interactive prototypes: task walkthrough and therapist dashboard (simulated signals)
data/                  not included; see data/README.md for download instructions
```

| Script | What it does |
|---|---|
| `final_01_dataset_audit.py` | Checks the downloaded data (sampling rates, durations, excluded subjects) |
| `final_02_attention_eegmat.py` | Attention score on EEGMAT: three modes, learning curve, uncertainty, controls, connectivity add-ons, channel ladder |
| `final_02b_pdc_check.py` | Checks whether the PDC gain reflects attention or the recording difference |
| `final_03_movement_eegmmidb.py` | Movement indicator, causal replay, channel ladder, EMG-proxy null |
| `final_04_brandl_external.py` | External test on Brandl (zero-shot, calibrated, person-specific, EMG proxy) |
| `final_04b_brandl_training.py` | Brandl used as the training set instead |
| `final_05_demo_stream.py` | Demo score streams (optional `--live` LSL stream) |
| `final_06_figures.py` | Report figures and the merged `final_numbers.md` |
| `final_07_sample_size.py` | Sample size for the prospective study |
| `final_08_brandl_erd_riemann.py` | ERD and Riemannian features for mild distraction |
| `final_09_supp_figures.py` | Extra figure for the supplementary material |

## Reproducing the results

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# download the data into data/ (see data/README.md), then:
cd code
NEUROREHAB_PY=python ./run_final.sh      # JOBS=4 parallel subjects by default
```

Intermediate features are cached in `results/cache/`, which is not tracked. Delete a cache folder to recompute that step. All analyses use seed 42.

## Data and licences

The EEG data are not redistributed. See [data/README.md](data/README.md).
- **EEGMAT** (Zyma et al., 2019) and **EEGMMIDB** (Schalk et al., 2004) are on PhysioNet (Goldberger et al., 2000) under the Open Data Commons Attribution licence.
- **Brandl & Blankertz (2020)** is under **CC BY-NC-ND 4.0**. Only summary statistics derived from it are included here.

## Citation

If you use this code, please cite the project:

> S. Kohli, S. Hong, R. Na, and T. Agarwal, "Low-Channel EEG Attention Monitor for Active and Passive Post-Stroke Hand Rehabilitation," Neural and Rehabilitation Engineering, Johns Hopkins University, 2026.

Please also cite the datasets listed above.
