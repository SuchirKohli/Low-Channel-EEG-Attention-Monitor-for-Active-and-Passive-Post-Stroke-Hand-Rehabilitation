# Developer guide

`neurorehab/` is a small library used by every analysis script.

| Module | Contents |
|---|---|
| `config.py` | Paths (override the root with `NEUROREHAB_ROOT`), frequency bands, windows, montages, channel ladders, success criteria |
| `io_loaders.py` | EEGMAT and EEGMMIDB loaders (MNE), plus a loader for our own XDF/FIF/BrainVision sessions |
| `brandl.py` | Brandl & Blankertz `.mat` (v7.3) loader, resampled to 250 Hz |
| `preprocessing.py` | `CausalFilter` (streaming band-pass + notch with persistent state), BSS-CCA muscle-artifact removal (available, not used in the reported analyses) |
| `features.py` | Band power, wPLI, imaginary coherence, PDC (MVAR) |
| `engagement.py` | `score_features` (the 9 core features), `Baseline` (rest z-scoring), `AttentionScore` (sLDA + Platt + 50-model bootstrap ensemble), `MovementDetector` |
| `models.py` | Shrinkage LDA and Riemannian pipelines |
| `evaluation.py` | AUC with block-bootstrap CIs, sign-flip test, random channel subsets |
| `markers.py` | Event-marker codes for the planned recordings |

Scripts in `scripts/` are numbered in run order. Each one writes its numbers to `../results/tables/final_*` and caches per-subject features in `../results/cache/`. Run them through `./run.sh`, which picks the interpreter from `NEUROREHAB_PY`.

The per-subject scripts (final_02, 03, 04) accept `--jobs N` to process subjects in parallel; final_02 and final_03 also accept `--quick` (a few subjects, for testing).
