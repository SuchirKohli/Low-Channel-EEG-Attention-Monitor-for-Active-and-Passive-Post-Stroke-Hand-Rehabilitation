"""Central configuration: paths, frequency bands, time windows, montages.

Everything that defines *what* we analyse lives here so that the public-data
preliminary analyses and the analysis of our own recordings use identical
parameters (pre-registered before we collect data).
"""
from pathlib import Path
import os

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(os.environ.get(
    "NEUROREHAB_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
for _d in (RESULTS_DIR, FIG_DIR, TABLE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

EEGMMIDB_DIR = DATA_DIR / "eegmmidb"
EEGMAT_DIR = DATA_DIR / "eegmat" / "eeg-during-mental-arithmetic-tasks-1.0.0"
BRANDL_DIR = DATA_DIR / "brandl"
OWN_DIR = DATA_DIR / "own"          # our recordings (XDF / FIF / BrainVision)

# ----------------------------------------------------------------------------
# Frequency bands (Hz)
# ----------------------------------------------------------------------------
BANDS = {
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),     # posterior alpha (Pz)
    "mu": (8.0, 13.0),        # sensorimotor mu (C3/Cz/C4)
    "beta": (13.0, 30.0),
    "lowbeta": (13.0, 20.0),
    "highbeta": (20.0, 30.0),
    # Broadband high-frequency power used as an EMG proxy when no EMG channel
    # exists (Whitham 2007: scalp power > ~20-30 Hz is EMG dominated).
    "emg_proxy": (45.0, 70.0),
}

# ----------------------------------------------------------------------------
# Montages (10-10 names, MNE standard_1005 spelling)
# ----------------------------------------------------------------------------
MONTAGES = {
    # 5 channels present in *all three* public datasets AND our cap ->
    # used for cross-dataset transfer of the 2-D engagement index.
    "core5": ["Fz", "C3", "Cz", "C4", "Pz"],
    # Target 8-channel montage from the SOP.
    "target8": ["Fz", "FCz", "C3", "Cz", "C4", "CP3", "CP4", "Pz"],
    "four": ["Fz", "C3", "C4", "Pz"],
    "two": ["C3", "C4"],
    "sixteen": ["F3", "Fz", "F4", "FC3", "FCz", "FC4", "C3", "Cz", "C4",
                "CP3", "CPz", "CP4", "P3", "Pz", "P4", "Oz"],
}
# Order of the channel-reduction (Pareto) ladder
PARETO_LADDER = ["full", "sixteen", "target8", "core5", "four", "two"]

# Channels at the scalp periphery that pick up cranial / neck EMG best; used for
# the EMG-proxy "null" classifier when no real EMG channel is available.
PERIPHERAL_CHANNELS = ["FT7", "FT8", "T7", "T8", "TP7", "TP8", "F7", "F8",
                       "T3", "T4", "T5", "T6", "Fp1", "Fp2", "O1", "O2"]

# ----------------------------------------------------------------------------
# Preprocessing defaults
# ----------------------------------------------------------------------------
PREPROC = {
    "l_freq": 1.0,
    "h_freq": 40.0,          # analysis band; EMG proxy computed before LP
    "notch": 60.0,           # 50.0 for European datasets (Brandl, EEGMAT)
    "resample": 250.0,
    "reference": "average",  # for subsets we re-reference to the subset
}

# ----------------------------------------------------------------------------
# Time windows (s, relative to GO / movement onset). Pre-registered.
# ----------------------------------------------------------------------------
WINDOWS = {
    "baseline": (-1.5, -0.5),
    "early": (0.0, 1.0),       # volitional ERD onset (Tacchino 2017)
    "late": (1.5, 2.5),        # afferent-driven ERD in passive movement
    "sustained": (0.5, 3.0),
    "pmbr": (3.5, 5.5),        # post-movement beta rebound (3 s movement)
}

# ----------------------------------------------------------------------------
# Our own paradigm: condition codes (2x2 factorial + rest)
# ----------------------------------------------------------------------------
CONDITIONS = {
    "REST": dict(source="none", attention="none"),
    "AF": dict(source="active", attention="focused"),      # active-focused
    "AD": dict(source="active", attention="distracted"),   # active-distracted
    "PA": dict(source="passive", attention="focused"),     # passive-attended
    "PD": dict(source="passive", attention="distracted"),  # passive-distracted ("slacking")
}

RANDOM_STATE = 42

# ----------------------------------------------------------------------------
# FINAL MODEL / validation (Dec 2026, public-data version). Fixed before the
# final analyses were run; see project README "Validation plan".
# ----------------------------------------------------------------------------
FINAL = {
    "win_s": 2.0,            # feature window
    "test_step_s": 2.0,      # test windows: non-overlapping
    "train_step_s": 0.5,     # calibration/training windows: overlapping
    "gap_s": 2.0,            # discarded between calibration and test
    "test_frac": 0.5,        # last 50% of each recording = test set
    "calib_fracs": (0.0, 0.15, 0.30, 0.48),   # learning curve (0.48 = all
                                              # data before the gap)
    "n_boot": 50,            # uncertainty ensemble size
    "band_q": (10, 90),      # uncertainty band percentiles
    "smooth_s": 3.0,         # display smoothing (demo only)
    "online_step_s": 0.25,   # demo / online update rate (4 Hz)
    "pdc_win_s": 4.0,        # MVAR window for PDC
    "n_random_sets": 50,     # random channel sets per size (ladder)
    "auc_target": 0.70,
    "ladder_tol": 0.05,
}
# Channel ladders (fixed, region-based; Fz = frontal-midline theta, Pz =
# parietal alpha, C3/Cz/C4 = sensorimotor mu/beta are kept at every step).
MONTAGES.update({
    # EEGMAT has no FCz/CP3/CP4 -> symmetric 9-channel equivalent (team choice)
    "eegmat9": ["Fz", "F3", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4"],
    "attn_two": ["Fz", "Pz"],
})
ATTN_LADDER_EEGMAT = ["full", "eegmat9", "core5", "four", "attn_two"]
ATTN_LADDER_BRANDL = ["full", "sixteen", "target8", "core5", "four", "attn_two"]
MOVE_LADDER = ["full", "sixteen", "target8", "core5", "four", "two"]
