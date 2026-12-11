"""Loader for 'BCI under distraction' (Brandl & Blankertz, 2020;
doi:10.14279/depositonce-9827.2). BBCI-toolbox structs saved as MATLAB v7.3.

Marker codes (from the authors' preprocessing.m):
    10*k + 1 = left-hand MI, 10*k + 2 = right-hand MI, for secondary task k:
    1 clean | 2 eyes-closed | 3 news | 4 numbers | 5 flicker | 6 vibro-stim
    5 = trial end ('stop'), 101/102 = online feedback decision.
Calibration phase (cell 0) has only codes 11/12 (no distraction, no feedback).
Times are in ms; fs = 1000 Hz; units microvolts; nose reference.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import h5py
import mne
from scipy.signal import resample_poly

from .config import BRANDL_DIR, RESULTS_DIR

TASKS = {1: "clean", 2: "eyes", 3: "news", 4: "numbers", 5: "flicker",
         6: "stimulation"}
CACHE = RESULTS_DIR / "cache" / "brandl"
CACHE.mkdir(parents=True, exist_ok=True)
TARGET_SF = 250.0

# BBCI-specific intermediate positions -> keep names, montage ignores them
_RENAME = {}


def _str(f, ref):
    return "".join(map(chr, f[ref][()].flatten()))


def _read_cnt(f, grp, decim=4):
    clab = [_str(f, r) for r in grp["clab"][:, 0]]
    fs = float(grp["fs"][()].ravel()[0])
    x = grp["x"]
    # HDF5 chunks are (n_ch, 130) -> read contiguous time blocks of ALL
    # channels (row reads would decompress the whole file per channel).
    n = x.shape[1]
    block = 500_000
    full = np.empty(x.shape, dtype=np.float32)
    for a in range(0, n, block):
        full[:, a:a + block] = x[:, a:a + block]
    data = resample_poly(full, 1, decim, axis=1).astype(np.float32) * 1e-6
    del full
    info = mne.create_info(clab, fs / decim, "eeg")
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    raw.set_montage("standard_1005", on_missing="ignore")
    return raw


def _read_mrk(f, grp):
    classes = [_str(f, r).replace("S", "").strip() for r in grp["className"][:, 0]]
    t = grp["time"][()].ravel() / 1000.0          # seconds
    y = grp["y"][()]                               # (n_events, n_classes)
    lab = [classes[int(np.argmax(row))] for row in y]
    codes = [int(c) if c.isdigit() else -1 for c in lab]
    return pd.DataFrame({"onset": t, "code": codes})


def load_brandl(pp, phase="feedback"):
    """Return (raw, trials_df). phase in {'calibration','feedback','rest'}.
    trials_df columns: onset (s), side (left/right), task, block."""
    tag = {"calibration": 0, "feedback": 1, "rest": None}[phase]
    fif = CACHE / f"pp{pp}_{phase}_raw.fif"
    csv = CACHE / f"pp{pp}_{phase}_events.csv"
    if fif.exists() and csv.exists():
        return mne.io.read_raw_fif(fif, preload=True, verbose="ERROR"), pd.read_csv(csv)
    with h5py.File(BRANDL_DIR / f"pp{pp}.mat", "r") as f:
        if phase == "rest":
            raw = _read_cnt(f, f["cnt_rest"])
            mrk = _read_mrk(f, f["mrk_rest"])
            ev = mrk[mrk.code.isin([14, 15])].copy()
            ev["cond"] = ev.code.astype(str)
        else:
            raw = _read_cnt(f, f[f["cnt_orig"][tag, 0]])
            mrk = _read_mrk(f, f[f["mrk_orig"][tag, 0]])
            ev = mrk[(mrk.code >= 11) & (mrk.code <= 62) &
                     (mrk.code % 10).isin([1, 2])].copy()
            ev["task"] = (ev.code // 10).map(TASKS)
            ev["side"] = np.where(ev.code % 10 == 1, "left", "right")
            # blocks = runs of consecutive trials with the same secondary task
            ev["block"] = (ev.task != ev.task.shift()).cumsum()
    raw.save(fif, overwrite=True, verbose="ERROR")
    ev.to_csv(csv, index=False)
    return raw, ev


def brandl_epochs(raw, ev, tmin=-1.0, tmax=4.5):
    sf = raw.info["sfreq"]
    events = np.c_[np.round(ev.onset.to_numpy() * sf).astype(int),
                   np.zeros(len(ev), int), ev.code.to_numpy()]
    ep = mne.Epochs(raw, events, None, tmin, tmax, baseline=None,
                    preload=True, metadata=ev.reset_index(drop=True),
                    verbose="ERROR", event_repeated="drop")
    return ep
