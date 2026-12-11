"""Dataset loaders. Each returns MNE objects with standard 10-10 channel names
so downstream code is dataset-agnostic.

  * PhysioNet EEG Motor Movement/Imagery (Schalk et al., 2004)  -> load_eegmmidb
  * PhysioNet EEG during Mental Arithmetic (Zyma et al., 2019)  -> load_eegmat
  * BCI under distraction (Brandl & Blankertz, 2020)            -> load_brandl
  * Our own recordings (XDF from LabRecorder, FIF from our
    recorder, or BrainVision/EDF with TTL triggers)             -> load_own
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
import mne

from .config import EEGMMIDB_DIR, EEGMAT_DIR, BRANDL_DIR, CONDITIONS
from . import markers as mk

mne.set_log_level("ERROR")


# ----------------------------------------------------------------------------
# PhysioNet EEGMMIDB
# ----------------------------------------------------------------------------
EXEC_RUNS = [3, 7, 11]     # executed left/right fist open-close
IMAG_RUNS = [4, 8, 12]     # imagined left/right fist
BASELINE_EO = 1            # eyes-open resting baseline (1 min)


def load_eegmmidb(subject, runs=EXEC_RUNS):
    files = []
    for r in runs:
        f = glob.glob(str(EEGMMIDB_DIR / "**" / f"S{subject:03d}R{r:02d}.edf"),
                      recursive=True)
        if not f:
            raise FileNotFoundError(f"S{subject:03d}R{r:02d}.edf")
        files.append(f[0])
    raws = [mne.io.read_raw_edf(f, preload=True) for f in files]
    raw = mne.concatenate_raws(raws)
    mne.datasets.eegbci.standardize(raw)
    raw.set_montage("standard_1005", on_missing="ignore")
    return raw


def eegmmidb_epochs(raw, tmin=-2.0, tmax=6.0):
    """Movement epochs (T1/T2 = left/right fist) and rest epochs (T0).

    Returns (epochs_move, epochs_rest). Movement lasts ~4.1 s; each movement
    is preceded by ~4.2 s of rest, so [-1.5, -0.5] is a clean baseline.
    """
    ev, ev_id = mne.events_from_annotations(raw)
    move_id = {k: v for k, v in ev_id.items() if k in ("T1", "T2")}
    ep_move = mne.Epochs(raw, ev, move_id, tmin, tmax, baseline=None,
                         preload=True, reject_by_annotation=False,
                         on_missing="ignore")
    ep_rest = mne.Epochs(raw, ev, {"T0": ev_id["T0"]}, 0.0, 4.0,
                         baseline=None, preload=True, on_missing="ignore")
    return ep_move, ep_rest


# ----------------------------------------------------------------------------
# PhysioNet EEGMAT (mental arithmetic)
# ----------------------------------------------------------------------------
def load_eegmat(subject):
    """Return (raw_rest, raw_task) for Subject00..Subject35.
    rest = last 60 s of the 180 s background recording (closest in time to the
    task); task = 60 s of serial subtraction. Linked-ear reference."""
    out = []
    for k in (1, 2):
        raw = mne.io.read_raw_edf(EEGMAT_DIR / f"Subject{subject:02d}_{k}.edf",
                                  preload=True)
        raw.rename_channels(lambda c: c.replace("EEG ", "").replace("ECG ", ""))
        raw.drop_channels([c for c in raw.ch_names if c in ("A2-A1",)])
        if "ECG" in raw.ch_names:
            raw.set_channel_types({"ECG": "ecg"})
        # Old 10-20 names -> 10-10
        raw.rename_channels({c: n for c, n in
                             {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}.items()
                             if c in raw.ch_names})
        raw.set_montage("standard_1005", on_missing="ignore")
        if k == 1 and raw.times[-1] > 61:
            raw.crop(raw.times[-1] - 60.0, None)
        out.append(raw)
    return tuple(out)


def eegmat_subject_info():
    return pd.read_csv(EEGMAT_DIR / "subject-info.csv")


# ----------------------------------------------------------------------------
# Brandl & Blankertz 2020 (BBCI format, MATLAB v7.3 / HDF5)
# ----------------------------------------------------------------------------
# Implemented in brandl.py (needs h5py + the file structure inspection).
def load_brandl(pp, phase="feedback"):
    from .brandl import load_brandl as _lb
    return _lb(pp, phase)


# ----------------------------------------------------------------------------
# Our own recordings
# ----------------------------------------------------------------------------
def _types_from_names(names):
    t = []
    for n in names:
        u = n.upper()
        if u.startswith("EMG") or u in ("FDS", "EDC", "TRAP", "FLEX", "EXT"):
            t.append("emg")
        elif u.startswith("EOG") or u in ("HEOG", "VEOG"):
            t.append("eog")
        elif u.startswith("ACC") or u.startswith("GYR") or u.startswith("IMU") \
                or u.startswith("FLEXSENS") or u.startswith("AUX"):
            t.append("misc")
        elif u.startswith("TRIG") or u.startswith("STI"):
            t.append("stim")
        else:
            t.append("eeg")
    return t


def load_xdf(path, eeg_stream_type="EEG", marker_stream_name=None,
             extra_stream_types=("EMG", "ACC", "IMU")):
    """Load a LabRecorder XDF into an MNE Raw with marker annotations.
    Auxiliary streams (separate EMG/IMU devices) are resampled onto the EEG
    clock and appended as extra channels."""
    import pyxdf
    streams, _ = pyxdf.load_xdf(str(path), dejitter_timestamps=True)
    eeg = [s for s in streams if s["info"]["type"][0].upper() == eeg_stream_type]
    if not eeg:
        raise RuntimeError(f"No stream of type {eeg_stream_type} in {path}")
    eeg = max(eeg, key=lambda s: len(s["time_stamps"]))
    sf = float(eeg["info"]["nominal_srate"][0])
    names = _xdf_channel_names(eeg)
    data = np.asarray(eeg["time_series"], dtype=float).T
    units = _xdf_channel_units(eeg)
    scale = np.array([1e-6 if (u or "microvolts").lower() in
                      ("microvolts", "uv", "µv") else 1.0 for u in units])
    data = data * scale[:, None]
    t0 = eeg["time_stamps"][0]
    info = mne.create_info(names, sf, _types_from_names(names))
    raw = mne.io.RawArray(data, info)

    # auxiliary streams (e.g. separate EMG amp, IMU on the hand)
    t_eeg = eeg["time_stamps"]
    for s in streams:
        typ = s["info"]["type"][0].upper()
        if s is eeg or typ not in extra_stream_types or len(s["time_stamps"]) < 2:
            continue
        an = [f"{typ}_{n}" for n in _xdf_channel_names(s)]
        ad = np.asarray(s["time_series"], dtype=float)
        ad = np.stack([np.interp(t_eeg, s["time_stamps"], ad[:, k])
                       for k in range(ad.shape[1])])
        if typ == "EMG":
            ad = ad * 1e-6
        ainfo = mne.create_info(an, sf, ["emg" if typ == "EMG" else "misc"] * len(an))
        raw.add_channels([mne.io.RawArray(ad, ainfo)], force_update_info=True)

    mk_streams = [s for s in streams if s["info"]["type"][0].lower() == "markers"]
    if marker_stream_name:
        mk_streams = [s for s in mk_streams
                      if s["info"]["name"][0] == marker_stream_name]
    on, desc = [], []
    for s in mk_streams:
        for ts, val in zip(s["time_stamps"], s["time_series"]):
            on.append(ts - t0)
            desc.append(str(val[0]))
    raw.set_annotations(mne.Annotations(on, [0.0] * len(on), desc))
    raw.set_montage("standard_1005", on_missing="ignore")
    return raw


def _xdf_channel_names(stream):
    n = int(stream["info"]["channel_count"][0])
    try:
        chs = stream["info"]["desc"][0]["channels"][0]["channel"]
        names = [c["label"][0] for c in chs]
        if len(names) == n:
            return names
    except (KeyError, IndexError, TypeError):
        pass
    return [f"ch{i + 1}" for i in range(n)]


def _xdf_channel_units(stream):
    n = int(stream["info"]["channel_count"][0])
    try:
        chs = stream["info"]["desc"][0]["channels"][0]["channel"]
        return [c.get("unit", ["microvolts"])[0] for c in chs]
    except (KeyError, IndexError, TypeError):
        return ["microvolts"] * n


def load_own(path):
    """Load one of our sessions. Supports .xdf, .fif, .vhdr, .edf/.bdf.
    Hardware-trigger formats are converted to the string-marker scheme."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".xdf":
        raw = load_xdf(path)
    elif ext == ".fif":
        raw = mne.io.read_raw_fif(path, preload=True)
    elif ext in (".vhdr", ".edf", ".bdf"):
        raw = (mne.io.read_raw_brainvision(path, preload=True) if ext == ".vhdr"
               else mne.io.read_raw(path, preload=True))
        raw = _ttl_to_string_annotations(raw)
        raw.set_channel_types({c: t for c, t in
                               zip(raw.ch_names, _types_from_names(raw.ch_names))
                               if t != "eeg"})
        raw.set_montage("standard_1005", on_missing="ignore")
    else:
        raise ValueError(f"Unsupported format {ext}")
    return raw


def _ttl_to_string_annotations(raw):
    """BrainVision 'Stimulus/S 22' or EDF numeric triggers -> 'go/AF' ..."""
    on, desc = [], []
    for a in raw.annotations:
        d = a["description"]
        digits = "".join(ch for ch in d if ch.isdigit())
        if not digits:
            continue
        info = mk.decode_ttl(int(digits))
        desc.append(mk.make_marker(info["event"], info["cond"]))
        on.append(a["onset"])
    raw.set_annotations(mne.Annotations(on, [0.0] * len(on), desc))
    return raw


def own_epochs(raw, tmin=-2.0, tmax=6.5, onset_event="go", movement_onsets=None):
    """Epoch our recordings around GO (or around kinematic movement onset if
    `movement_onsets` (seconds, per trial) are given). Returns Epochs with
    metadata columns: cond, source, attention, block, trial."""
    rows, onsets = [], []
    for a in raw.annotations:
        m = mk.parse_marker(a["description"])
        if m["event"] == onset_event and m["cond"] is not None:
            rows.append(dict(cond=m["cond"], block=m["block"], trial=m["trial"],
                             **CONDITIONS[m["cond"]]))
            onsets.append(a["onset"])
    if not rows:
        raise RuntimeError("No GO markers found")
    meta = pd.DataFrame(rows)
    if movement_onsets is not None:
        onsets = np.asarray(movement_onsets)
    sf = raw.info["sfreq"]
    codes = meta["cond"].map(mk.COND_BASE).to_numpy()
    events = np.c_[np.round(np.asarray(onsets) * sf).astype(int) + raw.first_samp,
                   np.zeros(len(onsets), int), codes]
    event_id = {c: mk.COND_BASE[c] for c in meta["cond"].unique()}
    ep = mne.Epochs(raw, events, event_id, tmin, tmax, baseline=None,
                    preload=True, metadata=meta, reject_by_annotation=False,
                    event_repeated="drop")
    return ep
