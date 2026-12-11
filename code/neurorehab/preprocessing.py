"""Preprocessing: filtering (offline zero-phase AND causal/online), channel
subsetting with consistent re-referencing, and BSS-CCA muscle-artifact removal
for low-channel montages (De Clercq et al., 2006).
"""
from __future__ import annotations

import numpy as np
import mne
from scipy import signal, linalg

from .config import PREPROC, BANDS


# ----------------------------------------------------------------------------
# Channel handling
# ----------------------------------------------------------------------------
def pick_montage(inst, channels, reference="average"):
    """Return a copy of `inst` restricted to `channels`, re-referenced *within*
    the subset.

    Re-referencing after subsetting simulates what a real low-channel headset
    would record (the average reference of 8 electrodes is not the average
    reference of 64). Use reference=None to keep the original reference
    (e.g. linked ears / mastoids which a real headset would also use).
    """
    present = [c for c in channels if c in inst.ch_names]
    missing = sorted(set(channels) - set(present))
    if missing:
        raise ValueError(f"Channels missing from recording: {missing}")
    out = inst.copy().pick(present)
    if reference == "average" and len(present) > 2:
        out.set_eeg_reference("average", projection=False, verbose="ERROR")
    elif reference == "bipolar_lr" and len(present) == 2:
        pass  # C3/C4 kept on their original reference; documented choice
    return out


def available(inst, channels):
    return [c for c in channels if c in inst.ch_names]


# ----------------------------------------------------------------------------
# Offline (zero-phase) filtering
# ----------------------------------------------------------------------------
def basic_filter(raw, l_freq=None, h_freq=None, notch=None, resample=None):
    l_freq = PREPROC["l_freq"] if l_freq is None else l_freq
    h_freq = PREPROC["h_freq"] if h_freq is None else h_freq
    raw = raw.copy()
    if notch and notch < raw.info["sfreq"] / 2:
        raw.notch_filter(notch, verbose="ERROR")
    raw.filter(l_freq, h_freq, verbose="ERROR")
    if resample and raw.info["sfreq"] > resample:
        raw.resample(resample, verbose="ERROR")
    return raw


# ----------------------------------------------------------------------------
# Causal (online) filtering
# ----------------------------------------------------------------------------
class CausalFilter:
    """Streaming IIR band-pass (+ optional notch) with persistent state.

    Use for the online simulation / live monitor: unlike mne.filter (zero-phase,
    non-causal) it only uses past samples.
    """

    def __init__(self, sfreq, n_channels, l_freq=1.0, h_freq=40.0, notch=None,
                 order=4):
        sos = [signal.butter(order, [l_freq, h_freq], btype="bandpass",
                             fs=sfreq, output="sos")]
        if notch and notch < sfreq / 2:
            b, a = signal.iirnotch(notch, 30.0, fs=sfreq)
            sos.append(signal.tf2sos(b, a))
        self.sos = np.vstack(sos)
        self.zi = np.zeros((self.sos.shape[0], n_channels, 2))

    def __call__(self, chunk):
        """chunk: (n_channels, n_samples) -> filtered chunk (same shape)."""
        out, self.zi = signal.sosfilt(self.sos, chunk, axis=-1, zi=self.zi)
        return out


def causal_filter_array(data, sfreq, **kw):
    f = CausalFilter(sfreq, data.shape[0], **kw)
    return f(data)


# ----------------------------------------------------------------------------
# BSS-CCA muscle artifact removal (De Clercq et al., 2006)
# ----------------------------------------------------------------------------
def _inv_sqrt(C, eps=1e-10):
    w, V = linalg.eigh(C)
    w = np.clip(w, eps * w.max(), None)
    return V @ np.diag(w ** -0.5) @ V.T


def bss_cca_unmix(X):
    """Blind source separation by CCA between X(t) and X(t-1).

    Sources are ordered by decreasing lag-1 autocorrelation. EEG rhythms are
    strongly autocorrelated; broadband EMG is close to white.

    X: (n_channels, n_samples). Returns W (unmixing), A (mixing), rho.
    """
    X = X - X.mean(axis=1, keepdims=True)
    X0, X1 = X[:, 1:], X[:, :-1]
    n = X0.shape[1]
    Cxx = X0 @ X0.T / n
    Cyy = X1 @ X1.T / n
    Cxy = X0 @ X1.T / n
    Kx, Ky = _inv_sqrt(Cxx), _inv_sqrt(Cyy)
    U, s, _ = linalg.svd(Kx @ Cxy @ Ky)
    W = U.T @ Kx
    A = linalg.pinv(W)
    return W, A, s


def bss_cca_clean(X, sfreq, emg_band=(25.0, None), eeg_band=(2.0, 25.0),
                  ratio_thresh=0.6, max_remove=None):
    """Remove CCA components whose spectrum is EMG-like.

    A component is flagged when power(emg_band) / power(eeg_band) exceeds
    `ratio_thresh`. Returns cleaned data and the indices of removed components.
    Works on any number of channels >= 2 (no underdetermined-ICA problem).
    """
    W, A, rho = bss_cca_unmix(X)
    S = W @ (X - X.mean(axis=1, keepdims=True))
    nper = int(min(S.shape[1], 2 * sfreq))
    f, P = signal.welch(S, fs=sfreq, nperseg=nper, axis=-1)
    hi = emg_band[1] or (sfreq / 2 - 1)
    emg = P[:, (f >= emg_band[0]) & (f <= hi)].mean(axis=1)
    eeg = P[:, (f >= eeg_band[0]) & (f < eeg_band[1])].mean(axis=1)
    ratio = emg / (eeg + 1e-30)
    bad = np.where(ratio > ratio_thresh)[0]
    if max_remove is not None and len(bad) > max_remove:
        bad = bad[np.argsort(ratio[bad])[::-1][:max_remove]]
    S[bad] = 0.0
    Xc = A @ S + X.mean(axis=1, keepdims=True)
    return Xc, bad, rho, ratio


def bss_cca_raw(raw, win_s=4.0, **kw):
    """Apply BSS-CCA in consecutive windows over a Raw object (offline use).
    Must be run BEFORE low-pass filtering below the EMG band."""
    raw = raw.copy()
    X = raw.get_data(picks="eeg")
    sf = raw.info["sfreq"]
    w = int(win_s * sf)
    out = X.copy()
    n_removed = []
    for start in range(0, X.shape[1], w):
        seg = X[:, start:start + w]
        if seg.shape[1] < sf:      # too short, leave as is
            continue
        clean, bad, _, _ = bss_cca_clean(seg, sf, **kw)
        out[:, start:start + w] = clean
        n_removed.append(len(bad))
    picks = mne.pick_types(raw.info, eeg=True)
    raw._data[picks] = out
    return raw, np.array(n_removed)
