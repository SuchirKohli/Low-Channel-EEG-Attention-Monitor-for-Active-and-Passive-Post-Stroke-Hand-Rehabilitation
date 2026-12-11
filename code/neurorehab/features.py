"""Feature extraction on epoched data.

All functions take X with shape (n_epochs, n_channels, n_times), the sampling
frequency, the epoch time vector, and channel names, so that the same code runs
on PhysioNet, EEGMAT, Brandl and our own recordings.
"""
from __future__ import annotations

import numpy as np
import mne
from scipy import signal

from .config import BANDS, WINDOWS


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def bandpass(X, sfreq, band, causal=False):
    lo, hi = band
    hi = min(hi, sfreq / 2 - 1)
    if causal:
        sos = signal.butter(4, [lo, hi], btype="bandpass", fs=sfreq,
                            output="sos")
        return signal.sosfilt(sos, X, axis=-1)
    return mne.filter.filter_data(X.astype(np.float64), sfreq, lo, hi,
                                  verbose="ERROR")


def envelope_power(X, sfreq, band):
    """Instantaneous band power (squared Hilbert envelope)."""
    Xf = bandpass(X, sfreq, band)
    return np.abs(signal.hilbert(Xf, axis=-1)) ** 2


def tmask(times, win):
    return (times >= win[0]) & (times < win[1])


def ch_idx(ch_names, chans):
    return [ch_names.index(c) for c in chans if c in ch_names]


# ----------------------------------------------------------------------------
# Spectral power
# ----------------------------------------------------------------------------
def welch_logpower(X, sfreq, bands=("theta", "mu", "beta"), fmin_res=1.0):
    """Log band power via Welch per epoch/channel. Returns
    (n_epochs, n_channels * n_bands) and feature names suffixes."""
    nper = int(min(X.shape[-1], sfreq / fmin_res))
    f, P = signal.welch(X, fs=sfreq, nperseg=nper, axis=-1)
    feats = []
    for b in bands:
        lo, hi = BANDS[b] if isinstance(b, str) else b
        m = (f >= lo) & (f < hi)
        feats.append(np.log(P[..., m].mean(axis=-1) + 1e-30))
    return np.concatenate(feats, axis=1), list(bands)


def erd_percent(X, sfreq, times, band, win, baseline=None):
    """ERD/ERS % per epoch/channel, classic Pfurtscheller definition:
    (A_trial - R) / R * 100 with R = baseline power averaged ACROSS trials.
    (A per-trial baseline makes the mean of ratios explode for trials with
    low baseline power.) Negative = ERD, positive = ERS (e.g. PMBR).
    For per-trial decoding features use `erd_db` instead."""
    baseline = baseline or WINDOWS["baseline"]
    P = envelope_power(X, sfreq, band)
    pw = P[..., tmask(times, win)].mean(axis=-1)
    R = P[..., tmask(times, baseline)].mean(axis=-1).mean(axis=0, keepdims=True)
    return (pw - R) / (R + 1e-30) * 100.0


def erd_db(X, sfreq, times, band, win, baseline=None):
    """Per-trial log power ratio window/baseline in dB (robust single-trial
    ERD feature; negative = ERD)."""
    baseline = baseline or WINDOWS["baseline"]
    P = envelope_power(X, sfreq, band)
    pw = P[..., tmask(times, win)].mean(axis=-1)
    pb = P[..., tmask(times, baseline)].mean(axis=-1)
    return 10.0 * np.log10((pw + 1e-30) / (pb + 1e-30))


def erd_timecourse(X, sfreq, times, band, baseline=None, smooth_s=0.25):
    """Trial-averaged ERD% time course (n_channels, n_times)."""
    baseline = baseline or WINDOWS["baseline"]
    P = envelope_power(X, sfreq, band).mean(axis=0)
    k = max(1, int(smooth_s * sfreq))
    P = signal.convolve(P, np.ones((1, k)) / k, mode="same")
    ref = P[:, tmask(times, baseline)].mean(axis=-1, keepdims=True)
    return (P - ref) / ref * 100.0


def tfr_erd(X, sfreq, times, freqs=None, baseline=None, n_cycles=None):
    """Time-frequency ERD% map averaged over trials: (n_ch, n_freqs, n_times)."""
    baseline = baseline or WINDOWS["baseline"]
    freqs = np.arange(4, 36, 1.0) if freqs is None else freqs
    n_cycles = freqs / 2.0 if n_cycles is None else n_cycles
    P = mne.time_frequency.tfr_array_morlet(
        X, sfreq, freqs, n_cycles=n_cycles, output="avg_power", n_jobs=1,
        verbose="ERROR")
    ref = P[..., tmask(times, baseline)].mean(axis=-1, keepdims=True)
    return (P - ref) / ref * 100.0


# ----------------------------------------------------------------------------
# Attention / workload markers
# ----------------------------------------------------------------------------
def band_logpower_window(X, sfreq, times, band, win):
    P = envelope_power(X, sfreq, band)
    return np.log(P[..., tmask(times, win)].mean(axis=-1) + 1e-30)


def classical_engagement_index(X, sfreq, chans_idx=None):
    """Pope et al. (1995) beta / (alpha + theta) per epoch (mean over chans)."""
    f, P = signal.welch(X, fs=sfreq, nperseg=int(min(X.shape[-1], sfreq)),
                        axis=-1)
    if chans_idx is not None:
        P = P[:, chans_idx]

    def bp(b):
        lo, hi = BANDS[b]
        return P[..., (f >= lo) & (f < hi)].mean(axis=-1)
    return (bp("beta") / (bp("alpha") + bp("theta"))).mean(axis=1)


def wpli_epochs(X, sfreq, i, j, band, times=None, win=None):
    """Single-trial weighted phase-lag index between channels i and j,
    computed over time samples within the window (Vinck et al., 2011).
    Insensitive to zero-lag volume conduction. Returns (n_epochs,)."""
    Xf = bandpass(X[:, [i, j]], sfreq, band)
    Z = signal.hilbert(Xf, axis=-1)
    if win is not None:
        Z = Z[..., tmask(times, win)]
    im = np.imag(Z[:, 0] * np.conj(Z[:, 1]))
    return np.abs(im.mean(axis=-1)) / (np.abs(im).mean(axis=-1) + 1e-30)


def plv_epochs(X, sfreq, i, j, band, times=None, win=None):
    Xf = bandpass(X[:, [i, j]], sfreq, band)
    ph = np.angle(signal.hilbert(Xf, axis=-1))
    d = ph[:, 0] - ph[:, 1]
    if win is not None:
        d = d[..., tmask(times, win)]
    return np.abs(np.exp(1j * d).mean(axis=-1))


# ----------------------------------------------------------------------------
# EMG proxy
# ----------------------------------------------------------------------------
def emg_proxy_logpower(X_raw_hf, sfreq, band=None):
    """Log broadband high-frequency power (default 45-70 Hz) per channel.
    X_raw_hf must NOT be low-passed below the band."""
    band = band or BANDS["emg_proxy"]
    hi = min(band[1], sfreq / 2 - 2)
    f, P = signal.welch(X_raw_hf, fs=sfreq,
                        nperseg=int(min(X_raw_hf.shape[-1], sfreq / 2)),
                        axis=-1)
    m = (f >= band[0]) & (f <= hi)
    return np.log(P[..., m].mean(axis=-1) + 1e-30)


# ----------------------------------------------------------------------------
# Feature sets used throughout the project
# ----------------------------------------------------------------------------
def motor_features(X, sfreq, times, ch_names, motor_chans=("C3", "Cz", "C4"),
                   windows=("early", "late", "pmbr"), baseline=None):
    """ERD% in mu and beta over sensorimotor channels in pre-registered
    windows. Returns (features, names)."""
    idx = ch_idx(ch_names, motor_chans)
    feats, names = [], []
    for band in ("mu", "beta"):
        for w in windows:
            if w not in WINDOWS or WINDOWS[w][1] > times[-1] + 1e-9:
                continue
            e = erd_db(X[:, idx], sfreq, times, BANDS[band],
                       WINDOWS[w], baseline)
            feats.append(e)
            names += [f"ERDdB_{band}_{w}_{ch_names[k]}" for k in idx]
    return np.concatenate(feats, axis=1), names


def attention_features(X, sfreq, times, ch_names, win, use_wpli=True):
    """Frontal-midline theta, parietal alpha, theta/alpha ratio, and
    fronto-motor theta wPLI. Returns (features, names)."""
    feats, names = [], []
    if "Fz" in ch_names:
        fz = ch_names.index("Fz")
        th = band_logpower_window(X[:, [fz]], sfreq, times, BANDS["theta"], win)
        feats.append(th); names.append("logtheta_Fz")
    if "Pz" in ch_names:
        pz = ch_names.index("Pz")
        al = band_logpower_window(X[:, [pz]], sfreq, times, BANDS["alpha"], win)
        feats.append(al); names.append("logalpha_Pz")
    if "Fz" in ch_names and "Pz" in ch_names:
        feats.append(th - al); names.append("theta_Fz_minus_alpha_Pz")
    if use_wpli and "Fz" in ch_names:
        for c in ("C3", "C4"):
            if c in ch_names:
                w = wpli_epochs(X, sfreq, ch_names.index("Fz"),
                                ch_names.index(c), BANDS["theta"], times, win)
                feats.append(w[:, None]); names.append(f"wPLItheta_Fz-{c}")
    return np.concatenate(feats, axis=1), names


# ----------------------------------------------------------------------------
# Window-level functional connectivity (final model, add-on candidates).
# Short windows (2-4 s) are too short for filter+Hilbert estimates, so these
# use segment-averaged cross-spectra (Welch-style) or an MVAR fit instead.
# ----------------------------------------------------------------------------
def _cross_spectra(X, sfreq, i, j, nperseg=None):
    """Per-window cross-spectra from Hann-tapered, 50%-overlapping segments.
    X: (n_win, n_ch, n_t). Returns f, Sxy (n_win, n_seg, n_f), Sxx, Syy."""
    nperseg = int(nperseg or sfreq / 2)
    step = nperseg // 2
    n_t = X.shape[-1]
    starts = np.arange(0, n_t - nperseg + 1, step)
    w = np.hanning(nperseg)
    segs = np.stack([X[:, [i, j], s:s + nperseg] for s in starts], axis=1)
    segs = segs - segs.mean(axis=-1, keepdims=True)
    F = np.fft.rfft(segs * w, axis=-1)
    f = np.fft.rfftfreq(nperseg, 1 / sfreq)
    Sxy = F[:, :, 0] * np.conj(F[:, :, 1])
    return f, Sxy, np.abs(F[:, :, 0]) ** 2, np.abs(F[:, :, 1]) ** 2


def wpli_window(X, sfreq, i, j, band):
    """Weighted phase-lag index (Vinck et al., 2011) per window, estimated
    over segments x frequency bins in `band`. Returns (n_win,)."""
    f, Sxy, _, _ = _cross_spectra(X, sfreq, i, j)
    m = (f >= band[0]) & (f < band[1])
    im = np.imag(Sxy[..., m]).reshape(len(Sxy), -1)
    return np.abs(im.mean(axis=1)) / (np.abs(im).mean(axis=1) + 1e-30)


def imcoh_window(X, sfreq, i, j, band):
    """|Imaginary coherency| (Nolte et al., 2004) per window, band-averaged.
    Like wPLI it ignores zero-lag (volume-conducted) coupling."""
    f, Sxy, Sxx, Syy = _cross_spectra(X, sfreq, i, j)
    m = (f >= band[0]) & (f < band[1])
    coh = Sxy.mean(axis=1) / np.sqrt(Sxx.mean(axis=1) * Syy.mean(axis=1) + 1e-30)
    return np.abs(np.imag(coh[:, m])).mean(axis=1)


def var_order_bic(X_base, max_order=10):
    """Choose one MVAR order per subject by BIC on baseline windows
    (statsmodels), returning the median over windows. X_base: (n, ch, t)."""
    from statsmodels.tsa.api import VAR
    orders = []
    for x in X_base[: min(len(X_base), 10)]:
        z = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-12)
        try:
            sel = VAR(z.T).select_order(maxlags=max_order)
            orders.append(max(1, int(sel.bic)))
        except Exception:      # noqa: BLE001 - degenerate window
            continue
    return int(np.median(orders)) if orders else 5


def _fit_var_ols(x, p):
    """Least-squares MVAR(p) on one window x (ch, t). Returns A (p, ch, ch)
    and a stability flag (all companion eigenvalues inside unit circle)."""
    n, T = x.shape
    Y = x[:, p:]
    Z = np.vstack([x[:, p - k:T - k] for k in range(1, p + 1)])
    B = np.linalg.lstsq(Z.T, Y.T, rcond=None)[0].T      # (n, n*p)
    A = B.reshape(n, p, n).transpose(1, 0, 2)
    comp = np.zeros((n * p, n * p))
    comp[:n] = B
    if p > 1:
        comp[n:, :-n] = np.eye(n * (p - 1))
    stable = bool(np.all(np.abs(np.linalg.eigvals(comp)) < 1.0))
    return A, stable


def pdc_window(X, sfreq, ch_idx_list, pairs, bands, order):
    """Partial directed coherence (Baccala & Sameshima, 2001) per window.

    X: (n_win, ch, t), ch_idx_list: channel indices fed to the MVAR,
    pairs: list of (target, source) positions *within* ch_idx_list,
    bands: list of (lo, hi). Returns (features (n_win, n_pairs*n_bands),
    stable (n_win,) bool)."""
    out, ok = [], []
    for x in X[:, ch_idx_list]:
        z = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-12)
        A, stable = _fit_var_ols(z, order)
        row = []
        for lo, hi in bands:
            fr = np.arange(lo, hi, 0.5)
            k = np.arange(1, order + 1)
            E = np.exp(-2j * np.pi * np.outer(fr, k) / sfreq)      # (f, p)
            Af = np.eye(len(ch_idx_list))[None] - np.einsum("fp,pij->fij", E, A)
            den = np.sqrt((np.abs(Af) ** 2).sum(axis=1))           # (f, j)
            pdc = np.abs(Af) / (den[:, None, :] + 1e-30)
            row += [pdc[:, t, s].mean() for t, s in pairs]
        out.append(row)
        ok.append(stable)
    return np.asarray(out), np.asarray(ok)
