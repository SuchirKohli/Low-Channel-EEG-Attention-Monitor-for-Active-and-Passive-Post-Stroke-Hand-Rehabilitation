"""Two-dimensional engagement index (Motor drive x Attentional focus).

Rather than one 0-100 number that conflates "not moving" with "distracted",
the monitor outputs two 0-100 scores:

    Motor-drive score  M(t): volitional sensorimotor activation
                              (mu/beta desynchronisation at C3/Cz/C4 relative
                              to the subject's resting baseline)
    Attention score    A(t): attentional focus vs. cognitive distraction
                              (Fz theta, Pz alpha, Fz-C3/C4 theta wPLI)

Each score = 100 / (1 + exp(-k * d)) where d is the decision value of a
shrinkage-LDA trained on window-level features that were z-scored against
the subject's own label-free resting baseline (the 2-min baseline in our
SOP). Both axes use only the 5-channel core montage (Fz, C3, Cz, C4, Pz), so
models can be trained on public datasets and transferred to our recordings.
"""
from __future__ import annotations

import time
import numpy as np
from scipy import signal

from .config import BANDS
from .features import wpli_epochs
from .preprocessing import CausalFilter


# ----------------------------------------------------------------------------
# Window-level features (no trial baseline needed -> usable online)
# ----------------------------------------------------------------------------
def _welch_band(X, sf, band):
    nper = int(min(X.shape[-1], sf))
    f, P = signal.welch(X, fs=sf, nperseg=nper, axis=-1)
    m = (f >= band[0]) & (f < band[1])
    return np.log(P[..., m].mean(axis=-1) + 1e-30)


ATTN_NAMES = ["logtheta_Fz", "logalpha_Pz", "theta_Fz_minus_alpha_Pz",
              "wPLItheta_Fz-C3", "wPLItheta_Fz-C4"]
MOTOR_NAMES = [f"log{b}_{c}" for b in ("mu", "beta") for c in ("C3", "Cz", "C4")]


def attention_window_features(X, sf, ch):
    fz, pz = ch.index("Fz"), ch.index("Pz")
    th = _welch_band(X[:, fz], sf, BANDS["theta"])
    al = _welch_band(X[:, pz], sf, BANDS["alpha"])
    w3 = wpli_epochs(X, sf, fz, ch.index("C3"), BANDS["theta"])
    w4 = wpli_epochs(X, sf, fz, ch.index("C4"), BANDS["theta"])
    return np.c_[th, al, th - al, w3, w4], list(ATTN_NAMES)


def motor_window_features(X, sf, ch):
    cols = []
    for b in ("mu", "beta"):
        for c in ("C3", "Cz", "C4"):
            cols.append(_welch_band(X[:, ch.index(c)], sf, BANDS[b]))
    return np.c_[tuple(cols)], list(MOTOR_NAMES)


def baseline_normalise(F, F_base):
    mu = F_base.mean(axis=0)
    sd = F_base.std(axis=0, ddof=1) + 1e-12
    return (F - mu) / sd


def to_score(decision, k=1.0):
    return 100.0 / (1.0 + np.exp(-k * np.asarray(decision)))


# ----------------------------------------------------------------------------
class EngagementIndex:
    """Offline/online 2-D index.

    motor_model : fitted sklearn model, classes 0=rest, 1=movement
    attn_model  : fitted sklearn model, classes 0=rest/focused, 1=distracted
                  -> attention score A = 100 - score(distraction)
    """

    def __init__(self, motor_model, attn_model, sfreq, ch_names, k=1.0):
        self.motor_model, self.attn_model = motor_model, attn_model
        self.sf, self.ch, self.k = sfreq, list(ch_names), k
        self.base_m = self.base_a = None

    def calibrate(self, X_base):
        """X_base: resting-baseline windows (n, ch, t)."""
        self.base_m = motor_window_features(X_base, self.sf, self.ch)[0]
        self.base_a = attention_window_features(X_base, self.sf, self.ch)[0]
        return self

    def scores(self, X):
        fm = baseline_normalise(motor_window_features(X, self.sf, self.ch)[0],
                                self.base_m)
        fa = baseline_normalise(attention_window_features(X, self.sf, self.ch)[0],
                                self.base_a)
        M = to_score(self.motor_model.decision_function(fm), self.k)
        A = 100.0 - to_score(self.attn_model.decision_function(fa), self.k)
        return M, A


class OnlineEngagementMonitor:
    """Streaming wrapper: causal filter + ring buffer + EngagementIndex.

    feed(chunk) with (n_channels, n_samples) arrays as they arrive from LSL;
    returns (M, A, latency_ms) every `step_s` seconds once the buffer is full.
    """

    def __init__(self, index: EngagementIndex, win_s=2.0, step_s=0.25,
                 notch=60.0):
        self.ix = index
        n = len(index.ch)
        self.filt = CausalFilter(index.sf, n, 1.0, 40.0, notch=notch)
        self.win = int(win_s * index.sf)
        self.step = int(step_s * index.sf)
        self.buf = np.zeros((n, self.win))
        self.filled = 0
        self.since = 0

    def feed(self, chunk):
        y = self.filt(chunk)
        m = y.shape[1]
        self.buf = np.concatenate([self.buf[:, m:], y], axis=1)[:, -self.win:]
        self.filled += m
        self.since += m
        if self.filled < self.win or self.since < self.step:
            return None
        self.since = 0
        t = time.perf_counter()
        M, A = self.ix.scores(self.buf[None])
        return float(M[0]), float(A[0]), (time.perf_counter() - t) * 1000


# ============================================================================
# FINAL MODEL (Dec 2026): single 0-100 attention score + movement indicator.
# Matches the final proposal: Fz theta, Pz alpha, their contrast and mu/beta at
# C3/Cz/C4, z-scored to the subject's rest, shrinkage LDA, Platt-calibrated
# probability of the FOCUSED state x 100, with a bootstrap uncertainty band.
# (EngagementIndex above is kept only for the preliminary scripts.)
# ============================================================================
from sklearn.linear_model import LogisticRegression          # noqa: E402

from .features import (wpli_window, imcoh_window, pdc_window,  # noqa: E402
                       var_order_bic)

CORE_NAMES = (["logtheta_Fz", "logalpha_Pz", "theta_Fz_minus_alpha_Pz"]
              + [f"log{b}_{c}" for b in ("mu", "beta") for c in ("C3", "Cz", "C4")])
CONN_PAIRS = [("Fz", "C3"), ("Fz", "C4"), ("Fz", "Pz")]
PDC_CHANS = ["Fz", "C3", "Cz", "C4", "Pz"]
# (target <- source) pairs, fronto-motor and fronto-parietal, both directions
PDC_PAIRS = [("C3", "Fz"), ("C4", "Fz"), ("Fz", "C3"), ("Fz", "C4"),
             ("Pz", "Fz"), ("Fz", "Pz")]


def _welch_all(X, sf):
    """One Welch PSD for all windows/channels (fast path for online use)."""
    nper = int(min(X.shape[-1], sf))
    return signal.welch(X, fs=sf, nperseg=nper, axis=-1)


def _band(f, Pw, band):
    m = (f >= band[0]) & (f < band[1])
    return np.log(Pw[..., m].mean(axis=-1) + 1e-30)


def score_features(X, sf, ch, extras=(), X_long=None, var_order=5):
    """Window features for the attention score.

    X       : (n, ch, t) 2-s windows (already 1-40 Hz filtered)
    extras  : any of {"fz_alpha", "wpli", "imcoh", "pdc"} (add-on candidates)
    X_long  : (n, ch, t4) 4-s windows ending at the same time as X (for PDC)
    Returns (features (n, k), names)."""
    ch = list(ch)
    fz, pz = ch.index("Fz"), ch.index("Pz")
    use = [fz, pz] + [ch.index(c) for c in ("C3", "Cz", "C4")]
    f, Pw = _welch_all(X[:, use], sf)          # identical to per-channel Welch
    th = _band(f, Pw[:, 0], BANDS["theta"])
    al = _band(f, Pw[:, 1], BANDS["alpha"])
    cols, names = [th, al, th - al], list(CORE_NAMES[:3])
    for b in ("mu", "beta"):
        for j in range(3):
            cols.append(_band(f, Pw[:, 2 + j], BANDS[b]))
    names += CORE_NAMES[3:]
    if "fz_alpha" in extras:
        cols.append(_band(f, Pw[:, 0], BANDS["alpha"]))
        names.append("logalpha_Fz")
    for kind, fn in (("wpli", wpli_window), ("imcoh", imcoh_window)):
        if kind in extras:
            for a, b in CONN_PAIRS:
                for bn in ("theta", "alpha"):
                    cols.append(fn(X, sf, ch.index(a), ch.index(b), BANDS[bn]))
                    names.append(f"{kind}_{bn}_{a}-{b}")
    if "pdc" in extras:
        src = X_long if X_long is not None else X
        idx = [ch.index(c) for c in PDC_CHANS]
        pairs = [(PDC_CHANS.index(t), PDC_CHANS.index(s)) for t, s in PDC_PAIRS]
        P, _ = pdc_window(src, sf, idx, pairs,
                          [BANDS["theta"], BANDS["alpha"]], var_order)
        for k in range(P.shape[1]):
            cols.append(P[:, k])
        names += [f"pdc_{bn}_{s}->{t}" for bn in ("theta", "alpha")
                  for t, s in PDC_PAIRS]
    return np.column_stack(cols), names


def generic_bandpower(X, sf, ch, chans, bands=("theta", "alpha", "beta")):
    """Per-channel log band power for the channel ladder / random subsets
    (same feature definition for every subset, so comparisons are fair)."""
    ch = list(ch)
    f, Pw = _welch_all(X[:, [ch.index(c) for c in chans]], sf)
    cols, names = [], []
    for j, c in enumerate(chans):
        for b in bands:
            cols.append(_band(f, Pw[:, j], BANDS[b]))
            names.append(f"log{b}_{c}")
    return np.column_stack(cols), names


class Baseline:
    """Per-subject z-scoring against rest windows (label-free baseline)."""

    def fit(self, F_base):
        self.mu = F_base.mean(axis=0)
        self.sd = F_base.std(axis=0, ddof=1) + 1e-12
        return self

    def __call__(self, F):
        return (F - self.mu) / self.sd


def _block_resample(n, block, rng):
    """Indices of a moving-block bootstrap sample of length ~n."""
    n_blocks = max(1, int(np.ceil(n / block)))
    starts = rng.integers(0, max(1, n - block + 1), n_blocks)
    return np.concatenate([np.arange(s, min(s + block, n)) for s in starts])[:n]


class AttentionScore:
    """0-100 attention score = 100 x P(focused | features).

    Modes
      pretrain(...)            : sLDA weights from other subjects (bootstrap
                                 over subjects -> ensemble of n_boot models)
      calibrate(..., "platt")  : keep pretrained weights, refit only intercept
                                 and slope (Platt) on the subject's calibration
                                 windows (bootstrap over blocks of windows)
      fit_subject(...)         : subject-only sLDA + Platt (no pre-training)
    predict(Z) -> dict(score, lo, hi, uncertain, decision): ensemble mean and
                  10th-90th percentile band; `uncertain` if the band spans 50.
    """

    def __init__(self, n_boot=50, block=4, seed=42, q=(10, 90)):
        self.n_boot, self.block, self.q = n_boot, block, q
        self.rng = np.random.default_rng(seed)
        self.members = []          # list of (lda, platt)

    # -- helpers --------------------------------------------------------------
    @staticmethod
    def _lda():
        from .models import slda
        return slda()

    def _platt(self, d, y):
        if len(np.unique(y)) < 2:
            return None
        return LogisticRegression(C=1.0).fit(d[:, None], y)

    # -- fitting --------------------------------------------------------------
    def pretrain(self, Z, y, groups):
        groups = np.asarray(groups)
        subs = np.unique(groups)
        self.members = []
        for b in range(self.n_boot):
            pick = subs if b == 0 else self.rng.choice(subs, len(subs))
            idx = np.concatenate([np.where(groups == s)[0] for s in pick])
            lda = self._lda().fit(Z[idx], y[idx])
            d = lda.decision_function(Z[idx])
            self.members.append([lda, self._platt(d, y[idx])])
        return self

    def calibrate(self, Zc, yc):
        """Subject-specific Platt on calibration windows (pretrained weights)."""
        n = len(yc)
        for b, m in enumerate(self.members):
            idx = np.arange(n) if b == 0 else _block_resample(n, self.block, self.rng)
            p = self._platt(m[0].decision_function(Zc[idx]), yc[idx])
            if p is not None:
                m[1] = p
        return self

    def fit_subject(self, Zc, yc):
        n = len(yc)
        self.members = []
        for b in range(self.n_boot):
            idx = np.arange(n) if b == 0 else _block_resample(n, self.block, self.rng)
            if len(np.unique(yc[idx])) < 2:
                idx = np.arange(n)
            lda = self._lda().fit(Zc[idx], yc[idx])
            self.members.append([lda, self._platt(lda.decision_function(Zc[idx]),
                                                  yc[idx])])
        return self

    # -- prediction -----------------------------------------------------------
    def _stack(self):
        """Stack the ensemble into arrays: decision = Z @ W.T + b, then
        P = sigmoid(a * d + c) -> one matrix multiply instead of 2 x n_boot
        sklearn calls (same numbers, ~50x faster for single windows)."""
        W = np.vstack([m[0].coef_.ravel() for m in self.members])
        b = np.array([m[0].intercept_[0] for m in self.members])
        a = np.array([m[1].coef_[0, 0] if m[1] is not None else 1.0 for m in self.members])
        c = np.array([m[1].intercept_[0] if m[1] is not None else 0.0 for m in self.members])
        self._fast = (W, b, a, c, id(self.members), [id(m[1]) for m in self.members])

    def predict(self, Z):
        f = getattr(self, "_fast", None)
        if f is None or f[4] != id(self.members) or f[5] != [id(m[1]) for m in self.members]:
            self._stack()
        W, b, a, c = self._fast[:4]
        D = np.asarray(Z) @ W.T + b                    # (n, n_boot)
        P = 100 / (1 + np.exp(-(a * D + c)))
        lo, hi = np.percentile(P, self.q, axis=1)
        return dict(score=P.mean(axis=1), lo=lo, hi=hi,
                    uncertain=(lo < 50) & (hi > 50), decision=D[:, 0])


class MovementDetector:
    """'Is the hand moving?' indicator: log theta/mu/beta power on the motor
    montage, z-scored to the subject's rest, shrinkage LDA posterior."""

    BANDS_USED = ("theta", "mu", "beta")

    def __init__(self, chans):
        self.chans = list(chans)

    def features(self, X, sf, ch):
        return generic_bandpower(X, sf, ch, self.chans, self.BANDS_USED)[0]

    def fit(self, Z, y):
        # equal priors: training has ~2 movement windows per rest window, and
        # an unequal prior shifts the 0.5 threshold towards "moving"
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
        self.lda = LDA(solver="lsqr", shrinkage="auto", priors=[0.5, 0.5]).fit(Z, y)
        return self

    def proba(self, Z):
        # LDA posterior with equal priors = sigmoid(decision); computed
        # directly (avoids sklearn per-call overhead in the 4 Hz loop)
        d = np.asarray(Z) @ self.lda.coef_.ravel() + self.lda.intercept_[0]
        return 1 / (1 + np.exp(-d))
