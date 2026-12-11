"""Cross-validation schemes, channel-reduction Pareto analysis, permutation
tests and the EMG-only null model."""
from __future__ import annotations

import itertools
import numpy as np
from sklearn.model_selection import (StratifiedKFold, StratifiedGroupKFold,
                                     cross_val_score, permutation_test_score)
from sklearn.base import clone

from .config import RANDOM_STATE


def cv_score(pipe, X, y, groups=None, n_splits=5, scoring="balanced_accuracy"):
    """Within-subject CV. If `groups` (e.g. block ids) is given, whole blocks
    are held out together, so temporally adjacent trials never straddle the
    train/test split (avoids inflated accuracy from slow drifts)."""
    if groups is not None:
        n_splits = min(n_splits, len(np.unique(groups)))
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                  random_state=RANDOM_STATE)
        s = cross_val_score(pipe, X, y, cv=cv, groups=groups, scoring=scoring)
    else:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True,
                             random_state=RANDOM_STATE)
        s = cross_val_score(pipe, X, y, cv=cv, scoring=scoring)
    return float(np.mean(s))


def perm_test(pipe, X, y, groups=None, n_perm=200, n_splits=5,
              scoring="balanced_accuracy"):
    if groups is not None:
        cv = StratifiedGroupKFold(n_splits=min(n_splits, len(np.unique(groups))),
                                  shuffle=True, random_state=RANDOM_STATE)
    else:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True,
                             random_state=RANDOM_STATE)
    score, _, p = permutation_test_score(pipe, X, y, cv=cv, groups=groups,
                                         n_permutations=n_perm,
                                         scoring=scoring,
                                         random_state=RANDOM_STATE, n_jobs=1)
    return score, p


def loso_scores(pipe, X_by_subj, y_by_subj, scoring_fn):
    """Leave-one-subject-out. X_by_subj / y_by_subj: lists per subject."""
    out = []
    for k in range(len(X_by_subj)):
        Xtr = np.concatenate([x for i, x in enumerate(X_by_subj) if i != k])
        ytr = np.concatenate([y for i, y in enumerate(y_by_subj) if i != k])
        m = clone(pipe).fit(Xtr, ytr)
        out.append(scoring_fn(y_by_subj[k], m.predict(X_by_subj[k])))
    return np.array(out)


def random_channel_subsets(all_chans, k, n, rng=None, must_include=()):
    rng = np.random.default_rng(RANDOM_STATE if rng is None else rng)
    pool = [c for c in all_chans if c not in must_include]
    subsets = set()
    max_comb = _ncomb(len(pool), k - len(must_include))
    target = min(n, max_comb)
    while len(subsets) < target:
        s = tuple(sorted(rng.choice(pool, k - len(must_include),
                                    replace=False).tolist()))
        subsets.add(tuple(must_include) + s)
    return [list(s) for s in subsets]


def _ncomb(n, k):
    from math import comb
    return comb(n, k) if 0 <= k <= n else 0


def wilcoxon_paired(a, b):
    from scipy.stats import wilcoxon
    a, b = np.asarray(a), np.asarray(b)
    m = ~(np.isnan(a) | np.isnan(b))
    if m.sum() < 3:
        return np.nan, np.nan
    r = wilcoxon(a[m], b[m])
    return float(r.statistic), float(r.pvalue)


# ----------------------------------------------------------------------------
# Final-model metrics
# ----------------------------------------------------------------------------
def auc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan


def block_bootstrap_auc_ci(y, s, block=3, n_boot=1000, seed=RANDOM_STATE):
    """95% CI of AUC resampling contiguous blocks of windows within each class
    (windows close in time are correlated)."""
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    out = []
    for _ in range(n_boot):
        def rs(ix):
            nb = max(1, int(np.ceil(len(ix) / block)))
            st = rng.integers(0, max(1, len(ix) - block + 1), nb)
            return np.concatenate([ix[a:a + block] for a in st])
        j = np.r_[rs(i1), rs(i0)]
        out.append(auc(y[j], s[j]))
    return tuple(np.nanpercentile(out, [2.5, 97.5]))


def sign_flip_test(values, null=0.5, n_perm=10000, seed=RANDOM_STATE):
    """Group-level randomisation test of mean(values - null) > 0 by flipping
    the sign of each subject's deviation (assumes a symmetric null). One-sided
    p-value."""
    rng = np.random.default_rng(seed)
    d = np.asarray(values, float) - null
    d = d[~np.isnan(d)]
    obs = d.mean()
    flips = rng.choice([-1, 1], size=(n_perm, len(d)))
    null_d = (flips * d).mean(axis=1)
    return float(obs), float((np.sum(null_d >= obs) + 1) / (n_perm + 1))


def calibration_metrics(y, p, n_bins=10):
    """Expected calibration error, Brier score and reliability table for
    probabilities p in [0, 1] of class 1."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    bins = np.linspace(0, 1, n_bins + 1)
    k = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    rows, ece = [], 0.0
    for b in range(n_bins):
        m = k == b
        if m.any():
            conf, acc = p[m].mean(), y[m].mean()
            ece += m.mean() * abs(acc - conf)
            rows.append((b, bins[b], bins[b + 1], int(m.sum()), conf, acc))
    brier = float(np.mean((p - y) ** 2))
    return float(ece), brier, rows


def holm(pvals):
    from statsmodels.stats.multitest import multipletests
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    m = ~np.isnan(p)
    if m.any():
        out[m] = multipletests(p[m], method="holm")[1]
    return out
