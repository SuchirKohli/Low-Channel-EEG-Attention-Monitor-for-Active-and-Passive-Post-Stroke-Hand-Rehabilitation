"""Classification pipelines: shrinkage-LDA on interpretable features and
Riemannian tangent-space LDA on covariance matrices, plus Riemannian
re-centering for cross-subject / cross-dataset transfer (Zanini et al., 2018).
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from pyriemann.classification import MDM
from pyriemann.utils.mean import mean_riemann
from pyriemann.utils.base import invsqrtm

from .features import bandpass, welch_logpower


def slda():
    return LDA(solver="lsqr", shrinkage="auto")


class BandpassEpochs(BaseEstimator, TransformerMixin):
    def __init__(self, sfreq=250.0, band=(8.0, 30.0)):
        self.sfreq, self.band = sfreq, band

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return bandpass(X, self.sfreq, self.band)


class LogBandPower(BaseEstimator, TransformerMixin):
    def __init__(self, sfreq=250.0, bands=("theta", "mu", "beta")):
        self.sfreq, self.bands = sfreq, bands

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return welch_logpower(X, self.sfreq, self.bands)[0]


def pipe_bandpower_slda(sfreq, bands=("theta", "mu", "beta")):
    """Interpretable baseline: log band power per channel -> sLDA."""
    return make_pipeline(LogBandPower(sfreq, bands), StandardScaler(), slda())


def pipe_tslda(sfreq, band=(8.0, 30.0), estimator="oas"):
    """Riemannian tangent-space + sLDA (Barachant et al., 2012)."""
    return make_pipeline(BandpassEpochs(sfreq, band), Covariances(estimator),
                         TangentSpace(metric="riemann"), slda())


def pipe_mdm(sfreq, band=(8.0, 30.0)):
    return make_pipeline(BandpassEpochs(sfreq, band), Covariances("oas"),
                         MDM(metric="riemann"))


def pipe_features_slda():
    """For pre-computed feature matrices (ERD%, theta, wPLI ...)."""
    return make_pipeline(StandardScaler(), slda())


# ----------------------------------------------------------------------------
# Riemannian re-centering
# ----------------------------------------------------------------------------
def recenter(covs, ref_covs=None):
    """Whiten covariances by the Riemannian mean of a reference set from the
    same subject (e.g. their resting baseline, or all their unlabeled trials).
    After re-centering every subject's reference sits at the identity, which
    removes much of the between-subject / between-amplifier shift.
    """
    ref = covs if ref_covs is None else ref_covs
    M = mean_riemann(ref)
    W = invsqrtm(M)
    return np.einsum("ij,njk,kl->nil", W, covs, W)


def covariances(X, sfreq, band=(8.0, 30.0), estimator="oas"):
    return Covariances(estimator).fit_transform(bandpass(X, sfreq, band))


def pipe_tangent_slda_on_covs():
    return make_pipeline(TangentSpace(metric="riemann"), slda())
