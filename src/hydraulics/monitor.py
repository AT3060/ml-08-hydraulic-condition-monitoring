"""Detect faults with PCA: a machine cycle that PCA cannot rebuild well is unusual."""

import numpy as np
from sklearn.decomposition import PCA


class PCAMonitor:
    """Learn normal cycles only, then raise an alarm for cycles that look different.

    Two classic numbers from process monitoring are used:
    - SPE: squared reconstruction error, "this pattern is new"
    - T2:  distance from the center inside the PCA space, "known pattern, but extreme"

    Keep almost all of the variance (default 99.9 %). Normal variation that PCA leaves out ends up
    in the SPE and hides small faults (see experiments/compare_monitors.py).
    """

    def __init__(self, n_components=0.999, false_alarm_rate=0.01):
        self.n_components = n_components
        self.false_alarm_rate = false_alarm_rate

    def fit(self, X_normal):
        self.pca_ = PCA(n_components=self.n_components, svd_solver="full").fit(X_normal)
        return self

    def scores(self, X):
        """Return (SPE, T2) for every cycle."""
        Z = self.pca_.transform(X)
        spe = ((X - self.pca_.inverse_transform(Z)) ** 2).sum(axis=1)
        t2 = (Z**2 / self.pca_.explained_variance_).sum(axis=1)
        return spe, t2

    def calibrate(self, X_normal):
        """Set both limits with normal cycles that were NOT used in fit.

        Each limit gets half of the allowed false alarms.
        """
        quantile = 1 - self.false_alarm_rate / 2
        spe, t2 = self.scores(X_normal)
        self.spe_limit_ = np.quantile(spe, quantile)
        self.t2_limit_ = np.quantile(t2, quantile)
        return self

    def predict(self, X):
        """Return True for every cycle with an alarm."""
        if not hasattr(self, "spe_limit_"):
            raise RuntimeError("Call calibrate() before predict().")
        spe, t2 = self.scores(X)
        return (spe > self.spe_limit_) | (t2 > self.t2_limit_)
