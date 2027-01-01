"""Build one large table from all sensors, scale it fairly and find the experiment runs."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


def stack(signals):
    """Put all sensors side by side. Return the table and the number of columns per sensor."""
    sizes = [values.shape[1] for values in signals.values()]
    return np.hstack(list(signals.values())).astype("float32"), sizes


def run_ids(labels):
    """Give neighbouring cycles with identical conditions the same number.

    The machine repeated each setting several times in a row. These cycles are almost copies of each
    other, so a whole run must be either in the training set or in the test set.
    """
    columns = ["cooler", "valve", "pump", "accumulator"]
    changed = (labels[columns] != labels[columns].shift()).any(axis=1)
    return changed.cumsum().to_numpy()


class SensorScaler(TransformerMixin, BaseEstimator):
    """Center every column and give every sensor the same total variance (1).

    A pressure sensor has 6000 values per cycle, a temperature sensor only 60. With a normal
    StandardScaler, the pressure sensors would count 100 times more in the PCA.
    """

    def __init__(self, sizes):
        self.sizes = sizes

    def fit(self, X, y=None):
        X = np.asarray(X)
        if sum(self.sizes) != X.shape[1]:
            raise ValueError("sizes does not match the number of columns")
        self.mean_ = X.mean(axis=0)
        total = X.var(axis=0, dtype="float64")
        blocks = np.repeat(np.arange(len(self.sizes)), self.sizes)
        per_sensor = np.bincount(blocks, weights=total)
        per_sensor[per_sensor == 0] = 1  # a constant sensor stays 0 after centering
        self.scale_ = np.sqrt(per_sensor)[blocks].astype("float32")
        return self

    def transform(self, X):
        return (np.asarray(X) - self.mean_) / self.scale_

    def inverse_transform(self, X):
        return np.asarray(X) * self.scale_ + self.mean_
