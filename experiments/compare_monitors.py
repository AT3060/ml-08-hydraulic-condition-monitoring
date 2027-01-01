"""Experiment for issue #11: why does the monitor miss pump and accumulator faults?

Two ideas are compared on 10 random splits of the normal runs:
- keep more variance in the PCA (95 %, 99 %, 99.9 %)
- use one monitor for all cycles, or one monitor per cooler condition

Run from the project folder: python experiments/compare_monitors.py
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from hydraulics.data import download, load
from hydraulics.features import SensorScaler, run_ids, stack

NORMAL = {"cooler": 100, "valve": 100, "pump": 0, "accumulator": 130}
VARIANCES = [0.95, 0.99, 0.999]
SPLITS = 10
FALSE_ALARM_RATE = 0.05


def split_runs(rows, runs, seed):
    """Split normal cycles by run: half to fit, a quarter for the limits, a quarter to test."""
    fit, rest = next(GroupShuffleSplit(1, test_size=0.5, random_state=seed).split(rows, groups=runs[rows]))
    rest = rows[rest]
    limit, test = next(GroupShuffleSplit(1, test_size=0.5, random_state=seed).split(rest, groups=runs[rest]))
    return rows[fit], rest[limit], rest[test]


def alarm_levels(X, sizes, fit, limit, others):
    """Fit one PCA and return the alarm level (above 1 = alarm) of other cycles for every variance."""
    scaler = SensorScaler(sizes).fit(X[fit])
    pca = PCA(svd_solver="full").fit(scaler.transform(X[fit]))
    share = np.cumsum(pca.explained_variance_ratio_)

    def scores(rows, k):
        centered = scaler.transform(X[rows]) - pca.mean_
        Z = (centered @ pca.components_[:k].T).astype("float64")
        spe = (centered.astype("float64") ** 2).sum(axis=1) - (Z**2).sum(axis=1)
        return np.c_[spe, (Z**2 / pca.explained_variance_[:k]).sum(axis=1)]

    levels = {}
    for variance in VARIANCES:
        k = int(np.searchsorted(share, variance) + 1)
        limits = np.quantile(scores(limit, k), 1 - FALSE_ALARM_RATE / 2, axis=0)
        levels[variance] = (scores(others, k) / limits).max(axis=1)
    return levels


def main():
    signals, labels = load(download())
    runs = run_ids(labels)
    stable = (labels["unstable"] == 0).to_numpy()
    X, sizes = stack(signals)
    X, labels, runs = X[stable], labels[stable].reset_index(drop=True), runs[stable]
    cooler = labels["cooler"].to_numpy()

    rows = []
    start = time.perf_counter()
    for component, best in NORMAL.items():
        is_normal = (labels[component] == best).to_numpy()
        settings = {"one monitor": [np.ones(len(X), dtype=bool)]}
        if component != "cooler":
            settings["one per cooler condition"] = [cooler == value for value in np.unique(cooler)]
        for setting, parts in settings.items():
            for seed in range(SPLITS):
                collected = {variance: [] for variance in VARIANCES}
                truth = []
                for part in parts:
                    fit, limit, test = split_runs(np.flatnonzero(part & is_normal), runs, seed)
                    faulty = np.flatnonzero(part & ~is_normal)
                    truth.append(np.r_[np.zeros(len(test)), np.ones(len(faulty))])
                    for variance, level in alarm_levels(X, sizes, fit, limit, np.r_[test, faulty]).items():
                        collected[variance].append(level)
                y = np.concatenate(truth)
                for variance in VARIANCES:
                    level = np.concatenate(collected[variance])
                    rows.append(
                        {
                            "component": component,
                            "setting": setting,
                            "variance": variance,
                            "split": seed,
                            "roc_auc": roc_auc_score(y, level),
                            "false_alarms": (level[y == 0] > 1).mean(),
                            "faults_found": (level[y == 1] > 1).mean(),
                        }
                    )
            print(f"{component}, {setting}: done after {time.perf_counter() - start:.0f} s", flush=True)

    table = pd.DataFrame(rows)
    path = Path(__file__).with_name("monitor_comparison.csv")
    table.round(4).to_csv(path, index=False)
    keys = ["component", "setting", "variance"]
    summary = table.groupby(keys, sort=False)[["roc_auc", "false_alarms", "faults_found"]].mean()
    summary.insert(1, "auc_std", table.groupby(keys, sort=False)["roc_auc"].std())
    print(summary.round(3).to_string())
    print("saved:", path)


if __name__ == "__main__":
    main()
