import numpy as np
import pandas as pd
import pytest

from hydraulics.features import SensorScaler, run_ids, stack


def test_stack_keeps_the_order_of_the_sensors():
    X, sizes = stack({"A": np.zeros((2, 3)), "B": np.ones((2, 1))})
    assert sizes == [3, 1]
    assert X.tolist() == [[0, 0, 0, 1], [0, 0, 0, 1]]


def test_run_ids_start_a_new_run_when_a_condition_changes():
    labels = pd.DataFrame(
        {
            "cooler": [3, 3, 3, 3],
            "valve": [100, 100, 73, 100],
            "pump": [0, 0, 0, 0],
            "accumulator": [130, 130, 130, 130],
            "unstable": [1, 0, 0, 0],
        }
    )
    assert run_ids(labels).tolist() == [1, 1, 2, 3]


def test_every_sensor_gets_the_same_total_variance():
    rng = np.random.default_rng(0)
    X = np.hstack([rng.normal(150, 20, (200, 50)), rng.normal(40, 0.1, (200, 2))]).astype("float32")
    Z = SensorScaler([50, 2]).fit_transform(X)
    assert Z[:, :50].var(axis=0).sum() == pytest.approx(1, abs=1e-3)
    assert Z[:, 50:].var(axis=0).sum() == pytest.approx(1, abs=1e-3)


def test_inverse_transform_restores_the_values():
    X = np.random.default_rng(1).normal(size=(20, 6))
    scaler = SensorScaler([4, 2]).fit(X)
    assert np.allclose(scaler.inverse_transform(scaler.transform(X)), X)


def test_wrong_sizes_are_rejected():
    with pytest.raises(ValueError):
        SensorScaler([2]).fit(np.zeros((3, 5)))
