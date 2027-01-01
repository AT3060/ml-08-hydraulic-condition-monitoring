import numpy as np
import pytest

from hydraulics.monitor import PCAMonitor


@pytest.fixture
def normal():
    """600 cycles with 30 values that really depend on only 2 hidden numbers."""
    rng = np.random.default_rng(0)
    pattern = rng.normal(size=(2, 30))
    return rng.normal(size=(600, 2)) @ pattern + rng.normal(0, 0.05, (600, 30)), pattern


def test_finds_the_two_hidden_dimensions(normal):
    X, _ = normal
    assert PCAMonitor(n_components=0.95).fit(X).pca_.n_components_ == 2


def test_false_alarm_rate_is_kept_on_new_normal_cycles(normal):
    X, _ = normal
    monitor = PCAMonitor(n_components=2, false_alarm_rate=0.05).fit(X[:200]).calibrate(X[200:400])
    assert monitor.predict(X[400:]).mean() < 0.12


def test_spe_detects_a_new_pattern(normal):
    X, _ = normal
    monitor = PCAMonitor(n_components=2).fit(X[:300]).calibrate(X[300:500])
    broken = X[500:].copy()
    broken[:, 5] += 3  # one sensor value drifts away
    assert monitor.predict(broken).mean() > 0.95


def test_t2_detects_an_extreme_but_known_pattern(normal):
    X, pattern = normal
    monitor = PCAMonitor(n_components=2).fit(X[:300]).calibrate(X[300:500])
    spe, t2 = monitor.scores(10 * pattern[:1])
    assert t2[0] > monitor.t2_limit_
    assert spe[0] < monitor.spe_limit_


def test_predict_without_calibrate_gives_a_clear_error(normal):
    X, _ = normal
    with pytest.raises(RuntimeError, match="calibrate"):
        PCAMonitor(n_components=2).fit(X).predict(X)
