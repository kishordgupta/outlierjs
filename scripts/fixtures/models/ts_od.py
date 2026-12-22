"""Fixtures for TimeSeriesOD (src/timeseries/ts-od.ts).

The inner detectors are MAD and a tiny distance-to-mean detector that the JS
test re-implements, so the fixture does not depend on other ports.
"""
import numpy as np
from pyod.models.base import BaseDetector
from pyod.models.mad import MAD
from pyod.models.ts_od import TimeSeriesOD
from sklearn.utils import check_array

from common import save


class MeanDist(BaseDetector):
    """Euclidean distance to the training mean."""

    def __init__(self, contamination=0.1):
        super().__init__(contamination=contamination)

    def fit(self, X, y=None):
        X = check_array(X)
        self.mean_ = X.mean(axis=0)
        self.decision_scores_ = self.decision_function(X)
        self._process_decision_scores()
        return self

    def decision_function(self, X):
        X = check_array(X)
        return np.sqrt(((X - self.mean_) ** 2).sum(axis=1))


def make_series(n, n_channels, seed):
    """Seeded sine mixture + noise with spikes, a level shift and a flat segment."""
    rng = np.random.RandomState(seed)
    t = np.arange(n)
    X = np.empty((n, n_channels))
    y = np.zeros(n, dtype=int)
    for c in range(n_channels):
        X[:, c] = (np.sin(2 * np.pi * t / (25 + 7 * c) + c)
                   + 0.5 * np.sin(2 * np.pi * t / (60 + 11 * c))
                   + 0.1 * rng.randn(n)) * (1 + c)
    s1, s2 = int(0.27 * n), int(0.67 * n)
    X[s1, 0] += 4.0
    X[s2, -1] -= 3.5
    l0, l1 = int(0.45 * n), int(0.5 * n)
    X[l0:l1, 0] += 2.0
    f0, f1 = int(0.8 * n), int(0.85 * n)
    X[f0:f1, n_channels // 2] = X[f0, n_channels // 2]
    for a, b in [(s1, s1 + 1), (s2, s2 + 1), (l0, l1), (f0, f1)]:
        y[a:b] = 1
    return X, y


def series():
    uni_train, y_uni_train = make_series(300, 1, 0)
    uni_test, y_uni_test = make_series(199, 1, 1)
    multi_train, y_multi_train = make_series(300, 3, 2)
    multi_test, y_multi_test = make_series(199, 3, 3)
    return dict(uni_train=uni_train[:, 0], uni_test=uni_test[:, 0],
                y_uni_train=y_uni_train, y_uni_test=y_uni_test,
                multi_train=multi_train, multi_test=multi_test,
                y_multi_train=y_multi_train, y_multi_test=y_multi_test)


def run(model, train, test):
    model.fit(train)
    return dict(train_scores=model.decision_scores_,
                test_scores=model.decision_function(test),
                threshold=model.threshold_, train_labels=model.labels_)


def generate():
    s = series()
    out = dict(series=s)
    out["default"] = run(TimeSeriesOD(detector=MeanDist()), s["uni_train"], s["uni_test"])
    out["w10_step3_mean"] = run(TimeSeriesOD(detector=MeanDist(), window_size=10, step=3,
                                             score_aggregation="mean", contamination=0.05),
                                s["uni_train"], s["uni_test"])
    out["w7_step4_max"] = run(TimeSeriesOD(detector=MeanDist(), window_size=7, step=4),
                              s["uni_train"], s["uni_test"])
    out["multi"] = run(TimeSeriesOD(detector=MeanDist(), window_size=12, step=2),
                       s["multi_train"], s["multi_test"])
    out["mad_w1"] = run(TimeSeriesOD(detector=MAD(), window_size=1), s["uni_train"],
                        s["uni_test"])
    save("ts_od", **out)
