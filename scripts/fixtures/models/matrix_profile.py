"""Fixtures for MatrixProfile (src/timeseries/matrix-profile.ts). Transductive: train scores only."""
import numpy as np
from pyod.models.ts_matrix_profile import MatrixProfile

from common import save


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


def run(model, train):
    model.fit(train)
    return dict(train_scores=model.decision_scores_, threshold=model.threshold_,
                train_labels=model.labels_)


def generate():
    s = series()
    const = s["multi_train"].copy()
    const[:, 1] = 2.5  # exactly constant channel: skipped
    s["multi_const"] = const
    out = dict(series=s)
    out["default"] = run(MatrixProfile(), s["uni_train"])
    out["w20"] = run(MatrixProfile(window_size=20), s["uni_train"])
    out["w7_mean"] = run(MatrixProfile(window_size=7, channel_aggregation="mean",
                                       contamination=0.05), s["uni_test"])
    out["w3"] = run(MatrixProfile(window_size=3), s["uni_test"])
    out["multi_max"] = run(MatrixProfile(window_size=20), s["multi_train"])
    out["multi_mean"] = run(MatrixProfile(window_size=15, channel_aggregation="mean"),
                            s["multi_train"])
    out["multi_const"] = run(MatrixProfile(window_size=20), const)
    save("matrix_profile", **out)
