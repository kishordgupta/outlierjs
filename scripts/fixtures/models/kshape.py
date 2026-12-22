"""Fixtures for KShape (src/timeseries/kshape.ts).

PyOD's only randomness is the initial-centroid draw (and re-seeding of empty
clusters). The draws are logged so the JS test can replay them and compare
scores exactly; the ROC AUC is recorded for the seeded comparison.
"""
import numpy as np
from pyod.models.ts_kshape import KShape
from sklearn.metrics import roc_auc_score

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


class _LoggingRandomState(np.random.RandomState):
    """Records every top-level choice / randint draw so JS can replay them."""
    log = None
    _depth = 0

    def choice(self, *args, **kwargs):
        _LoggingRandomState._depth += 1
        try:
            r = super().choice(*args, **kwargs)
        finally:
            _LoggingRandomState._depth -= 1
        if _LoggingRandomState._depth == 0:
            self.log.append(["choice", np.asarray(r).tolist()])
        return r

    def randint(self, *args, **kwargs):
        _LoggingRandomState._depth += 1
        try:
            r = super().randint(*args, **kwargs)
        finally:
            _LoggingRandomState._depth -= 1
        if _LoggingRandomState._depth == 0:
            self.log.append(["randint", int(r)])
        return r


def run(model, train, test):
    """Fit with a logging RandomState; return scores and the replayable draws."""
    log = []
    _LoggingRandomState.log = log
    orig = np.random.RandomState
    np.random.RandomState = _LoggingRandomState
    try:
        model.fit(train)
    finally:
        np.random.RandomState = orig
    return dict(train_scores=model.decision_scores_,
                test_scores=model.decision_function(test),
                threshold=model.threshold_, train_labels=model.labels_,
                centroids=[np.asarray(c) for c in model.centroids_], draws=log)


def generate():
    s = series()
    out = dict(series=s)
    out["w20"] = run(KShape(window_size=20), s["uni_train"], s["uni_test"])
    out["default"] = run(KShape(), s["uni_train"], s["uni_test"])
    out["k5_iter3"] = run(KShape(n_clusters=5, window_size=16, max_iter=3, contamination=0.05),
                          s["uni_train"], s["uni_test"])
    out["multi_max"] = run(KShape(window_size=20, n_clusters=2), s["multi_train"], s["multi_test"])
    out["multi_mean"] = run(KShape(window_size=12, channel_aggregation="mean", random_state=7),
                            s["multi_train"], s["multi_test"])
    for k in ["w20", "default", "multi_max"]:
        y = s["y_uni_test"] if not k.startswith("multi") else s["y_multi_test"]
        out[k]["test_auc"] = roc_auc_score(y, out[k]["test_scores"])
    save("kshape", **out)
