import numpy as np
from pyod.models.kde import KDE
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from sklearn.neighbors import KernelDensity
from sklearn.neighbors._kd_tree import kernel_norm

from common import dataset, save, scores


def _log_kernel(D, h, kernel):
    with np.errstate(divide="ignore", invalid="ignore"):
        inside = D < h
        if kernel == "gaussian":
            return -0.5 * D * D / (h * h)
        if kernel == "exponential":
            return -D / h
        if kernel == "tophat":
            return np.where(inside, 0.0, -np.inf)
        if kernel == "epanechnikov":
            return np.where(inside, np.log(1 - D * D / (h * h)), -np.inf)
        if kernel == "linear":
            return np.where(inside, np.log(1 - D / h), -np.inf)
        if kernel == "cosine":
            return np.where(inside, np.log(np.cos(0.5 * np.pi * D / h)), -np.inf)
    raise ValueError(kernel)


def _exact(X, Q, h, kernel, dist):
    """Brute-force log-density (what KernelDensity computes up to rounding)."""
    D = dist(Q, X)
    lk = logsumexp(_log_kernel(D, h, kernel), axis=1)
    return lk + kernel_norm(h, X.shape[1], kernel, return_log=True) - np.log(X.shape[0])


def _inf_to_str(v):
    """JSON has no Infinity: encode +/-inf as the strings 'Infinity' / '-Infinity'."""
    v = np.asarray(v, dtype=float)
    return [x if np.isfinite(x) else ("Infinity" if x > 0 else "-Infinity") for x in v.tolist()]


def _case(X_train, X_test, kernel="gaussian", bandwidth=1.0, metric="euclidean",
          metric_params=None, dist=None):
    kde = KernelDensity(bandwidth=bandwidth, kernel=kernel, metric=metric,
                        metric_params=metric_params).fit(X_train)
    h = kde.bandwidth_
    dist = dist or (lambda A, B: cdist(A, B, metric, **(metric_params or {})))
    return dict(
        sklearn_train=_inf_to_str(-kde.score_samples(X_train)),
        sklearn_test=_inf_to_str(-kde.score_samples(X_test)),
        exact_train=_inf_to_str(-_exact(X_train, X_train, h, kernel, dist)),
        exact_test=_inf_to_str(-_exact(X_train, X_test, h, kernel, dist)),
    )


def generate():
    X_train, X_test, _, _ = dataset("data")
    out = {"pyod": {}, "kernels": {}, "metrics": {}}
    out["pyod"]["default"] = scores(KDE(), X_train, X_test)
    out["pyod"]["bw0.5"] = scores(KDE(bandwidth=0.5, contamination=0.2), X_train, X_test)
    out["pyod"]["manhattan"] = scores(KDE(metric="manhattan"), X_train, X_test)
    out["pyod"]["minkowski_p3"] = scores(
        KDE(metric="minkowski", metric_params={"p": 3}), X_train, X_test)
    Xs, Xst, _, _ = dataset("data_small")
    out["pyod"]["small_scott"] = scores(KDE(bandwidth="scott"), Xs, Xst)
    out["pyod"]["small_silverman"] = scores(KDE(bandwidth="silverman"), Xs, Xst)
    X1, X1t, _, _ = dataset("data_1d")
    out["pyod"]["1d"] = scores(KDE(bandwidth=0.3), X1, X1t)

    for kernel in ("gaussian", "tophat", "epanechnikov", "exponential", "linear", "cosine"):
        for bw in (1.0, 2.5):
            out["kernels"][f"{kernel}_{bw}"] = _case(X_train, X_test, kernel, bw)

    V = np.var(X_train, axis=0) * 1.7
    C = np.cov(X_train.T) + 0.1 * np.eye(5)
    rng = np.random.RandomState(0)
    w = rng.uniform(0.5, 2.0, 5)
    out["params"] = {"V": V, "C": C, "VI": np.linalg.inv(C), "w": w}
    cases = {
        "chebyshev": dict(metric="chebyshev"),
        "seuclidean": dict(metric="seuclidean", metric_params={"V": V}),
        "mahalanobis_VI": dict(metric="mahalanobis", metric_params={"VI": np.linalg.inv(C)}),
        "canberra": dict(metric="canberra", bandwidth=0.5),
        # scikit-learn's Bray-Curtis divides by sum(|x| + |y|) (scipy: sum(|x + y|))
        "braycurtis": dict(metric="braycurtis", bandwidth=0.2, dist=lambda A, B: (
            np.abs(A[:, None, :] - B[None, :, :]).sum(-1)
            / (np.abs(A[:, None, :]) + np.abs(B[None, :, :])).sum(-1))),
        "minkowski_p1.5_w": dict(metric="minkowski", metric_params={"p": 1.5, "w": w},
                                 dist=lambda A, B: cdist(A, B, "minkowski", p=1.5, w=w)),
        "hamming": dict(metric="hamming", bandwidth=0.5),
    }
    for name, kw in cases.items():
        out["metrics"][name] = _case(X_train, X_test, kernel="gaussian", **kw)
    # haversine on 2-D (latitude, longitude) in radians
    H = X_train[:, :2] / 10.0
    Ht = X_test[:, :2] / 10.0
    out["haversine_X_train"] = H
    out["haversine_X_test"] = Ht
    out["metrics"]["haversine"] = _case(
        H, Ht, kernel="epanechnikov", bandwidth=0.3, metric="haversine",
        dist=lambda A, B: _haversine(A, B))
    save("kde", **out)


def _haversine(A, B):
    s0 = np.sin(0.5 * (A[:, None, 0] - B[None, :, 0]))
    s1 = np.sin(0.5 * (A[:, None, 1] - B[None, :, 1]))
    return 2 * np.arcsin(np.sqrt(s0 * s0 + np.cos(A[:, None, 0]) * np.cos(B[None, :, 0]) * s1 * s1))
