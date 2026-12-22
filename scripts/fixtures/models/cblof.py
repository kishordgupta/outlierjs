import numpy as np
from pyod.models.cblof import CBLOF
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score

from common import dataset, save, scores


def _run(X_train, X_test, y_test, **kw):
    model = CBLOF(**kw)
    out = scores(model, X_train, X_test)
    est = model.clustering_estimator_
    out["labels"] = est.labels_
    out["centers"] = est.cluster_centers_
    out["test_labels"] = est.predict(X_test)
    out["test_auc"] = roc_auc_score(y_test, out["test_scores"])
    out["small"] = model.small_cluster_labels_
    out["large"] = model.large_cluster_labels_
    return out


def _kmeans(X, init, **kw):
    km = KMeans(n_clusters=len(init), init=np.asarray(init), n_init=1, **kw).fit(X)
    return dict(init=init, labels=km.labels_, centers=km.cluster_centers_,
                inertia=km.inertia_, n_iter=km.n_iter_)


def generate():
    X_train, X_test, _, y_test = dataset("data")
    Xs_train, Xs_test, _, ys_test = dataset("data_small")
    rng = np.random.RandomState(3)
    out = dict(
        default=_run(X_train, X_test, y_test, random_state=0),
        weights=_run(X_train, X_test, y_test, random_state=1, use_weights=True),
        alpha_beta=_run(X_train, X_test, y_test, random_state=2, n_clusters=6,
                        alpha=0.8, beta=3),
        small=_run(Xs_train, Xs_test, ys_test, random_state=0, n_clusters=4),
    )
    # KMeans with fixed initial centres (deterministic), for src/utils/kmeans.ts
    out["kmeans"] = dict(
        k8=_kmeans(X_train, X_train[rng.choice(200, 8, replace=False)]),
        k3=_kmeans(X_train, X_train[[0, 1, 2]]),
        k5_tol0=_kmeans(X_train, X_train[rng.choice(200, 5, replace=False)], tol=0),
        k4_iter2=_kmeans(Xs_train, Xs_train[[0, 1, 2, 3]], max_iter=2),
    )
    out["kmeans_pp_inertia"] = {
        str(k): [KMeans(n_clusters=k, random_state=s).fit(X_train).inertia_ for s in range(10)]
        for k in [3, 8]
    }
    save("cblof", **out)
