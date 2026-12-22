import numpy as np
from pyod.models.sampling import Sampling
from sklearn.metrics import roc_auc_score

from common import dataset, save, scores


def _run(X_train, X_test, y_test, **kw):
    out = scores(Sampling(random_state=42, **kw), X_train, X_test)
    out["test_auc"] = roc_auc_score(y_test, out["test_scores"])
    # mean test AUC over 10 seeds, a stable reference for our own random stream
    out["test_auc_mean"] = float(np.mean([roc_auc_score(y_test, Sampling(random_state=s, **kw).fit(X_train).decision_function(X_test)) for s in range(10)]))
    return out


def generate():
    X_train, X_test, _, y_test = dataset("data")
    Xs_train, Xs_test, _, ys_test = dataset("data_small")
    save(
        "sampling",
        default=_run(X_train, X_test, y_test),
        small=_run(Xs_train, Xs_test, ys_test, subset_size=10),
        frac=_run(X_train, X_test, y_test, subset_size=0.25),
        manhattan=_run(X_train, X_test, y_test, metric="manhattan"),
        minkowski_p3=_run(X_train, X_test, y_test, metric_params={"p": 3}),
    )
