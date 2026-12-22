import numpy as np
from pyod.models.inne import INNE
from sklearn.metrics import roc_auc_score

from common import dataset, save, scores


def _run(X_train, X_test, y_test, **kw):
    out = scores(INNE(random_state=42, **kw), X_train, X_test)
    out["test_auc"] = roc_auc_score(y_test, out["test_scores"])
    # mean test AUC over 10 seeds, a stable reference for our own random stream
    out["test_auc_mean"] = float(np.mean([roc_auc_score(y_test, INNE(random_state=s, **kw).fit(X_train).decision_function(X_test)) for s in range(10)]))
    return out


def generate():
    X_train, X_test, _, y_test = dataset("data")
    Xs_train, Xs_test, _, ys_test = dataset("data_small")
    save(
        "inne",
        default=_run(X_train, X_test, y_test),
        small=_run(Xs_train, Xs_test, ys_test),
        max_samples_16=_run(X_train, X_test, y_test, max_samples=16, n_estimators=100),
        max_samples_frac=_run(X_train, X_test, y_test, max_samples=0.1, contamination=0.2),
    )
