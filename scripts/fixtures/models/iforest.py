import numpy as np
from pyod.models.iforest import IForest
from sklearn.metrics import roc_auc_score

from common import dataset, save, scores


def _run(X_train, X_test, y_test, **kw):
    model = IForest(random_state=42, **kw)
    out = scores(model, X_train, X_test)
    out["test_auc"] = roc_auc_score(y_test, out["test_scores"])
    # mean test AUC over 10 seeds, a stable reference for our own random stream
    out["test_auc_mean"] = float(np.mean([roc_auc_score(y_test, IForest(random_state=s, **kw).fit(X_train).decision_function(X_test)) for s in range(10)]))
    out["offset"] = model.offset_
    out["max_samples"] = model.max_samples_
    out["feature_importances"] = model.feature_importances_
    return out


def generate():
    X_train, X_test, _, y_test = dataset("data")
    Xs_train, Xs_test, _, ys_test = dataset("data_small")
    save(
        "iforest",
        default=_run(X_train, X_test, y_test),
        small=_run(Xs_train, Xs_test, ys_test),
        max_samples_half=_run(X_train, X_test, y_test, max_samples=0.5, n_estimators=150),
        max_samples_64=_run(X_train, X_test, y_test, max_samples=64),
        max_features=_run(X_train, X_test, y_test, max_features=0.6),
        bootstrap=_run(X_train, X_test, y_test, bootstrap=True, contamination=0.2),
    )
