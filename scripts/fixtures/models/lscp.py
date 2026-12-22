from pyod.models.knn import KNN
from pyod.models.lof import LOF
from pyod.models.lscp import LSCP
from sklearn.metrics import roc_auc_score

from common import dataset, save, scores


def _run(model, X_train, X_test, y_test):
    out = scores(model, X_train, X_test)
    out["test_auc"] = roc_auc_score(y_test, out["test_scores"])
    return out


def generate():
    X_train, X_test, _, y_test = dataset("data")
    save("lscp",
         lof=_run(LSCP([LOF(n_neighbors=k) for k in (5, 10, 15, 20, 30, 40)],
                       random_state=42), X_train, X_test, y_test),
         mixed=_run(LSCP([LOF(n_neighbors=15), KNN(n_neighbors=10),
                          KNN(n_neighbors=20, method="mean")],
                         local_region_size=50, local_max_features=0.8,
                         random_state=42), X_train, X_test, y_test),
         # local_max_features == local_min_features: all features, no randomness
         all_features=_run(LSCP([LOF(n_neighbors=k) for k in (5, 10, 15, 20, 30, 40)]
                                + [KNN(n_neighbors=k) for k in (5, 15)],
                                local_max_features=0.5, n_bins=4),
                           X_train, X_test, y_test))
