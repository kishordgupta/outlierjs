from pyod.models.feature_bagging import FeatureBagging
from pyod.models.knn import KNN
from sklearn.metrics import roc_auc_score

from common import dataset, save, scores


def _run(model, X_train, X_test, y_test):
    out = scores(model, X_train, X_test)
    out["test_auc"] = roc_auc_score(y_test, out["test_scores"])
    return out


def generate():
    X_train, X_test, _, y_test = dataset("data")
    save("feature_bagging",
         default=_run(FeatureBagging(random_state=42), X_train, X_test, y_test),
         knn_max=_run(FeatureBagging(base_estimator=KNN(), combination="max",
                                     n_estimators=15, random_state=42),
                      X_train, X_test, y_test),
         bootstrap=_run(FeatureBagging(bootstrap_features=True, max_features=0.8,
                                       random_state=42),
                        X_train, X_test, y_test))
