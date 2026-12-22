from pyod.models.knn import KNN

from common import dataset, save, scores


def generate():
    X_train, X_test, _, _ = dataset("data")
    save("knn",
         default=scores(KNN(), X_train, X_test),
         mean_k10=scores(KNN(n_neighbors=10, method="mean"), X_train, X_test),
         median_k6=scores(KNN(n_neighbors=6, method="median"), X_train, X_test),
         median_k7=scores(KNN(n_neighbors=7, method="median"), X_train, X_test),
         manhattan=scores(KNN(metric="manhattan", contamination=0.2), X_train, X_test),
         minkowski_p3=scores(KNN(p=3), X_train, X_test),
         chebyshev=scores(KNN(metric="chebyshev", method="mean"), X_train, X_test))
