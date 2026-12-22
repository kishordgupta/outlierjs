from pyod.models.abod import ABOD

from common import dataset, save, scores


def generate():
    X_train, X_test, _, _ = dataset("data")
    Xs_train, Xs_test, _, _ = dataset("data_small")
    save("abod",
         default=scores(ABOD(), X_train, X_test),
         k10=scores(ABOD(n_neighbors=10), X_train, X_test),
         manhattan=scores(ABOD(metric="manhattan"), X_train, X_test),
         method_default=scores(ABOD(method="default"), Xs_train, Xs_test),
         small_k100=scores(ABOD(n_neighbors=100), Xs_train, Xs_test))
