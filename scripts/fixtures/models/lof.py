from pyod.models.lof import LOF

from common import dataset, save, scores


def generate():
    X_train, X_test, _, _ = dataset("data")
    Xs_train, Xs_test, _, _ = dataset("data_small")
    save("lof",
         default=scores(LOF(), X_train, X_test),
         k5=scores(LOF(n_neighbors=5), X_train, X_test),
         manhattan_k10=scores(LOF(n_neighbors=10, metric="manhattan"), X_train, X_test),
         p1_5=scores(LOF(n_neighbors=15, p=1.5), X_train, X_test),
         small_k100=scores(LOF(n_neighbors=100), Xs_train, Xs_test))
