from pyod.models.cof import COF

from common import dataset, save, scores


def generate():
    X_train, X_test, _, _ = dataset("data")
    Xs_train, Xs_test, _, _ = dataset("data_small")
    save("cof",
         default=scores(COF(), X_train, X_test),
         memory=scores(COF(method="memory"), X_train, X_test),
         k5=scores(COF(n_neighbors=5), X_train, X_test),
         small_k100=scores(COF(n_neighbors=100), Xs_train, Xs_train))
