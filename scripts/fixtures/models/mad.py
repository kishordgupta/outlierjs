from pyod.models.mad import MAD

from common import dataset, save, scores


def generate():
    X_train, X_test, _, _ = dataset("data_1d")
    save("mad", default=scores(MAD(), X_train, X_test),
         threshold_2=scores(MAD(threshold=2.0), X_train, X_test))
