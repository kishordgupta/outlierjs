from pyod.models.cd import CD

from common import dataset, save, scores


def generate():
    X_train, X_test, _, _ = dataset("data")
    Xs_train, Xs_test, _, _ = dataset("data_small")
    save("cd",
         default=scores(CD(), X_train, X_test),
         contamination_02=scores(CD(contamination=0.2), X_train, X_test),
         small=scores(CD(), Xs_train, Xs_test))
