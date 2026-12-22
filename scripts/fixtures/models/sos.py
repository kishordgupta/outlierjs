from pyod.models.sos import SOS

from common import dataset, save, scores


def generate():
    X_train, X_test, _, _ = dataset("data")
    Xs_train, Xs_test, _, _ = dataset("data_small")
    save("sos",
         default=scores(SOS(), X_train, X_test),
         perplexity10=scores(SOS(perplexity=10, eps=1e-6), X_train, X_test),
         cityblock=scores(SOS(metric="cityblock"), X_train, X_test),
         small=scores(SOS(perplexity=3), Xs_train, Xs_test))
