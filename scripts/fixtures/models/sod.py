from pyod.models.sod import SOD

from common import dataset, save, scores


def generate():
    X_train, X_test, _, _ = dataset("data")
    save("sod",
         default=scores(SOD(), X_train, X_test),
         k10_ref5=scores(SOD(n_neighbors=10, ref_set=5, alpha=0.5), X_train, X_test),
         k30_ref20=scores(SOD(n_neighbors=30, ref_set=20, alpha=0.9), X_train, X_test),
         manhattan=scores(SOD(metric="manhattan"), X_train, X_test))
