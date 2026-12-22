from pyod.models.qmcd import QMCD

from common import dataset, save, scores


def generate():
    out = {}
    for ds in ("data", "data_small", "data_1d"):
        X_train, X_test, _, _ = dataset(ds)
        m = QMCD()
        out[ds] = scores(m, X_train, X_test)
        out[ds]["is_flipped"] = m._is_flipped
    X_train, X_test, _, _ = dataset("data")
    out["data_cont0.2"] = scores(QMCD(contamination=0.2), X_train, X_test)
    save("qmcd", **out)
