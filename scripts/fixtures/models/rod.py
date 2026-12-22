from pyod.models.rod import ROD

from common import dataset, save, scores


def generate():
    out = {}
    for name in ["data", "data_small", "data_1d"]:
        X_train, X_test, _, _ = dataset(name)
        out[name] = scores(ROD(), X_train, X_test)
        X2 = X_train[:, :2] if X_train.shape[1] >= 2 else None
        if X2 is not None:
            out[name + "_2d"] = scores(ROD(contamination=0.2), X2, X_test[:, :2])
    X_train, X_test, _, _ = dataset("data")
    out["data_4d"] = scores(ROD(), X_train[:, :4], X_test[:, :4])
    save("rod", **out)
