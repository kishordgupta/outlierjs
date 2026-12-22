import numpy as np
from pyod.models.ecod import ECOD

from common import dataset, save, scores


def generate():
    out = {}
    for ds in ("data", "data_small", "data_1d"):
        X_train, X_test, _, _ = dataset(ds)
        out[ds] = scores(ECOD(), X_train, X_test)
    # ties: rounded data plus a constant column
    X_train, X_test, _, _ = dataset("data")
    Xr, Xtr = np.round(X_train, 1), np.round(X_test, 1)
    Xr[:, 2] = 1.5
    Xtr[:, 2] = 1.5
    out["ties"] = scores(ECOD(contamination=0.2), Xr, Xtr)
    out["ties_X_train"] = Xr
    out["ties_X_test"] = Xtr
    save("ecod", **out)
