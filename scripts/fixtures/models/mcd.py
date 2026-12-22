import warnings

from pyod.models.mcd import MCD
from sklearn.metrics import roc_auc_score

from common import dataset, save, scores


def generate():
    X_train, X_test, _, y_test = dataset("data")
    X1_train, X1_test, _, _ = dataset("data_1d")
    Xs_train, Xs_test, _, ys_test = dataset("data_small")
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cases = {
            "default": (X_train, X_test, y_test, dict(random_state=0)),
            "sf08": (X_train, X_test, y_test, dict(support_fraction=0.8, random_state=0)),
            "centered": (X_train, X_test, y_test, dict(assume_centered=True, random_state=0)),
            "small": (Xs_train, Xs_test, ys_test, dict(random_state=0)),
            "uni": (X1_train, X1_test, None, {}),
            "uni_sf": (X1_train, X1_test, None, dict(support_fraction=0.7)),
        }
        for key, (Xa, Xb, yb, kw) in cases.items():
            m = MCD(**kw)
            out[key] = scores(m, Xa, Xb)
            out[key]["location_"] = m.location_
            out[key]["covariance_"] = m.covariance_
            if yb is not None:
                out[key]["auc"] = roc_auc_score(yb, out[key]["test_scores"])
    save("mcd", **out)
