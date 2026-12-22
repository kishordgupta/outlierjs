import warnings

from pyod.models.kpca import KPCA
from sklearn.metrics import roc_auc_score

from common import dataset, save, scores


def generate():
    X_train, X_test, _, y_test = dataset("data")
    Xs_train, Xs_test, _, _ = dataset("data_small")
    cases = {
        "default": ("data", {}),
        "n10": ("data", dict(n_components=10)),
        "n10_sel5": ("data", dict(n_components=10, n_selected_components=5)),
        "gamma": ("data", dict(gamma=0.5, n_components=20)),
        "poly": ("data", dict(kernel="poly", n_components=10)),
        "linear": ("data", dict(kernel="linear", n_components=3)),
        "cosine": ("data", dict(kernel="cosine", n_components=4)),
        "sigmoid": ("data_small", dict(kernel="sigmoid", gamma=0.05, coef0=0.0, n_components=3)),
        "small": ("data_small", {}),
    }
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for key, (ds, kw) in cases.items():
            Xa, Xb = (X_train, X_test) if ds == "data" else (Xs_train, Xs_test)
            try:
                out[key] = scores(KPCA(**kw), Xa, Xb)
            except ValueError as e:
                print(key, "failed:", e)
        m = KPCA(sampling=True, subset_size=50, random_state=0)
        out["sampling"] = scores(m, X_train, X_test)
        out["sampling"]["auc"] = roc_auc_score(y_test, out["sampling"]["test_scores"])
    save("kpca", **out)
