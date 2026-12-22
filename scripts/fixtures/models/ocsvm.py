from pyod.models.ocsvm import OCSVM

from common import dataset, save, scores


def generate():
    X_train, X_test, _, _ = dataset("data")
    Xs_train, Xs_test, _, _ = dataset("data_small")
    cases = {
        "default": ("data", {}),
        "nu01": ("data", dict(nu=0.1)),
        "scale": ("data", dict(gamma="scale", nu=0.2)),
        "gamma2": ("data", dict(gamma=2.0, nu=0.3)),
        "linear": ("data", dict(kernel="linear", nu=0.2)),
        "poly": ("data", dict(kernel="poly", degree=2, coef0=1.0, nu=0.15)),
        "sigmoid": ("data_small", dict(kernel="sigmoid", gamma=0.1, coef0=0.5, nu=0.3)),
        "noshrink": ("data", dict(shrinking=False, nu=0.25)),
        "tol": ("data", dict(tol=1e-6, nu=0.05)),
        "small": ("data_small", {}),
    }
    out = {}
    for key, (ds, kw) in cases.items():
        Xa, Xb = (X_train, X_test) if ds == "data" else (Xs_train, Xs_test)
        m = OCSVM(**kw)
        out[key] = scores(m, Xa, Xb)
        out[key]["support_"] = m.support_
        out[key]["dual_coef_"] = m.dual_coef_[0]
        out[key]["intercept_"] = m.intercept_[0]
        out[key]["n_iter_"] = int(m.detector_.n_iter_)
    save("ocsvm", **out)
