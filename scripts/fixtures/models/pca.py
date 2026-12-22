import warnings

from pyod.models.pca import PCA

from common import dataset, save, scores


def generate():
    X_train, X_test, _, _ = dataset("data")
    Xs_train, Xs_test, _, _ = dataset("data_small")
    out = {}
    cases = {
        "default": ("data", {}),
        "n3": ("data", dict(n_components=3)),
        "n3_sel2": ("data", dict(n_components=3, n_selected_components=2)),
        "frac": ("data", dict(n_components=0.7)),
        "mle": ("data", dict(n_components="mle")),
        "unweighted": ("data", dict(weighted=False)),
        "nostd": ("data", dict(standardization=False)),
        "whiten": ("data", dict(whiten=True, n_components=4)),
        "full": ("data", dict(svd_solver="full")),
        "small": ("data_small", {}),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for key, (ds, kw) in cases.items():
            Xa, Xb = (X_train, X_test) if ds == "data" else (Xs_train, Xs_test)
            m = PCA(**kw)
            out[key] = scores(m, Xa, Xb)
            out[key]["n_components_"] = m.n_components_
            out[key]["explained_variance_"] = m.explained_variance_
            out[key]["components_"] = m.components_
            out[key]["noise_variance_"] = m.noise_variance_
    save("pca", **out)
