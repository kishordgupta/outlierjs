import warnings

from pyod.models.rgraph import RGraph

from common import dataset, save, scores


def generate():
    X_train, X_test, _, _ = dataset("data")
    Xs_train, Xs_test, _, _ = dataset("data_small")
    cases = {
        "small_default": ("data_small", {}),
        "small_cd": ("data_small", dict(algorithm="lasso_cd")),
        "small_gamma": ("data_small", dict(gamma_nz=False, gamma=5.0, n_nonzero=5,
                                           transition_steps=20)),
        "small_lr": ("data_small", dict(gamma=1e4)),
        "small_noactive": ("data_small", dict(active_support=False, blocksize_test_data=7)),
        "small_nopre": ("data_small", dict(preprocessing=False)),
        "data_default": ("data", {}),
        "data_knn": ("data", dict(support_init="knn", support_size=50, algorithm="lasso_cd")),
    }
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for key, (ds, kw) in cases.items():
            Xa, Xb = (X_train, X_test) if ds == "data" else (Xs_train, Xs_test)
            out[key] = scores(RGraph(verbose=False, **kw), Xa, Xb)
    save("rgraph", **out)
