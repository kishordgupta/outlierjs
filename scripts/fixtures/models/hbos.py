from pyod.models.hbos import HBOS

from common import dataset, save, scores


def generate():
    out = {}
    for ds in ("data", "data_small", "data_1d"):
        X_train, X_test, _, _ = dataset(ds)
        out[f"{ds}_default"] = scores(HBOS(), X_train, X_test)
        out[f"{ds}_auto"] = scores(HBOS(n_bins="auto"), X_train, X_test)
    X_train, X_test, _, _ = dataset("data")
    out["data_bins5_alpha0.5_tol0.1"] = scores(
        HBOS(n_bins=5, alpha=0.5, tol=0.1), X_train, X_test)
    out["data_bins30_alpha0.01_tol0.99"] = scores(
        HBOS(n_bins=30, alpha=0.01, tol=0.99, contamination=0.2), X_train, X_test)
    m = HBOS(n_bins="auto").fit(X_train)
    out["auto_bins"] = [len(h) for h in m.hist_]
    save("hbos", **out)
