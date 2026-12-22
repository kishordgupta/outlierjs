from pyod.models.loda import LODA
from pyod.utils.utility import standardizer  # noqa: F401
from sklearn.metrics import roc_auc_score

from common import dataset, save, scores


def generate():
    out = {}
    for ds, kw in (("data", {}), ("data", {"n_bins": "auto"}),
                   ("data", {"n_bins": 5, "n_random_cuts": 30, "contamination": 0.2}),
                   ("data_small", {}), ("data_1d", {})):
        X_train, X_test, _, y_test = dataset(ds)
        m = LODA(random_state=42, **kw)
        r = scores(m, X_train, X_test)
        r["projections"] = m.projections_
        r["auc"] = roc_auc_score(y_test, r["test_scores"])
        key = ds + "".join(f"_{k}{v}" for k, v in kw.items())
        out[key] = r
    save("loda", **out)
