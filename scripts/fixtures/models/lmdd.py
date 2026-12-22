from pyod.models.lmdd import LMDD
from sklearn.metrics import roc_auc_score

from common import dataset, save, scores


def generate():
    out = {}
    X_train, X_test, _, y_test = dataset("data_small")
    for dm in ("aad", "var", "iqr"):
        for seed in (0, 42):
            r = scores(LMDD(dis_measure=dm, random_state=seed), X_train, X_test)
            r["auc"] = roc_auc_score(y_test, r["test_scores"])
            out[f"small_{dm}_{seed}"] = r
    X_train, X_test, _, y_test = dataset("data")
    for dm in ("aad", "var", "iqr"):
        r = scores(LMDD(dis_measure=dm, n_iter=3, random_state=7, contamination=0.1),
                   X_train, X_test)
        r["auc"] = roc_auc_score(y_test, r["test_scores"])
        out[f"data_{dm}_iter3"] = r
    X1, X1t, _, y1 = dataset("data_1d")
    r = scores(LMDD(n_iter=5, random_state=3), X1, X1t)
    out["1d_aad_iter5"] = r
    save("lmdd", **out)
