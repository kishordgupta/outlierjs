import warnings

from pyod.models.gmm import GMM
from sklearn.metrics import roc_auc_score

from common import dataset, save, scores


def generate():
    X_train, X_test, _, y_test = dataset("data")
    Xs_train, Xs_test, _, _ = dataset("data_small")
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # deterministic: a single component (k-means with k=1 is trivial)
        for ct in ["full", "tied", "diag", "spherical"]:
            m = GMM(covariance_type=ct)
            out["k1_" + ct] = scores(m, X_train, X_test)
            out["k1_" + ct]["n_iter_"] = m.n_iter_
            out["k1_" + ct]["lower_bound_"] = m.lower_bound_
        m = GMM(reg_covar=0.1, tol=1e-6, init_params="random")
        out["k1_reg"] = scores(m, Xs_train, Xs_test)
        # deterministic: explicit initial weights / means / precisions
        for ct in ["full", "tied", "diag", "spherical"]:
            ref = GMM(n_components=3, covariance_type=ct, random_state=0, max_iter=3)
            ref.fit(X_train)
            init = dict(weights_init=ref.weights_, means_init=ref.means_,
                        precisions_init=ref.precisions_)
            m = GMM(n_components=3, covariance_type=ct, tol=1e-6, **init)
            out["init_" + ct] = scores(m, X_train, X_test)
            out["init_" + ct]["init"] = init
            out["init_" + ct]["n_iter_"] = m.n_iter_
            out["init_" + ct]["weights_"] = m.weights_
            out["init_" + ct]["means_"] = m.means_
            out["init_" + ct]["precisions_"] = m.precisions_
        # random
        for ct in ["full", "diag"]:
            m = GMM(n_components=3, covariance_type=ct, random_state=42)
            out["k3_" + ct] = scores(m, X_train, X_test)
            out["k3_" + ct]["auc"] = roc_auc_score(y_test, out["k3_" + ct]["test_scores"])
    save("gmm", **out)
