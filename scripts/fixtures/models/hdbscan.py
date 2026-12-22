from pyod.models.hdbscan import HDBSCAN

from common import dataset, save, scores


def _run(X_train, X_test, **kw):
    model = HDBSCAN(**kw)
    out = scores(model, X_train, X_test)
    out["cluster_labels"] = model.cluster_labels_
    out["probabilities"] = model.detector_.probabilities_
    return out


def generate():
    out = {}
    params = {
        "default": {},
        "mcs10": dict(min_cluster_size=10),
        "ms3": dict(min_samples=3),
        "mcs15": dict(min_cluster_size=15, contamination=0.2),
        "alpha": dict(alpha=0.7, min_samples=4),
        "manhattan": dict(metric="manhattan"),
        "cosine": dict(metric="cosine", alpha=0.8),
    }
    for name in ["data", "data_small", "data_1d"]:
        X_train, X_test, _, _ = dataset(name)
        for key, kw in params.items():
            if name == "data_1d" and key == "cosine":
                continue
            out[f"{name}_{key}"] = _run(X_train, X_test, **kw)
    save("hdbscan", **out)
