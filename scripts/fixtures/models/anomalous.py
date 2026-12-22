"""Fixtures for pyod.models.pyg_anomalous.ANOMALOUS (graphs from scan.py)."""
from common import save
from models.scan import build_graphs, pyg_data, run


def generate():
    from pyod.models.pyg_anomalous import ANOMALOUS
    from sklearn.metrics import roc_auc_score

    graphs = build_graphs()
    params = {
        "default": {},
        "custom": dict(alpha=0.5, gamma=0.1, lambda_r=0.05, max_iter=50,
                       contamination=0.05),
        "strong": dict(alpha=2.0, gamma=3.0, lambda_r=0.001, max_iter=150),
    }
    out = {}
    for gname, g in graphs.items():
        for pname, p in params.items():
            out[f"{gname}_{pname}"] = run(ANOMALOUS(**p), pyg_data(g))
    # numpy features + edge_index input path
    g = graphs["sbm"]
    out["sbm_numpy"] = run(ANOMALOUS(), g["x"], edge_index=g["edge_index"])
    out["sbm_auc"] = roc_auc_score(g["y"], out["sbm_default"]["train_scores"])
    save("anomalous", graphs=graphs, **out)
