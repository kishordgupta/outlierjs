"""Fixtures for pyod.models.pyg_radar.Radar (graphs from scan.py)."""
from common import save
from models.scan import build_graphs, pyg_data, run


def generate():
    from pyod.models.pyg_radar import Radar
    from sklearn.metrics import roc_auc_score

    graphs = build_graphs()
    params = {
        "default": {},
        "custom": dict(alpha=0.5, gamma=0.002, max_iter=50,
                       contamination=0.05),
        "strong": dict(alpha=5.0, gamma=0.001, max_iter=150),
    }
    out = {}
    for gname, g in graphs.items():
        for pname, p in params.items():
            out[f"{gname}_{pname}"] = run(Radar(**p), pyg_data(g))
    # numpy features + edge_index input path
    g = graphs["sbm"]
    out["sbm_numpy"] = run(Radar(), g["x"], edge_index=g["edge_index"])
    out["sbm_auc"] = roc_auc_score(g["y"], out["sbm_default"]["train_scores"])
    save("radar", graphs=graphs, **out)
