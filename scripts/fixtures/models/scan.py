"""Fixtures for the graph detectors (SCAN here; ANOMALOUS and Radar reuse
``build_graphs``). PyOD's graph models need torch + torch_geometric
(CPU builds are enough): ``uv pip install --python $PY torch torch_geometric``.

The graphs are generated here with a fixed seed and stored in the fixture
JSON, so the JS tests run on exactly the same input.
"""
import numpy as np

from common import save


def _import_pyg():
    """Import torch_geometric, shimming ``torch.jit.script`` if this torch
    build no longer provides it (torch>=2.16 with torch_geometric 2.8)."""
    import torch
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn, *a, **k: fn
    import torch_geometric  # noqa: F401
    from torch_geometric.data import Data
    return torch, Data


def _undirected(edges):
    out = set()
    for u, v in edges:
        if u != v:
            out.add((u, v))
            out.add((v, u))
    return np.array(sorted(out), dtype=np.int64).T


def build_graphs():
    """Deterministic test graphs (plain numpy / lists).

    ``sbm``: 120-node stochastic block model (4 blocks, p_in=0.15,
    p_out=0.01) with 8-d Gaussian node features (block-specific means),
    6 structural anomalies (a clique across blocks) and 6 attribute
    anomalies (features copied from the farthest of 30 random nodes, as in
    PyGOD's ``gen_contextual_outlier``). Undirected (both directions).

    ``edge``: small graph with duplicate edges, a self-loop, directed-only
    edges and an isolated node; two dense groups bridged by a hub node.
    """
    rng = np.random.RandomState(2024)
    n, k, d = 120, 4, 8
    block = np.repeat(np.arange(k), n // k)
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            p = 0.15 if block[i] == block[j] else 0.01
            if rng.rand() < p:
                edges.append((i, j))
    means = rng.normal(0, 3, size=(k, d))
    x = means[block] + rng.normal(0, 1, size=(n, d))
    y = np.zeros(n, dtype=np.int64)
    perm = rng.permutation(n)
    clique = perm[:6]
    for a in clique:
        for b in clique:
            if a < b:
                edges.append((int(a), int(b)))
    y[clique] = 1
    for i in perm[6:12]:
        cand = rng.choice(n, 30, replace=False)
        far = cand[np.argmax(np.linalg.norm(x[cand] - x[i], axis=1))]
        x[i] = x[far]
        y[i] = 1
    sbm = dict(x=x, edge_index=_undirected(edges), y=y)

    # Two 5-cliques {0..4}, {5..9}, hub 10 linked to both, pendant 11 on 3,
    # isolated node 12, duplicate edges, a self-loop and directed edges.
    e = []
    for grp in (range(0, 5), range(5, 10)):
        for a in grp:
            for b in grp:
                if a != b:
                    e.append((a, b))
    e += [(10, 0), (0, 10), (10, 5), (5, 10), (11, 3), (3, 11)]
    e += [(1, 2), (2, 1), (6, 7)]   # duplicates
    e += [(4, 4)]                   # self-loop
    e += [(11, 8), (9, 12)]         # directed-only
    xs = rng.normal(0, 1, size=(14, 3))
    xs[13] += 6.0                   # node 13: isolated, attribute outlier
    edge = dict(x=xs, edge_index=np.array(e, dtype=np.int64).T)
    return dict(sbm=sbm, edge=edge)


def pyg_data(g, with_x=True):
    torch, Data = _import_pyg()
    ei = torch.tensor(np.asarray(g["edge_index"]), dtype=torch.long)
    if with_x:
        return Data(x=torch.tensor(np.asarray(g["x"], dtype=np.float32)),
                    edge_index=ei)
    return Data(edge_index=ei, num_nodes=len(g["x"]))


def run(model, data, edge_index=None):
    """Fit on a PyG Data object, or on numpy features + ``edge_index``."""
    model.fit(data, edge_index=edge_index)
    return dict(train_scores=model.decision_scores_,
                threshold=model.threshold_,
                train_labels=model.labels_)


def generate():
    from pyod.models.pyg_scan import SCAN
    from sklearn.metrics import roc_auc_score

    graphs = build_graphs()
    params = {
        "default": {},
        "eps03_mu3": dict(epsilon=0.3, mu=3, contamination=0.05),
        "eps07_mu1": dict(epsilon=0.7, mu=1, contamination=0.2),
    }
    out = {}
    for gname, g in graphs.items():
        for pname, p in params.items():
            out[f"{gname}_{pname}"] = run(SCAN(**p), pyg_data(g))
        # structure-only Data object
        out[f"{gname}_noX"] = run(SCAN(), pyg_data(g, with_x=False))
    out["sbm_auc"] = roc_auc_score(graphs["sbm"]["y"],
                                   out["sbm_default"]["train_scores"])
    # graph without edges: every score is 1
    out["empty"] = run(SCAN(), pyg_data(dict(
        x=np.zeros((5, 2)), edge_index=np.zeros((2, 0), dtype=np.int64))))
    save("scan", graphs=graphs, **out)
