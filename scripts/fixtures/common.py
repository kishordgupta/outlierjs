"""Shared helpers for generating PyOD reference fixtures.

Every fixture is a JSON file in ``test/fixtures``. The JS test-suite loads
these files and compares outlierjs's output with PyOD's.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "test" / "fixtures"
FIXTURES.mkdir(parents=True, exist_ok=True)


def _to_jsonable(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, dict):
        return {k: _to_jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_to_jsonable(x) for x in v]
    return v


def save(name, **data):
    """Write ``test/fixtures/<name>.json``."""
    path = FIXTURES / f"{name}.json"
    path.write_text(json.dumps(_to_jsonable(data), allow_nan=True))
    print(f"wrote {path.relative_to(ROOT)}")


def load(name):
    return json.loads((FIXTURES / f"{name}.json").read_text())


def dataset(name="data"):
    """Load a shared dataset as numpy arrays (X_train, X_test, y_train, y_test)."""
    d = load(name)
    return (np.asarray(d["X_train"]), np.asarray(d["X_test"]),
            np.asarray(d["y_train"]), np.asarray(d["y_test"]))


def scores(model, X_train, X_test):
    """Fit ``model`` and return the standard fixture payload."""
    model.fit(X_train)
    return dict(
        train_scores=model.decision_scores_,
        test_scores=model.decision_function(X_test),
        threshold=model.threshold_,
        train_labels=model.labels_,
    )
