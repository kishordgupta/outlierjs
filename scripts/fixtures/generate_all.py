"""Regenerate fixtures: python scripts/fixtures/generate_all.py [--force-data] [model ...]

Each module in scripts/fixtures/models/ exposes ``generate()``. Shared datasets
(test/fixtures/data*.json) are only written when missing or with --force-data,
so every detector is always compared on the same data.
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from pyod.utils.data import generate_data  # noqa: E402

from common import FIXTURES, save  # noqa: E402


def shared_datasets(force):
    if not force and (FIXTURES / "data.json").exists():
        return
    X_train, X_test, y_train, y_test = generate_data(
        n_train=200, n_test=100, n_features=5, contamination=0.1, random_state=42)
    save("data", X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)

    X_train, X_test, y_train, y_test = generate_data(
        n_train=200, n_test=100, n_features=1, contamination=0.1, random_state=42)
    save("data_1d", X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)

    X_train, X_test, y_train, y_test = generate_data(
        n_train=60, n_test=30, n_features=3, contamination=0.1, random_state=7)
    save("data_small", X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)


def main(args):
    force = "--force-data" in args
    only = {a for a in args if not a.startswith("--")}
    shared_datasets(force)
    for path in sorted((HERE / "models").glob("*.py")):
        if only and path.stem not in only:
            continue
        spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.generate()


if __name__ == "__main__":
    main(sys.argv[1:])
