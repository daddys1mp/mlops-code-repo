"""Drift (PSI per numeric column) and v1's MAE per tehsil on later.csv.

Run:  python -m mp192.monitor
"""
import json

import mlflow
import numpy as np
import pandas as pd

from .cleaning import load_clean_train, load_later
from .config import load_params, resolve
from .modeling import features


def psi(expected, actual, bins=10, eps=1e-4) -> float:
    """Population Stability Index. Bin edges are the deciles of the *expected* (train) data."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_table(train: pd.DataFrame, later: pd.DataFrame, p: dict) -> dict:
    return {c: round(psi(train[c], later[c], p["monitoring"]["psi_bins"]), 4) for c in p["columns"]["numeric"]}


def mae_by_group(model, df: pd.DataFrame, p: dict) -> dict:
    g, t = p["columns"]["group"], p["columns"]["target"]
    pred = model.predict(df[features(p)])
    err = (df[t] - pred).abs()
    return {k: round(float(v), 4) for k, v in err.groupby(df[g]).mean().items()}


def main():
    p = load_params()
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    v1 = json.loads((resolve(p["paths"]["reports_dir"]) / "v1.json").read_text())
    train, later = load_clean_train(p), load_later(p)

    psis = psi_table(train, later, p)
    model = mlflow.sklearn.load_model(f"models:/{p['mlflow']['registered_model_name']}/{v1['version']}")
    by_group = mae_by_group(model, later, p)
    res = {
        "psi": psis,
        "most_drifted_feature": max(psis, key=psis.get),
        "mae_by_group": by_group,
        "worst_served_group": max(by_group, key=by_group.get),
        "mae_v1_on_later": round(float(np.mean(np.abs(later[p['columns']['target']]
                                  - model.predict(later[features(p)])))), 4),
    }
    (resolve(p["paths"]["reports_dir"]) / "monitoring.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
