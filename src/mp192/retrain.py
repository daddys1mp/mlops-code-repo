"""Retrain v2 on cleaned train + first 70% of later.csv, compare on the last 30%,
apply the client's promotion rule.

Run:  python -m mp192.retrain
"""
import json

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from .cleaning import load_clean_train, load_later
from .config import load_params, resolve, sha256_of
from .modeling import build_pipeline, features, mae


def fit_weighted(cand, p, train, extra, weight):
    """Train rows weigh 1; rows from later.csv weigh `weight` (recent data matters more)."""
    feats, target = features(p), p["columns"]["target"]
    df = pd.concat([train, extra], ignore_index=True)
    w = np.r_[np.ones(len(train)), np.full(len(extra), float(weight))]
    return build_pipeline(cand, p).fit(df[feats], df[target], model__sample_weight=w)


def choose_weight(cand, p, train, first):
    """Pick the weight using ONLY the first 70% of later: fit on its first 2/3, score on its last 1/3."""
    k = int(len(first) * 2 / 3)
    scores = {w: mae(fit_weighted(cand, p, train, first.iloc[:k], w), first.iloc[k:], p)
              for w in p["monitoring"]["recent_weight_grid"]}
    return min(scores, key=scores.get), scores


def main():
    p = load_params()
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    mlflow.set_experiment(p["mlflow"]["experiment_name"])
    reports = resolve(p["paths"]["reports_dir"])
    v1 = json.loads((reports / "v1.json").read_text())
    name, alias = p["mlflow"]["registered_model_name"], p["mlflow"]["alias"]
    target, feats = p["columns"]["target"], features(p)

    train, later = load_clean_train(p), load_later(p)               # later is sorted by date
    cut = int(round(len(later) * p["monitoring"]["retrain_fraction"]))
    first, last = later.iloc[:cut], later.iloc[cut:]
    cand = next(c for c in p["training"]["candidates"] if c["name"] == v1["candidate"])

    v1_model = mlflow.sklearn.load_model(f"models:/{name}/{v1['version']}")
    mae_v1 = mae(v1_model, last, p)

    with mlflow.start_run(run_name="v2_retrain") as run:
        weight, inner = choose_weight(cand, p, train, first)
        v2_train = pd.concat([train, first], ignore_index=True)
        v2 = fit_weighted(cand, p, train, first, weight)
        for w, s in inner.items():
            mlflow.log_metric(f"mae_inner_weight_{w}", s)
        mlflow.log_param("later_row_weight", weight)
        mae_v2 = mae(v2, last, p)
        improvement = (mae_v1 - mae_v2) / mae_v1
        promote = mae_v2 <= (1 - p["monitoring"]["promote_if_mae_drop"]) * mae_v1
        mlflow.log_param("data_sha256", sha256_of(resolve(p["paths"]["train"])))
        mlflow.log_param("later_sha256", sha256_of(resolve(p["paths"]["later"])))
        mlflow.log_params({k: v for k, v in cand.items()})
        mlflow.log_param("n_rows_train", len(v2_train))
        mlflow.log_metric("mae_check_v1", mae_v1)
        mlflow.log_metric("mae_check_v2", mae_v2)
        mlflow.log_metric("mae_improvement_pct", 100 * improvement)
        mlflow.sklearn.log_model(v2, name="model", serialization_format="cloudpickle")
        run_id = run.info.run_id

    mv = mlflow.register_model(f"runs:/{run_id}/model", name)         # version 2
    client = MlflowClient()
    if promote:
        client.set_registered_model_alias(name, alias, mv.version)
    champion = client.get_model_version_by_alias(name, alias).version
    res = {"n_check_rows": len(last), "n_v2_extra_rows": len(first),
           "mae_v1_on_check": round(mae_v1, 4), "mae_v2_on_check": round(mae_v2, 4),
           "improvement_pct": round(100 * improvement, 2),
           "later_row_weight": weight, "decision": "promote" if promote else "keep",
           "v2_run_id": run_id, "v2_version": int(mv.version), "champion_version": int(champion)}
    (reports / "retrain.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
