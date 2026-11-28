"""Train v1 with MLflow tracking, register the best run, give it the `champion` alias.

Run:  python -m mp192.train
"""
import json

import mlflow
from mlflow.tracking import MlflowClient

from .cleaning import load_clean_train
from .config import load_params, resolve, sha256_of
from .modeling import build_pipeline, features, mae


def setup_mlflow(p):
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    mlflow.set_experiment(p["mlflow"]["experiment_name"])


def main():
    p = load_params()
    setup_mlflow(p)
    target, feats = p["columns"]["target"], features(p)
    sha = sha256_of(resolve(p["paths"]["train"]))
    clean = load_clean_train(p)

    n_val = int(len(clean) * p["training"]["valid_fraction"])      # time-based split: last 20%
    fit_part, valid_part = clean.iloc[:-n_val], clean.iloc[-n_val:]

    runs = []
    for cand in p["training"]["candidates"]:
        with mlflow.start_run(run_name=cand["name"]) as run:
            mlflow.log_param("data_sha256", sha)
            mlflow.log_params({k: v for k, v in cand.items()})
            mlflow.log_param("n_rows_clean", len(clean))
            mlflow.log_param("features", ",".join(feats))
            # honest score: fit on the first 80%, score on the last 20% (by date)
            m = build_pipeline(cand, p).fit(fit_part[feats], fit_part[target])
            mae_valid = mae(m, valid_part, p)
            # the model we keep is refit on ALL cleaned rows
            full = build_pipeline(cand, p).fit(clean[feats], clean[target])
            mlflow.log_metric("mae_valid", mae_valid)
            mlflow.log_metric("mae_train_full", mae(full, clean, p))
            mlflow.sklearn.log_model(full, name="model", serialization_format="cloudpickle")
            runs.append({"run_id": run.info.run_id, "candidate": cand["name"], "mae_valid": mae_valid})
            print(f"{cand['name']:12s} mae_valid={mae_valid:.4f}  run={run.info.run_id}")

    best = min(runs, key=lambda r: r["mae_valid"])
    name = p["mlflow"]["registered_model_name"]
    mv = mlflow.register_model(f"runs:/{best['run_id']}/model", name)      # becomes version 1
    MlflowClient().set_registered_model_alias(name, p["mlflow"]["alias"], mv.version)
    best.update(version=int(mv.version), data_sha256=sha)
    print("v1 =", best)
    out = resolve(p["paths"]["reports_dir"]) / "v1.json"
    out.write_text(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
