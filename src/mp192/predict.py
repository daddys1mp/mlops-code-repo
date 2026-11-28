"""Export the @champion model to models/model.joblib and predict the holdout file.

Run:  python -m mp192.predict
"""
import joblib
import mlflow
import pandas as pd

from .config import load_params, resolve
from .modeling import features


def main():
    p = load_params()
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    champ = mlflow.sklearn.load_model(f"models:/{p['mlflow']['registered_model_name']}@{p['mlflow']['alias']}")
    model_path = resolve(p["paths"]["model"])
    model_path.parent.mkdir(exist_ok=True)
    joblib.dump(champ, model_path)

    hold = pd.read_csv(resolve(p["paths"]["holdout"]))
    out = pd.DataFrame({p["columns"]["id"]: hold[p["columns"]["id"]],
                        "prediction": joblib.load(model_path).predict(hold[features(p)]).round(4)})
    dest = resolve(p["paths"]["predictions"])
    dest.parent.mkdir(exist_ok=True)
    out.to_csv(dest, index=False)
    print(f"wrote {len(out)} rows to {dest}")


if __name__ == "__main__":
    main()
