"""Model pipelines. Only plain scikit-learn objects so models/model.joblib loads anywhere."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler


def features(p: dict) -> list[str]:
    return p["columns"]["numeric"] + p["columns"]["categorical"]


def build_pipeline(cand: dict, p: dict) -> Pipeline:
    num, cat = p["columns"]["numeric"], p["columns"]["categorical"]
    seed = p["training"]["seed"]
    kind = cand["kind"]
    if kind == "ridge":
        model = Ridge(alpha=cand["alpha"])
    elif kind == "gbr":
        model = GradientBoostingRegressor(n_estimators=cand["n_estimators"], max_depth=cand["max_depth"],
                                          learning_rate=cand["learning_rate"], random_state=seed)
    elif kind == "rf":
        model = RandomForestRegressor(n_estimators=cand["n_estimators"],
                                      min_samples_leaf=cand["min_samples_leaf"], random_state=seed)
    else:
        raise ValueError(f"unknown model kind {kind}")
    degree = cand.get("acres_degree", 1)   # yield is curved in farm_acres: allow acres, acres^2, ...
    if degree > 1:
        others = [c for c in num if c != "farm_acres"]
        steps = [("num", StandardScaler(), others),
                 ("acres", Pipeline([("poly", PolynomialFeatures(degree, include_bias=False)),
                                     ("scale", StandardScaler())]), ["farm_acres"])]
    else:
        steps = [("num", StandardScaler(), num)]
    pre = ColumnTransformer(steps + [("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    return Pipeline([("prep", pre), ("model", model)])


def mae(model, df: pd.DataFrame, p: dict) -> float:
    return float(mean_absolute_error(df[p["columns"]["target"]], model.predict(df[features(p)])))
