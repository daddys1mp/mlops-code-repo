"""Cleaning rules for train.csv, driven by params.yaml (found by data_checks.py)."""
import pandas as pd

from .config import load_params, resolve


def clean_train(df: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    p = params or load_params()
    cl, c = p["cleaning"], p["columns"]
    df = df.drop_duplicates().copy()                                   # duplicate_rows

    if cl["leaking_column"] in df.columns:                             # leaking_column
        df = df.drop(columns=cl["leaking_column"])

    um = cl["unit_mixup"]                                              # unit_mixup
    rows = df[c["group"]] == um["group_value"]
    df.loc[rows, um["column"]] = df.loc[rows, um["column"]] / um["factor"]

    ss = cl["stuck_sensor"]                                            # stuck_sensor
    stuck = (df[c["date"]] >= str(ss["start_date"])) & (df[c["date"]] <= str(ss["end_date"]))
    df = df[~stuck]                                                    # value untrustworthy -> drop rows

    return df.sort_values([c["date"], c["id"]]).reset_index(drop=True)


def load_clean_train(params: dict | None = None) -> pd.DataFrame:
    p = params or load_params()
    return clean_train(pd.read_csv(resolve(p["paths"]["train"])), p)


def load_later(params: dict | None = None) -> pd.DataFrame:
    p = params or load_params()
    df = pd.read_csv(resolve(p["paths"]["later"]))
    leak = p["cleaning"]["leaking_column"]
    if leak in df.columns:
        df = df.drop(columns=leak)
    return df.sort_values([p["columns"]["date"], p["columns"]["id"]]).reset_index(drop=True)
