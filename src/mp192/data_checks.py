"""The seven data-problem checks. Every answer in findings.yaml comes from here.

Run:  python -m mp192.data_checks      (writes reports/data_checks.json)
"""
import json
import re

import numpy as np
import pandas as pd

from .config import load_params, resolve

COMMON_FACTORS = [10, 12, 24, 60, 100, 1000, 1_000_000]
SENTINELS = [-1, -9, -99, -999, -9999, 9, 99, 999, 9999, 99999]


def check_leaking_column(train, holdout, target, corr_cutoff=0.95):
    """A column missing from the holdout file that agrees with the target."""
    for col in train.columns:
        if col == target or col in holdout.columns:
            continue
        if pd.api.types.is_numeric_dtype(train[col]):
            r = train[col].corr(train[target])
            if r >= corr_cutoff:
                return {"present": True, "column": col, "corr_with_target": round(float(r), 4)}
    return {"present": False, "column": None}


def check_unit_mixup(train, numeric, group):
    """One group whose mean for a column is ~10/12/60/100/1000 x the others."""
    best = None
    for col in numeric:
        means = train.groupby(group)[col].mean()
        for g, m in means.items():
            others = means.drop(g).median()
            if others <= 0 or m <= 0:
                continue
            for ratio, direction in ((m / others, "big"), (others / m, "small")):
                if ratio < 5:
                    continue
                factor = min(COMMON_FACTORS, key=lambda f: abs(np.log(f) - np.log(ratio)))
                if abs(np.log(factor) - np.log(ratio)) < 0.35:
                    if best is None or ratio > best["ratio"]:
                        best = {"present": True, "column": col, "group_value": g,
                                "factor": factor if direction == "big" else 1 / factor,
                                "ratio": round(float(ratio), 2)}
    return best or {"present": False, "column": None, "group_value": None, "factor": None}


def check_sentinel(train, numeric, min_count=3):
    """An impossible round number typed many times instead of a blank."""
    for col in numeric:
        vc = train[col].value_counts()
        for v in SENTINELS:
            if v in vc.index and vc[v] >= min_count:
                # only a sentinel if the rest of the column never goes near it
                rest = train.loc[train[col] != v, col]
                if v < rest.min() or v > rest.max():
                    return {"present": True, "column": col, "value": v, "count": int(vc[v])}
    return {"present": False, "column": None, "value": None, "count": None}


def check_duplicates(train):
    return {"present": bool(train.duplicated().sum() > 0), "count": int(train.duplicated().sum())}


def check_stuck_sensor(train, numeric, date_col, min_run=10):
    """Longest run of one identical value when the rows are sorted by date."""
    df = train.drop_duplicates().sort_values([date_col, "record_id"]).reset_index(drop=True)
    best = None
    for col in numeric:
        run_id = (df[col] != df[col].shift()).cumsum()
        runs = df.groupby(run_id).agg(n=(col, "size"), value=(col, "first"),
                                      start=(date_col, "min"), end=(date_col, "max"))
        top = runs.sort_values("n", ascending=False).iloc[0]
        if top.n >= min_run and (best is None or top.n > best["rows"]):
            best = {"present": True, "column": col, "value": float(top.value), "rows": int(top.n),
                    "start_date": str(top.start), "end_date": str(top.end)}
    return best or {"present": False, "column": None, "start_date": None, "end_date": None}


def check_target_typos(train, target, jump=3.0):
    """Sorted target: a small group far above the rest with an empty gap below."""
    s = np.sort(train[target].values)
    ratios = s[1:] / s[:-1]
    i = int(np.argmax(ratios))
    if ratios[i] >= jump and (len(s) - i - 1) < 0.1 * len(s):
        return {"present": True, "count": int(len(s) - i - 1), "gap_ratio": round(float(ratios[i]), 2)}
    return {"present": False, "count": None, "largest_gap_ratio": round(float(ratios[i]), 2)}


def _norm(x: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(x).lower())


def check_spelling_variants(train, later, text_cols):
    """Text column whose raw levels are not exactly the clean levels in later.csv."""
    for col in text_cols:
        clean = set(later[col].unique())
        raw = set(train[col].unique())
        if raw - clean:
            return {"present": True, "column": col, "true_levels": int(len(clean)),
                    "bad_spellings": sorted(raw - clean)}
    return {"present": False, "column": None, "true_levels": None}


def run_all() -> dict:
    p = load_params()
    c = p["columns"]
    train = pd.read_csv(resolve(p["paths"]["train"]))
    later = pd.read_csv(resolve(p["paths"]["later"]))
    hold = pd.read_csv(resolve(p["paths"]["holdout"]))
    return {
        "leaking_column": check_leaking_column(train, hold, c["target"]),
        "unit_mixup": check_unit_mixup(train, c["numeric"], c["group"]),
        "sentinel_value": check_sentinel(train, c["numeric"]),
        "duplicate_rows": check_duplicates(train),
        "stuck_sensor": check_stuck_sensor(train, c["numeric"], c["date"]),
        "target_typos": check_target_typos(train, c["target"]),
        "spelling_variants": check_spelling_variants(train, later, c["categorical"]),
        "n_rows_raw": int(len(train)),
    }


def main():
    res = run_all()
    out = resolve(load_params()["paths"]["reports_dir"]) / "data_checks.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
