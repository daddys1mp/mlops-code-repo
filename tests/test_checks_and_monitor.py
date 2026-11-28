import numpy as np
import pandas as pd

from mp192 import data_checks as dc
from mp192.monitor import psi


def planted(n=200, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "record_id": [f"R{i}" for i in range(n)],
        "date": pd.date_range("2026-01-01", periods=n).strftime("%Y-%m-%d"),
        "x": rng.normal(50, 5, n).round(2),
        "y": rng.normal(20, 3, n).round(2),
        "tehsil": rng.choice(["A", "B", "C"], n)})
    df["leak"] = df["y"] + rng.normal(0, 0.05, n)
    df.loc[df.tehsil == "B", "x"] *= 1000
    df.loc[60:80, "x"] = 7.0
    return df


def test_unit_mixup_found():
    r = dc.check_unit_mixup(planted(), ["x"], "tehsil")
    assert r["present"] and r["group_value"] == "B" and r["factor"] == 1000


def test_leak_and_duplicates():
    df = planted()
    hold = df.drop(columns=["leak", "y"])
    assert dc.check_leaking_column(df, hold, "y")["column"] == "leak"
    assert dc.check_duplicates(pd.concat([df, df.iloc[:3]]))["count"] == 3


def test_stuck_sensor_dates():
    df = planted()
    df["x"] = np.arange(len(df)) * 1.0
    df.loc[60:80, "x"] = 7.0
    r = dc.check_stuck_sensor(df, ["x"], "date")
    assert r["present"] and r["rows"] == 21


def test_sentinel_and_typos_absent_on_clean_data():
    df = planted()
    assert not dc.check_sentinel(df, ["y"])["present"]
    assert not dc.check_target_typos(df, "y")["present"]


def test_psi_same_is_zero_and_shift_is_large():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 2000)
    assert psi(a, a) < 1e-6
    assert psi(a, rng.normal(0, 1, 2000)) < 0.1
    assert psi(a, rng.normal(3, 1, 2000)) > 0.25
