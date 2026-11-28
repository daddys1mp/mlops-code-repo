import pandas as pd

from mp192.cleaning import clean_train
from mp192.config import load_params


def small_frame():
    rows = []
    for i in range(6):
        rows.append(dict(record_id=f"R{i}", date=f"2026-01-0{i+1}", rainfall_mm=500, fertilizer_kg=60.0,
                         sowing_delay_days=i, irrigation_count=3, soil_ph=7.0, farm_acres=5.0,
                         seed_variety="HD-2967", tehsil="Tehsil North",
                         yield_from_mandi_receipt=15.0, yield_qtl_per_acre=15.1))
    df = pd.DataFrame(rows)
    df.loc[2:3, ["tehsil", "fertilizer_kg"]] = ["Tehsil South", 60000.0]          # unit mix-up (grams)
    df.loc[5, "date"] = "2026-04-25"                                               # inside the stuck window
    return pd.concat([df, df.iloc[[0]]], ignore_index=True)                        # one duplicate


def test_clean_train_fixes_everything():
    out = clean_train(small_frame(), load_params())
    assert "yield_from_mandi_receipt" not in out.columns          # leaking column dropped
    assert out.record_id.is_unique                                # duplicate removed
    assert out.fertilizer_kg.max() == 60.0                        # grams -> kg for Tehsil South
    assert len(out) == 5                                          # 7 rows - 1 duplicate - 1 stuck-window row
    assert "R5" not in set(out.record_id)                         # stuck-window row dropped


def test_clean_train_is_idempotent_on_clean_data():
    once = clean_train(small_frame(), load_params())
    twice = clean_train(once, load_params())
    assert len(once) == len(twice)
