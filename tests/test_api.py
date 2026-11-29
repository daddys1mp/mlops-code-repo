import json

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
GOOD = {"rainfall_mm": 700, "fertilizer_kg": 80.0, "sowing_delay_days": 10, "irrigation_count": 4,
        "soil_ph": 7.0, "farm_acres": 6.5, "seed_variety": "HD-2967", "tehsil": "Tehsil North"}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_ok():
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    assert 0 < r.json()["prediction"] < 80


def test_rule_farm_acres_above_20_rejected():
    assert client.post("/predict", json={**GOOD, "farm_acres": 20.5}).status_code == 422
    assert client.post("/predict", json={**GOOD, "farm_acres": 20}).status_code == 200


def test_rule_fertilizer_below_10_rejected():
    assert client.post("/predict", json={**GOOD, "fertilizer_kg": 9.9}).status_code == 422
    assert client.post("/predict", json={**GOOD, "fertilizer_kg": 10}).status_code == 200


def test_missing_field_and_bad_category_rejected():
    bad = dict(GOOD); bad.pop("soil_ph")
    assert client.post("/predict", json=bad).status_code == 422
    assert client.post("/predict", json={**GOOD, "tehsil": "Tehsil East"}).status_code == 422


def test_json_log_line():
    import logging

    from app.main import JsonFormatter, logger

    lines = []

    class Grab(logging.Handler):
        def emit(self, record):
            lines.append(JsonFormatter().format(record))

    h = Grab()
    logger.addHandler(h)
    try:
        client.post("/predict", json=GOOD)
    finally:
        logger.removeHandler(h)
    rec = json.loads(lines[-1])                     # every log line is valid JSON
    assert rec["event"] == "predict" and "prediction" in rec


def test_invalid_prediction_ranges_rejected():
    invalid_inputs = [
        {"rainfall_mm": -1},
        {"rainfall_mm": 5001},
        {"sowing_delay_days": -1},
        {"sowing_delay_days": 366},
        {"irrigation_count": -1},
        {"irrigation_count": 101},
        {"soil_ph": -0.1},
        {"soil_ph": 14.1},
    ]

    for invalid in invalid_inputs:
        response = client.post(
            "/predict",
            json={**GOOD, **invalid}
        )
        assert response.status_code == 422

