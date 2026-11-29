# MP192 - Wheat Yield per Acre (Kochi)

**Group:** G124  **Problem:** MP192  **Faculty:** Pulkit Dwivedi  **Batch:** 60

| Enrolment no. | Name |
|---|---|
| S24CSEU1926 | AkshayAryaMaria |
| S24CSEU1884 | KrrishTaneja |
| S24CSEU1975 | DIVYANSHSOLANKI |
| S24CSEU1674 | Rudragupta |

Client: Kochi Kisan Producer Company. Goal: predict `yield_qtl_per_acre` (regression, metric MAE)
so the company can book trucks and storage before harvest.

## What is in the repo

| Path | What |
|---|---|
| `params.yaml` | all paths and settings (read by `src/mp192/config.py`) |
| `src/mp192/data_checks.py` | the seven data-problem checks |
| `src/mp192/cleaning.py` | cleaning rules (duplicates, leak, unit fix, stuck sensor) |
| `src/mp192/modeling.py`, `train.py` | scikit-learn pipelines, MLflow runs, registry, `@champion` |
| `src/mp192/monitor.py` | PSI per column and MAE per tehsil on `later.csv` |
| `src/mp192/retrain.py` | v2 on train + first 70% of later, promotion rule |
| `src/mp192/predict.py` | exports the champion to `models/model.joblib`, predicts the holdout |
| `src/mp192/findings.py` | writes `reports/findings.yaml` from the results |
| `app/main.py` | FastAPI service (`POST /predict`, `GET /health`, JSON logs) |
| `tests/` | pytest tests (no CSVs needed) |
| `Dockerfile`, `k8s/`, `.github/workflows/ci.yml` | container, Kubernetes, CI |
| `mlflow.db` | MLflow tracking + registry (SQLite) |

## Reproduce

```bash
pip install -r requirements.txt dvc
dvc pull                              # or place train.csv / later.csv in data/raw/
export PYTHONPATH=src
python -m mp192.pipeline              # checks -> v1 -> monitoring -> v2 -> holdout -> findings
pytest -q
uvicorn app.main:app --port 8000      # run the service
docker build -t mp192-api:1.0 . && docker run -p 8000:8000 mp192-api:1.0
kubectl apply -f k8s/
```

## Data problems found in `train.csv`

| Problem | Present | Detail |
|---|---|---|
| leaking_column | yes | `yield_from_mandi_receipt` (missing in holdout, corr 0.999 with target) |
| unit_mixup | yes | `fertilizer_kg` for Tehsil South is x1000 (grams instead of kg) |
| sentinel_value | no | - |
| duplicate_rows | yes | 40 extra copies |
| stuck_sensor | yes | `sowing_delay_days` = 11, 2026-04-20 to 2026-05-09 |
| target_typos | no | - |
| spelling_variants | no | - |


## API Endpoints

The project provides the following API endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks API service health |
| POST | `/predict` | Generates wheat yield predictions |

The API can be started locally using:

```bash
uvicorn app.main:app --port 8000
```

## Results

* v1 = ridge regression with a quadratic term in `farm_acres`, picked by MAE on the last 20% of cleaned train.
* Drift: `farm_acres` moved most (PSI 3.37): later farms are much bigger than any seen in training.
  Tehsil North is served worst (MAE 5.2): it has a level shift of about +5 q/acre after June.
* v2 = same model trained on train + first 70% of later with later rows weighted (weight chosen on
  the first 70% only). On the last 30%: MAE v1 2.069 -> v2 0.886 (57% lower), so **v2 is promoted** to `@champion`.
