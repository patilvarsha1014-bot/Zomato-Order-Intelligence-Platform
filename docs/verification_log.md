# Part E – API Verification Log

**Project:** Zomato Order Intelligence Platform
**Date:** 18 December 2026
**Test file:** `tests/api_checks.py`
**Framework:** FastAPI TestClient

## Verification Results

| Test | Result |
|---|---|
| GET `/` | PASS |
| GET `/health` | PASS |
| GET `/info` | PASS |
| POST `/predict/eta` | PASS |
| POST `/predict/cancel-risk` | PASS |
| Invalid input validation (HTTP 422) | PASS |
| ETA API vs offline pipeline (tolerance 1e-9) | PASS |
| Cancellation API vs offline pipeline (tolerance 1e-9) | PASS |
| Prompt-injection refusal | PASS |

## Model Loading

- ETA model loaded successfully.
- Cancellation model loaded successfully.
- Saved cancellation threshold: 0.09.
- Part D RAG models and BM25 index loaded successfully.

## Final Result

ALL API CHECKS COMPLETED SUCCESSFULLY.

Both prediction endpoints produced results matching their corresponding offline pipelines within the required numerical tolerance.

## Packaging Verification

- Python version: 3.12.0
- Docker availability: Docker is not installed or available in the system PATH.
- Dependency validation command: `python -m pip install --dry-run -r requirements.txt`
- Result: Successful; exit code 0.
- Packaging files created: `requirements.txt`, `.gitignore`, `.dockerignore`, and `Dockerfile`.
- Docker image build and container health check: Not performed because Docker is unavailable.

The Dockerfile is provided for future container deployment. The project uses the documented no-Docker alternative for the current assessment environment.

## Release Gates – Passing Run

Command:
`python -m mlops.pipeline_gates`

Results:
- Data Quality Gate: PASS
- ETA Baseline RMSE: 14.7496
- ETA Model RMSE: 4.9717
- Required Maximum RMSE: 10.3247
- Cancellation PR-AUC: 0.3279
- Positive Rate: 0.0656
- Required PR-AUC: 0.1313
- Model Gate: PASS
- Output Gate: PASS
- Final Release Decision: PASS
- Exit code: 0

## Release Gates – Deliberately Failing Run

A separate copy of the training dataset was created at `data/train_constant_test.csv`. The `items` feature was changed to a constant value of 1 in every row. The original `data/train.csv` was not modified.

Command:
`$env:PIPELINE_GATES_TRAIN_PATH = "data/train_constant_test.csv"`

`python -m mlops.pipeline_gates`

Results:
- Data Quality Gate: FAIL
- Reason: ETA pipeline contains constant features.
- Reason: Cancellation pipeline contains constant features.
- Model Gate: PASS
- Output Gate: PASS
- Final Release Decision: FAIL
- Exit code: 1

The release was correctly blocked because the deliberately corrupted training data produced constant features.

### Configurable Minority-Class Threshold

The 5% minority-class threshold is configurable because naturally rare events, such as order cancellations, may have a lower prevalence; the threshold can therefore be relaxed when justified by the business context and dataset characteristics.

## Part E – Task 4: Structured Logging and Metrics

### Implementation

- Structured logging implemented in `mlops/monitoring.py`.
- Prediction logs saved to `logs/predictions.jsonl`.
- Each successful prediction records a UTC timestamp, model version, endpoint, prediction, confidence field and latency in milliseconds.
- Raw request bodies, personal data and API keys are not logged.
- Counter implemented for total predictions and total errors.
- Gauge implemented for the share of the last 100 cancellation predictions flagged.
- Latency distribution maintained for percentile calculations.

### 200-Request Performance Test

Command:

`python -m tests.monitoring_load_test`

Results:

| Metric | Result |
|---|---:|
| Total requests | 200 |
| ETA requests | 100 |
| Cancellation requests | 100 |
| Total errors | 0 |
| JSON log entries | 200 |
| Cancellation flagged share | 0.0000 |
| P50 latency | 18.648 ms |
| P95 latency | 23.015 ms |
| P99 latency | 31.409 ms |

All 200 simulated API requests completed successfully.

P99 latency is important because it reveals the experience of the slowest 1% of requests, which an average can hide.

### Sample Prediction Logs

The 20 sample JSON log lines from `logs/predictions.jsonl` are included below.

## Part E – Task 5: Drift Detection

### Implementation

Implemented drift detection in `mlops/drift.py`.

Reference dataset: `data/train.csv` (9,568 rows).

Normal comparison: `data/test.csv` (2,392 rows).

Shifted comparison: `data/test_shifted.csv` (2,392 rows).

### Methods

- Two-sample Kolmogorov–Smirnov test for six numeric inputs.
- Population Stability Index (PSI) using reference quantile bins.
- Duplicate quantile edges removed.
- Empty-bin smoothing epsilon: 1e-4.
- Weather PSI calculated across clear, rain, heavy_rain and missing categories.
- Missing values ignored for numeric comparisons and treated as a separate weather category.
- `promo_used` uses one bin with PSI = 0.

### Normal Dataset Results

All seven monitored features showed no drift (PSI below 0.1).

### Shifted Dataset Results

- Distance PSI: 4.902948 – Significant drift.
- Weather PSI: 0.232819 – Significant drift.
- All other monitored features: No drift.

The shifted dataset increased distance by 4 km and changed heavy_rain prevalence to exactly 25% (598 rows), using random seed 42.

### Retraining Rule

We will investigate any feature with PSI of 0.1 or higher and monitor it over subsequent data batches; a PSI above 0.2 triggers a formal drift investigation and model-performance evaluation. We will retrain only when confirmed drift is accompanied by meaningful deterioration in model performance or business outcomes, followed by validation before deployment.
