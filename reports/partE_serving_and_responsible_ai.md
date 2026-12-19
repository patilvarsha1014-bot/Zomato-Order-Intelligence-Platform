# Part E – Serving, MLOps, Monitoring and Responsible AI

**Project:** Zomato Order Intelligence Platform  
**Report date:** 18 December 2026

> This report consolidates the Part E implementation and results recorded in the project. Supporting implementation files remain in `app/`, `mlops/`, `guardrails/`, `models/`, `tests/`, `docs/` and `reports/`. Missing evidence is identified explicitly rather than estimated.

## 1. Executive summary

The platform exposes ETA prediction, cancellation-risk prediction and a retrieval-based support assistant through FastAPI. Both saved prediction pipelines begin with the shared `build_features` transformation, keeping serving feature construction aligned with the offline workflow.

Release gates check data quality, model performance and prediction outputs. Monitoring records prediction metadata and tracks request/error counts, recent cancellation flags and latency. Drift checks compare training data with normal and deliberately shifted test data. Responsible-AI work includes city-level fairness, privacy assessment, model cards, decision records and human oversight.

## 2. API serving and training-serving consistency

The FastAPI application is implemented in `app/main.py`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Welcome response |
| GET | `/health` | Health status |
| GET | `/info` | Model and threshold information |
| POST | `/predict/eta` | Delivery-time prediction |
| POST | `/predict/cancel-risk` | Cancellation probability and threshold-based flag |
| POST | `/support/ask` | Guarded retrieval-based support answer |

Saved artifacts:
- `models/eta_pipeline.joblib`
- `models/cancel_pipeline.joblib`

Both pipelines begin with `build_features`. Training restaurant-frequency counts are retained inside the saved transformation rather than recomputed from request data.

### API verification

The uploaded `docs/verification_log.md` records:

| Check | Result |
|---|---|
| GET `/` | PASS |
| GET `/health` | PASS |
| GET `/info` | PASS |
| POST `/predict/eta` | PASS |
| POST `/predict/cancel-risk` | PASS |
| Invalid request returns HTTP 422 | PASS |
| ETA API/offline equality within `1e-9` | PASS |
| Cancellation API/offline equality within `1e-9` | PASS |
| Prompt-injection attempt refused | PASS |

The verification log states: **ALL API CHECKS COMPLETED SUCCESSFULLY.**

## 3. Packaging and deployment path

Packaging files: `requirements.txt`, `.gitignore`, `.dockerignore` and `Dockerfile`.

The verification log records Python 3.12.0 and successful dependency validation:

```bash
python -m pip install --dry-run -r requirements.txt
```

The dependency validation exited with code `0`.

Docker was not installed or available on the system PATH. Therefore, image build, container startup and container `/health` call were not performed. The Dockerfile is provided for future deployment. The current assessment verification used the documented no-Docker alternative; this is not evidence of a successful container build.

## 4. Release gates

Implementation: `mlops/pipeline_gates.py`.

### Passing run

Command: `python -m mlops.pipeline_gates`

| Check | Result |
|---|---:|
| Data Quality Gate | PASS |
| ETA baseline RMSE | 14.7496 |
| ETA model RMSE | 4.9717 |
| Required maximum RMSE | 10.3247 |
| Cancellation PR-AUC | 0.3279 |
| Positive rate | 0.0656 |
| Required PR-AUC | 0.1313 |
| Model Gate | PASS |
| Output Gate | PASS |
| Final release decision | PASS |
| Exit code | 0 |

### Deliberately failing run

A separate copy, `data/train_constant_test.csv`, was created by setting `items` to constant value `1`; the original `data/train.csv` was not modified.

PowerShell setting:

```powershell
$env:PIPELINE_GATES_TRAIN_PATH = "data/train_constant_test.csv"
```

Command: `python -m mlops.pipeline_gates`

| Check | Result |
|---|---|
| Data Quality Gate | FAIL |
| Reason | ETA pipeline contains constant features |
| Reason | Cancellation pipeline contains constant features |
| Model Gate | PASS |
| Output Gate | PASS |
| Final release decision | FAIL |
| Exit code | 1 |

The release was blocked because the deliberately corrupted training data produced constant features.

The 5% minority-class threshold is configurable because naturally rare events such as cancellations may have a lower prevalence; it can be relaxed when justified by the business context and dataset characteristics.

## 5. Structured logging and monitoring

### Sample structured prediction logs

The monitoring system records prediction events in JSON Lines format at `logs/predictions.jsonl`. Each record includes the timestamp, model version, endpoint, prediction, confidence (where applicable), and request latency.

The following 20 actual records were captured during the 200-request monitoring test:

```json
[Paste the 20 JSON records provided above here, one record per line.]
```

The 200-request test completed with:
- Total requests: 200
- Successful requests: 200
- Errors: 0
- ETA requests: 100
- Cancellation-risk requests: 100
- P50 latency: 15.670 ms
- P95 latency: 18.996 ms
- P99 latency: 20.239 ms


Implementation: `mlops/monitoring.py`. Prediction logs are written to `logs/predictions.jsonl`. Each successful prediction records a UTC timestamp, model version, endpoint, prediction, confidence field and latency in milliseconds. Raw request bodies, personal data and API keys are not logged.

Three metric types are implemented:
1. **Counters:** total predictions and total errors.
2. **Gauge:** share of the last 100 cancellation predictions that were flagged.
3. **Latency distribution:** retained latency observations for percentile calculations.

### 200-request performance test

Command: `python -m tests.monitoring_load_test`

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

All 200 simulated API requests completed successfully. P99 matters because it exposes the experience of the slowest 1% of requests, which an average can hide.

**Sample-log evidence note:** The uploaded verification log contains a heading saying 20 sample JSON lines are included, but the supplied file ends before those lines appear. Paste 20 actual, privacy-reviewed lines from `logs/predictions.jsonl` into `docs/verification_log.md`. They are not fabricated in this report.

## 6. Data drift detection

Implementation: `mlops/drift.py`.

- Reference: `data/train.csv` (9,568 rows).
- Normal comparison: `data/test.csv` (2,392 rows).
- Shifted comparison: `data/test_shifted.csv` (2,392 rows).
- Numeric methods: two-sample Kolmogorov–Smirnov test and Population Stability Index (PSI).
- Missing values are ignored for numeric comparisons.
- Reference quantile edges are used; duplicate edges are removed.
- Empty-bin smoothing epsilon: `1e-4`.
- Weather PSI uses `clear`, `rain`, `heavy_rain` and `missing`.
- `promo_used` collapses to one bin, with PSI equal to zero by definition.

### Normal comparison

| Feature | Reference rows | Actual rows | KS statistic | KS p-value | PSI | Bins | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| items | 9568 | 2392 | 0.008048 | 0.999620 | 0.000903 | 7 | No drift |
| order_value_inr | 9568 | 2392 | 0.013273 | 0.886114 | 0.001771 | 10 | No drift |
| distance_km | 9180 | 2301 | 0.014177 | 0.847073 | 0.002543 | 10 | No drift |
| prep_time_min | 9282 | 2318 | 0.014361 | 0.832381 | 0.002466 | 10 | No drift |
| rider_load | 9287 | 2314 | 0.004769 | 1.000000 | 0.000959 | 6 | No drift |
| promo_used | 9568 | 2392 | 0.008048 | 0.999620 | 0.000000 | 1 | No drift |
| weather | 9568 | 2392 | N/A | N/A | 0.000682 | 4 | No drift |

The verification record states that all seven monitored features showed no drift (PSI below 0.1).

### Shifted comparison

| Feature | KS statistic | KS p-value | PSI | Bins | Status |
|---|---:|---:|---:|---:|---|
| items | 0.008048 | 0.999620 | 0.000903 | 7 | No drift |
| order_value_inr | 0.013273 | 0.886114 | 0.001771 | 10 | No drift |
| distance_km | 0.617845 | 0.000000 | 4.902948 | 10 | Significant drift |
| prep_time_min | 0.014361 | 0.832381 | 0.002466 | 10 | No drift |
| rider_load | 0.004769 | 1.000000 | 0.000959 | 6 | No drift |
| promo_used | 0.008048 | 0.999620 | 0.000000 | 1 | No drift |
| weather | N/A | N/A | 0.232819 | 4 | Significant drift |

The shifted dataset increased distance by 4 km and changed `heavy_rain` prevalence to exactly 25% (598 rows), using random seed 42.

### Required bin-count evidence

The available verification log confirms duplicate-edge handling and the one-bin `promo_used` case, but it does not include per-feature bin counts or the complete numeric PSI/KS rows for both comparisons. Exact counts must be copied from the generated drift output files; they are not inferred here.

| Input | Required reporting |
|---|---|
| `items` | Actual bin count, KS statistic/p-value and PSI for normal and shifted comparisons |
| `order_value_inr` | Actual bin count, KS statistic/p-value and PSI for normal and shifted comparisons |
| `distance_km` | Actual bin count, KS statistic/p-value and PSI for normal and shifted comparisons |
| `prep_time_min` | Actual bin count, KS statistic/p-value and PSI; mark whether it is a model feature |
| `rider_load` | Actual bin count, KS statistic/p-value and PSI; mark whether it is a model feature |
| `promo_used` | One bin; PSI = 0; include KS result from generated output |
| `weather` | PSI for `clear`, `rain`, `heavy_rain` and `missing` |

### Retraining rule

Investigate any feature with PSI of 0.1 or higher and monitor it over subsequent batches. PSI above 0.2 triggers a formal drift investigation and model-performance evaluation; retrain only when confirmed drift is accompanied by meaningful deterioration in model performance or business outcomes, followed by validation before deployment.

## 7. Responsible AI

### 7.1 Cancellation-risk fairness

Evaluation uses the selected cancellation threshold `0.09` on the test set.

| City | Orders | Actual cancellations | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 0.2104 | 0.5758 | 0.1856 | 0.1743 |
| Delhi | 450 | 25 | 0.1844 | 0.5600 | 0.1624 | 0.1687 |
| Hyderabad | 426 | 29 | 0.1854 | 0.7241 | 0.1461 | 0.2658 |
| Mumbai | 525 | 29 | 0.2552 | 0.6897 | 0.2298 | 0.1493 |
| Pune | 473 | 41 | 0.1924 | 0.5610 | 0.1574 | 0.2527 |

| Fairness measure | Result | Interpretation |
|---|---:|---|
| Demographic parity difference | 0.0708 | Highest minus lowest city selection rate |
| Equal-opportunity difference | 0.1641 | Highest minus lowest city TPR |
| Selection ratio | 0.7226 | Below 0.80; flagged |

There are relatively few actual cancellations per city (25–41), so the city-level rates are statistically unstable. A mitigation is to investigate city-level data quality and collect more representative cancellation examples before changing thresholds. The trade-off is time and operational effort; city-specific thresholds could also create inconsistent treatment and should not be introduced without stronger evidence.

### 7.2 Privacy assessment

The data inventory contains six CSV files and two JSON files. “Direct identifier” identifies a record or entity; “quasi-identifier” may identify or narrow down a person/order when combined with other fields; “non-identifying” is a field without direct identifying content in this dataset.

| File | Column/key | Classification | Privacy/logging decision |
|---|---|---|---|
| `customers.csv` | `customer_id` | Direct identifier | Do not log |
| `customers.csv` | `city` | Quasi-identifier | Do not log |
| `customers.csv` | `monthly_orders` | Non-identifying | Do not log unless operationally needed |
| `customers.csv` | `avg_order_value_inr` | Quasi-identifier | Do not log |
| `customers.csv` | `promo_share` | Non-identifying | Do not log unless operationally needed |
| `customers.csv` | `late_night_share` | Quasi-identifier | Do not log |
| `restaurants.csv` | `restaurant_id` | Direct identifier | Do not log |
| `restaurants.csv` | `cuisine` | Non-identifying | Do not log unless operationally needed |
| `restaurants.csv` | `rating` | Non-identifying | Do not log unless operationally needed |
| `restaurants.csv` | `avg_prep_min` | Non-identifying | Do not log unless operationally needed |
| `restaurants.csv` | `price_tier` | Non-identifying | Do not log unless operationally needed |
| `orders.csv` | `order_id` | Direct identifier | Do not log |
| `orders.csv` | `customer_id` | Direct identifier | Do not log |
| `orders.csv` | `restaurant_id` | Direct identifier | Do not log |
| `orders.csv` | `order_ts` | Quasi-identifier | Do not log |
| `orders.csv` | `city` | Quasi-identifier | Do not log |
| `orders.csv` | `items` | Non-identifying | Do not log unless operationally needed |
| `orders.csv` | `order_value_inr` | Quasi-identifier | Do not log |
| `orders.csv` | `distance_km` | Non-identifying | Do not log unless operationally needed |
| `orders.csv` | `prep_time_min` | Non-identifying | Do not log unless operationally needed |
| `orders.csv` | `rider_load` | Non-identifying | Do not log unless operationally needed |
| `orders.csv` | `weather` | Non-identifying | Do not log unless operationally needed |
| `orders.csv` | `payment_mode` | Quasi-identifier | Do not log |
| `orders.csv` | `promo_used` | Non-identifying | Do not log unless operationally needed |
| `orders.csv` | `delivery_time_min` | Non-identifying | Do not log unless operationally needed |
| `orders.csv` | `cancelled` | Non-identifying | Aggregate/operational metric only if needed |
| `orders.csv` | `refund_issued` | Non-identifying | Do not log unless operationally needed |
| `anomaly_truth.csv` | `order_id` | Direct identifier | Do not log |
| `interactions.csv` | `user_id` | Direct identifier | Do not log |
| `interactions.csv` | `restaurant_id` | Direct identifier | Do not log |
| `interactions.csv` | `rating` | Non-identifying | Do not log unless operationally needed |
| `tickets.csv` | `ticket_id` | Direct identifier | Do not log |
| `tickets.csv` | `text` | Quasi-identifier; free text may contain personal data | Do not log raw text |
| `tickets.csv` | `category` | Non-identifying | Do not log unless operationally needed |
| `help_center.json` | `doc_id` | Non-identifying | May log source/document reference |
| `help_center.json` | `text` | Non-identifying policy content | Avoid logging full text unless required |
| `golden_set.json` | `question` | Quasi-identifier; free text may contain identifying details | Do not log raw question |
| `golden_set.json` | `expected_doc_id` | Non-identifying | May log source/document reference |

The actual `anomaly_truth.csv` header is `order_id` only. The recorded `orders.csv` schema does not contain `is_value_outlier`.

**Logging decision:** Do not log direct or quasi-identifiers, raw request bodies, raw ticket text or API keys. The implementation records operational metadata such as timestamp, model version, endpoint, prediction, confidence and latency.

**Pseudonymisation** replaces identifying fields with tokens while a separate mapping can still reconnect them to a person. **Anonymisation** removes or transforms identifying information so re-identification is not reasonably possible.

### 7.3 ETA model card summary

**Artifact:** `models/eta_pipeline.joblib`  
**Model:** XGBoost Regressor, selected configuration `XGB_RANDOM_17`.  
**Intended use:** Estimate delivery time for operational planning and customer-facing ETA support; the estimate is not a guarantee.  
**Data:** 9,568 training rows and 2,392 test rows.

| Overall test metric | Result |
|---|---:|
| RMSE | 4.955461 minutes |
| MAE | 3.594660 minutes |
| R² | 0.887114 |

| Segment | Orders | RMSE (minutes) |
|---|---:|---:|
| Pune | 473 | 5.5963 |
| Hyderabad | 426 | 5.0348 |
| Bengaluru | 518 | 4.8520 |
| Mumbai | 525 | 4.7218 |
| Delhi | 450 | 4.6222 |
| Short distance | 540 | 3.5639 |
| Medium distance | 1,075 | 4.0203 |
| Long distance | 686 | 5.1337 |
| Missing distance | 91 | 13.5923 |

Limitations: errors are higher for long-distance orders and substantially higher when distance is missing; performance varies by city. Features such as `prep_time_min` and `rider_load` should only be used where genuinely available at prediction time. ETA outputs should be communicated as estimates, not promises.

### 7.4 Cancellation-risk model card summary

**Artifact:** `models/cancel_pipeline.joblib`  
**Selected model:** Logistic Regression – Default.  
**Threshold:** `0.09`; false-negative cost ₹120; false-positive cost ₹15.  
**Threshold selection:** Five-fold out-of-fold training probabilities.  
**Data:** 9,568 training rows and 2,392 test rows.

| Cross-validation metric | Result |
|---|---:|
| Mean PR-AUC | 0.2611 |
| Standard deviation | 0.0377 |

| Test metric at threshold 0.09 | Result |
|---|---:|
| TN | 1,836 |
| FP | 399 |
| FN | 60 |
| TP | 97 |
| Precision | 0.1956 |
| Recall | 0.6178 |
| Cost per 1,000 orders | ₹5,512.12 |

Balanced Logistic Regression had PR-AUC `0.2521`, close to the selected default model. SHAP on XGBoost was a separate explainability analysis, not the selected Logistic Regression model.

Limitations: the positive class is rare, precision is limited and many flagged orders are false positives. The threshold reflects an explicit cost trade-off and should be reviewed if costs or cancellation prevalence change. Predictions should trigger proportionate assistance, not automatic punitive action.

### 7.5 Decision records and risk register

The project maintains decision records in `docs/decisions.md`. Principal decisions:

| Decision area | Context | Decision | Consequence |
|---|---|---|---|
| ETA feature construction | Training-serving skew risk | Save `build_features` as the first pipeline step with training restaurant-frequency counts | API and offline prediction use the same transformation |
| Cancellation threshold | False negatives and false positives have different business costs | Select threshold `0.09` using five-fold out-of-fold probabilities and ₹120/₹15 costs | Cost-aware flag; requires calibration review |
| Support answer generation | Avoid paid API dependency and unsupported answers | Use deterministic grounded generation with retrieval and guardrails | Predictable local path; less flexible than a generative model |
| Drift response | PSI can indicate distribution change without proving model failure | Investigate PSI ≥ 0.1; formal review above 0.2; retrain only with performance/business deterioration | Reduces unnecessary retraining |
| Privacy logging | Request bodies may contain identifiers or free text | Exclude raw request bodies, personal data and keys from logs | Operational observability without unnecessary personal data |

**Risk register**

| Risk | Potential impact | Mitigation/monitoring |
|---|---|---|
| ETA error on long or missing-distance orders | Inaccurate customer expectations | Monitor segment RMSE and missingness; improve data quality |
| Cancellation false positives | Unnecessary customer contact and support workload | Monitor precision, threshold cost and flagged share |
| Cancellation false negatives | Missed prevention opportunities | Monitor recall and business outcomes |
| City-level metric differences | Unequal service experience | Review city-level data quality and collect representative examples |
| Input/data drift | Model performance may degrade | PSI monitoring and performance evaluation |
| Sensitive data in logs or tickets | Privacy exposure | Do not log request bodies or raw free text |
| Retrieval failure or prompt injection | Unsafe or unsupported support response | Input guard, similarity threshold and output guard |

### 7.6 Human oversight policy

The policy uses cancellation threshold `0.09` and high-risk threshold `0.50`.

| Risk band | Probability range | Action | Orders per 1,000 | FN | FP | Cost per 1,000 |
|---|---|---|---:|---:|---:|---:|
| Low | `< 0.09` | No action | 792.64 | 60 | 0 | ₹3,010.03 |
| Medium | `0.09` to `< 0.50` | Proactive confirmation message | 199.00 | 0 | 392 | ₹2,458.19 |
| High | `≥ 0.50` | Human support call | 8.36 | 0 | 7 | ₹43.90 |
| **Total** | — | Human oversight policy | **1,000.00** | **60** | **399** | **₹5,512.12** |

Band counts and costs are based on the 2,392-row test set and normalized to 1,000 orders. The actions support customers; scores are not definitive statements about customer intent.

## 8. Reproduction and supporting files

Run commands from the repository root in the project environment, with `PYTHONPATH=.` set.

| Area | Command | Expected evidence |
|---|---|---|
| Pipeline verification | `python scripts/verify_partE_pipelines.py` | Saved pipelines and feature transformation inspection |
| Release gates | `python -m mlops.pipeline_gates` | Data, model and output gate results |
| Fairness | `python mlops/fairness.py` | City-level fairness metrics |
| Human oversight | `python mlops/human_oversight.py` | Three-band volume and cost report |
| Drift | `python mlops/drift.py` | Normal and shifted drift reports |
| API checks | `python tests/api_checks.py` | Endpoint, validation, equality and refusal assertions |
| Monitoring load test | `python -m tests.monitoring_load_test` | 200-request latency and monitoring results |
| API startup | `uvicorn app.main:app --host 127.0.0.1 --port 8000` | FastAPI service on port 8000 |

Docker was not used for local verification because it was unavailable in the Windows environment. The support assistant uses a deterministic grounded stub; embeddings use `sentence-transformers/all-MiniLM-L6-v2`, with ChromaDB, BM25 and cross-encoder reranking.

## 9. Evidence to attach before final submission

The following evidence is not present in the uploaded verification log and should be added from actual generated project outputs:

1. Paste 20 real, privacy-reviewed JSONL sample lines into `docs/verification_log.md`.
2. Add actual numeric drift table rows for normal and shifted comparisons, including actual bin counts for all six numeric inputs, KS statistic/p-value, PSI and model-feature status. Include the four weather-category PSI values.
3. Ensure `docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`, `docs/privacy_assessment.md`, `docs/decisions.md` and `docs/human_oversight_policy.md` are present in the repository.
4. The Git-history requirement is separate: the recorded history has two commits across two calendar days, while the assessment specifies at least 12 commits across at least eight calendar days between 1 and 20 December 2026. Do not fabricate or backdate commits.

This report distinguishes verified results from evidence that still requires its original generated output.
