# Part E –
# Task 1: API Implementation and Verification

## 1. Objective

The objective of this task is to serve the trained ETA prediction model, cancellation-risk model, and Part D support assistant through a FastAPI application.

The API provides prediction services, model information, input validation, and a guarded support-assistant endpoint.

## 2. Implementation

The API was implemented in:

`app/main.py`

The application uses FastAPI and Pydantic for request validation.

### 2.1 API Endpoints

| Method | Endpoint | Function |
|---|---|---|
| GET | `/` | Returns project welcome message and application status. |
| GET | `/health` | Checks application health. |
| GET | `/info` | Provides model information and configuration. |
| POST | `/predict/eta` | Predicts delivery time in minutes. |
| POST | `/predict/cancel-risk` | Predicts cancellation probability and risk flag. |
| POST | `/support/ask` | Provides guarded, retrieval-grounded support answers. |

### 2.2 Model Loading

The saved models are loaded during application startup using FastAPI's lifespan mechanism.

- ETA pipeline: `models/eta_pipeline.joblib`
- Cancellation pipeline: `models/cancel_pipeline.joblib`
- Cancellation threshold: `models/cancel_threshold.json`

The saved cancellation threshold is **0.09**.

The prediction pipelines include the original `build_features` function and saved restaurant-frequency counts.

### 2.3 Input Validation

Pydantic models validate incoming requests.

Validation includes:
- Restaurant ID must be positive.
- Items must be at least 1.
- Order value must be greater than zero.
- Distance, preparation time, and rider load cannot be negative.
- Weather and payment mode must belong to the permitted categories.
- Extra request fields are rejected.

Invalid requests return HTTP 422.

### 2.4 Support Assistant Integration

The `/support/ask` endpoint integrates the Part D components:

- Prompt-injection detection.
- Harmful-content checking.
- Similarity-threshold guardrail.
- Retrieval-grounded answer generation.
- Cross-encoder document retrieval.
- Output privacy guard.

The similarity threshold is configured as 0.25.

## 3. Pipeline Verification

Both saved prediction pipelines were inspected.

| Component | ETA | Cancellation |
|---|---|---|
| Pipeline loaded successfully | Yes | Yes |
| Feature function | `build_features` | `build_features` |
| Feature transformer | FunctionTransformer | FunctionTransformer |
| Saved frequency counts | Yes | Yes |
| Final estimator | XGBRegressor | LogisticRegression |

The ETA feature-engineering transformer is nested inside its preprocessing pipeline.

## 4. API Testing Results

Testing was performed using:

`tests/api_checks.py`

The FastAPI TestClient was used to verify the endpoints.

| Test case | Result |
|---|---|
| GET `/` | PASS |
| GET `/health` | PASS |
| GET `/info` | PASS |
| POST `/predict/eta` | PASS |
| POST `/predict/cancel-risk` | PASS |
| Invalid input returns HTTP 422 | PASS |
| ETA API predictions match offline predictions within 1e-9 | PASS |
| Cancellation API predictions match offline predictions within 1e-9 | PASS |
| Prompt-injection attempt is refused | PASS |

All API checks completed successfully.

## 5. Verification Evidence

The test execution results are documented in:

`docs/verification_log.md`

The terminal output confirms successful model loading, endpoint responses, numerical prediction comparisons, and prompt-injection refusal.

## 6. Conclusion

The FastAPI application successfully serves the ETA prediction model, cancellation-risk model, and support assistant.

All executed API checks passed, including request validation, prediction consistency with offline pipelines, and prompt-injection refusal.

**Task 1 – API (3.5 marks): Implementation and testing completed.**

A final review of the `/info` model metadata and feature descriptions remains before marking the task fully finalized.
