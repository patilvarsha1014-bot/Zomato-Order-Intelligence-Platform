# Zomato Order Intelligence Platform

An end-to-end machine learning and MLOps project for food-delivery operations. The platform combines delivery-time prediction, cancellation-risk prediction, customer segmentation, a retrieval-based support assistant, API serving, monitoring, drift detection and responsible AI evaluation.

## 1. Project Overview

The project is divided into five parts.

| Part | Description |
|---|---|
| Part A | Data generation, cleaning, preprocessing, statistical audit and exploratory analysis |
| Part B | ETA prediction and cancellation-risk modelling |
| Part C | Customer segmentation, profiling and anomaly detection |
| Part D | Support assistant, retrieval strategies and input/output guardrails |
| Part E | API, packaging, release gates, monitoring, drift detection and responsible AI |

### Main Models

**ETA Prediction**
- Model: XGBoost Regressor
- Test RMSE: approximately 4.96 minutes
- Test MAE: approximately 3.59 minutes
- Test R²: approximately 0.887

**Cancellation-Risk Prediction**
- Model: Logistic Regression
- Selected threshold: 0.09
- False-negative cost: ₹120
- False-positive cost: ₹15

**Support Assistant**
- Dense retrieval
- BM25 keyword retrieval
- Hybrid retrieval using reciprocal rank fusion
- Cross-encoder reranking
- Deterministic grounded answer generation

## 2. Project Structure

```text
Cap_Project/
│
├── app/
│   ├── main.py
│   ├── rag_answer.py
│   └── ticket_triage.py
│
├── data/
│   ├── generate_data.py
│   ├── orders.csv
│   ├── restaurants.csv
│   ├── customers.csv
│   ├── anomaly_truth.csv
│   ├── interactions.csv
│   ├── tickets.csv
│   ├── help_center.json
│   └── golden_set.json
│
├── docs/
│   ├── model_card_eta.md
│   ├── model_card_cancel_risk.md
│   ├── privacy_assessment.md
│   ├── decisions.md
│   ├── human_oversight_policy.md
│   └── verification_log.md
│
├── guardrails/
│   ├── input_guard.py
│   └── output_guard.py
│
├── mlops/
│   ├── drift.py
│   ├── fairness.py
│   ├── human_oversight.py
│   ├── monitoring.py
│   └── pipeline_gates.py
│
├── models/
│   ├── eta_pipeline.joblib
│   ├── cancel_pipeline.joblib
│   └── cancel_threshold.json
│
├── prompts/
│
├── reports/
│
├── scripts/
│   ├── partA_clean_and_audit.py
│   ├── partB_eta.py
│   ├── partB_cancel.py
│   ├── partC_customer_intelligence.py
│   ├── partD_build_index.py
│   └── verify_partE_pipelines.py
│
├── src/
│   ├── analysis.py
│   ├── cleaning.py
│   ├── features.py
│   └── preprocessing.py
│
├── tests/
│   ├── api_checks.py
│   └── monitoring_load_test.py
│
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

Additional generated files, reports and evaluation scripts are maintained in their respective folders.

## 3. Environment Setup

Python 3.12 is used for the project.

Create and activate a virtual environment.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Expected result: All required project dependencies are installed successfully.

Run all project commands from the repository root.

For Python module execution, set:

**Windows PowerShell**
```powershell
$env:PYTHONPATH = "."
```

**Linux/macOS**
```bash
export PYTHONPATH=.
```

## 4. Reproduction Workflow

Execute the project stages in order.

### Step 1: Generate datasets

```bash
python data/generate_data.py
```

Expected result: Generated CSV and JSON datasets are available in `data/`.

### Step 2: Data cleaning and audit

```bash
python -m scripts.partA_clean_and_audit
```

Expected result: Cleaned dataset and `reports/partA_data_audit.md` are generated.

### Step 3: ETA and cancellation modelling

Run the following commands from the repository root in the project environment.

**ETA model training and evaluation**

```bash
python scripts/partB_eta.py
```
Expected result: ETA modelling and evaluation outputs are generated.

**Cancellation-risk model training and evaluation**

```bash
python scripts/partB_cancel.py
```
Expected result: Cancellation-risk modelling and evaluation outputs are generated.

**Final ETA evaluation**

```bash
python scripts/partB_eta_final_evaluation.py
```
Expected result: Final ETA model evaluation metrics are generated.

**Neural-network challenger**

```bash
python scripts/partB_neural_challenger.py
```
Expected result: Neural-network challenger training and evaluation results are generated.

Note: Run these scripts only when their required input datasets and intermediate artifacts are available.

### Step 4: Customer intelligence

```bash
python scripts/partC_customer_intelligence.py
```

Expected result: Customer segmentation profiles, PCA results and anomaly evaluation reports.

### Step 5: Support assistant retrieval index

```bash
python scripts/partD_build_index.py
```

Expected result: Persistent ChromaDB retrieval index is created under `models/partD_chroma/`.

### Step 6: Part E pipeline verification

```bash
python scripts/verify_partE_pipelines.py
```

Expected result: Saved ETA and cancellation pipelines are loaded and their preprocessing and estimator components are displayed.

### Step 7: Fairness evaluation

```bash
python mlops/fairness.py
```

Expected result: City-level fairness metrics and fairness summary are generated.

### Step 8: Human oversight evaluation

```bash
python mlops/human_oversight.py
```

Expected result: Risk-band counts and cost evaluation are generated in `reports/human_oversight_bands.csv`.

### Step 9: Drift evaluation

```bash
python mlops/drift.py
```

Expected result: PSI-based drift evaluation reports are generated.

### Step 10: API tests

With the API running, execute:

```bash
python tests/api_checks.py
```

Expected result: API endpoint and validation checks are executed.

### Step 11: Monitoring load test

```bash
python tests/monitoring_load_test.py
```

Expected result: Monitoring load-test metrics and request results are reported.

**Note:** Run evaluation scripts using the project environment and the required input datasets and saved model artifacts. Some experiments require previously generated files.

## 5. Free-Path and Deployment Choices

The project uses locally executable components and avoids paid model APIs.

| Component | Implementation |
|---|---|
| ETA model | Saved XGBoost pipeline |
| Cancellation model | Saved Logistic Regression pipeline |
| Answer generation | Deterministic grounded stub |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector database | ChromaDB persistent client |
| Keyword retrieval | BM25 |
| Reranking | Cross-encoder |
| API | FastAPI |
| Server | Uvicorn |
| Containerization | Dockerfile provided; Docker not used for local verification |

The support assistant uses a deterministic stub to produce grounded answers from retrieved policy documents. It does not require a paid generative AI API.

The embedding and reranking models are obtained through the Sentence Transformers library and may require an initial model download.

Docker was not used because of the local Windows virtualization limitation. The Python installation and API verification path was used instead.

## 6. Running the API

Ensure the following files exist:

```text
models/eta_pipeline.joblib
models/cancel_pipeline.joblib
models/cancel_threshold.json
```

Activate the virtual environment and install dependencies.

Set the Python path:

```powershell
$env:PYTHONPATH = "."
```

Start the API from the repository root:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Expected result: Uvicorn starts the FastAPI application on port 8000 and loads the saved prediction models.

### Available Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API welcome and version information |
| GET | `/health` | Health check |
| GET | `/info` | Model and project information |
| POST | `/predict/eta` | Delivery-time prediction |
| POST | `/predict/cancel-risk` | Cancellation-risk prediction |
| POST | `/support/ask` | Retrieval-based support response |
| GET | `/monitoring/metrics` | Prediction counts, errors and latency metrics |

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

Health check:

```text
http://127.0.0.1:8000/health
```

Expected health response:

```json
{
  "status": "ok"
}
```

Stop the server using `Ctrl+C`.

## 7. Monitoring and Responsible AI

The platform includes:

- API request and error monitoring.
- Latency tracking and JSONL prediction logs.
- PSI-based data drift detection.
- City-level fairness evaluation.
- Privacy and identifier classification.
- ETA and cancellation model cards.
- Human oversight risk bands.
- Decision records and risk register.

Cancellation-risk decisions use three operational bands:

| Risk band | Threshold | Action |
|---|---|---|
| Low | Below 0.09 | No action |
| Medium | 0.09 to below 0.50 | Proactive confirmation message |
| High | 0.50 or above | Human support call |

These actions support human oversight rather than fully automated customer decisions.

## 8. Reproducibility Notes

- Run commands from the repository root.
- Use the pinned dependencies in `requirements.txt`.
- Set `PYTHONPATH=.` before executing module-based commands.
- Keep model artifacts and threshold configuration consistent with the saved pipelines.
- Generate datasets before running downstream workflows.
- Do not commit environment secrets, prediction logs, Python caches or local ChromaDB storage.
- Keep unmerged experiments outside the main branch.

## 9. Project Objective

The Zomato Order Intelligence Platform demonstrates a complete applied machine learning workflow, from data preparation and predictive modelling to retrieval-based support, API serving, monitoring, drift detection and responsible AI practices.
