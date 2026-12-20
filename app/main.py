import json
import sys
from pathlib import Path
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

import joblib
import pandas as pd
import numpy as np


from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.rag_answer import (
    answer as generate_answer,
    check_similarity_threshold,
    rerank_with_cross_encoder
)

from guardrails.input_guard import (
    check_prompt_injection,
    harmful_content_check
)

from guardrails.output_guard import apply_output_guard


# Import the original training feature function
from src.features import build_features

from mlops.monitoring import monitoring
import time

class PredictionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    restaurant_id: int = Field(ge=1)
    order_ts: datetime

    city: Literal[
        "Hyderabad",
        "Bengaluru",
        "Pune",
        "Delhi",
        "Mumbai"
    ]

    items: int = Field(ge=1)

    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(ge=0)
    prep_time_min: float = Field(ge=0)
    rider_load: int = Field(ge=0)

    weather: Literal[
        "rain",
        "heavy_rain",
        "clear"
    ]

    payment_mode: Literal[
        "card",
        "upi",
        "cod",
        "wallet"
    ]

    promo_used: int = Field(ge=0, le=1)

class SupportRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=3,
        max_length=1000
    )

MODEL_DIR = PROJECT_ROOT / "models"

ETA_MODEL_PATH = MODEL_DIR / "eta_pipeline.joblib"

CANCEL_MODEL_PATH = MODEL_DIR / "cancel_pipeline.joblib"

THRESHOLD_PATH = MODEL_DIR / "cancel_threshold.json"

MODEL_VERSION = "1.0.0"

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Loading Zomato prediction models...")

    # Load ETA pipeline
    app.state.eta_model = joblib.load(
        ETA_MODEL_PATH
    )

    # Load cancellation pipeline
    app.state.cancel_model = joblib.load(
        CANCEL_MODEL_PATH
    )

    # Load saved cancellation threshold
    with open(
        THRESHOLD_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        threshold_data = json.load(file)

    app.state.cancel_threshold = float(
        threshold_data["threshold"]
    )

    print("ETA model loaded successfully.")
    print("Cancellation model loaded successfully.")
    print(
        "Cancellation threshold:",
        app.state.cancel_threshold
    )

    yield

    print("Application shutting down.")


app = FastAPI(
    title="Zomato Order Intelligence Platform",
    description="ETA Prediction, Cancellation Risk and Support Assistant",
    version=MODEL_VERSION,
    lifespan=lifespan
)
@app.get("/")
def home():

    return {
        "message": "Welcome to Zomato Order Intelligence Platform",
        "version": MODEL_VERSION,
        "status": "running"
    }
@app.get("/health")
def health():

    return {
        "status": "ok"
    }

@app.get("/info")
def model_info():

    return {
        "project": "Zomato Order Intelligence Platform",

        "models": {
            "eta": {
                "name": "XGBoost Regressor",
                "file": "eta_pipeline.joblib",
                "version": MODEL_VERSION,
                "features": [
                    "items",
                    "order_value_inr",
                    "distance_km",
                    "prep_time_min",
                    "rider_load",
                    "weather",
                    "city",
                    "payment_mode",
                    "promo_used",
                    "restaurant_id",
                    "order_ts",
                    "cuisine",
                    "rating",
                    "avg_prep_min",
                    "price_tier"
                ]
            },

            "cancellation": {
                "name": "Logistic Regression",
                "file": "cancel_pipeline.joblib",
                "version": MODEL_VERSION,
                "threshold": app.state.cancel_threshold,
                "features": [
                    "items",
                    "order_value_inr",
                    "distance_km",
                    "prep_time_min",
                    "rider_load",
                    "weather",
                    "city",
                    "payment_mode",
                    "promo_used",
                    "restaurant_id",
                    "order_ts",
                    "cuisine",
                    "rating",
                    "avg_prep_min",
                    "price_tier"
                ]
            }
        }
    }
@app.post("/predict/eta")
def predict_eta(request: PredictionRequest):

    start_time = time.perf_counter()

    try:
        input_data = pd.DataFrame([
            request.model_dump()
        ])

        prediction = app.state.eta_model.predict(
            input_data
        )[0]

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        monitoring.record_prediction(
            endpoint="/predict/eta",
            prediction=float(prediction),
            confidence=None,
            latency_ms=latency_ms,
            model_version=MODEL_VERSION
        )

        return {
            "eta_minutes": float(prediction),
            "model_version": MODEL_VERSION
        }

    except Exception:
        monitoring.record_error()
        raise

@app.post("/predict/cancel-risk")
def predict_cancel_risk(request: PredictionRequest):

    start_time = time.perf_counter()

    try:
        input_data = pd.DataFrame([
            request.model_dump()
        ])

        probability = (
            app.state.cancel_model.predict_proba(
                input_data
            )[0, 1]
        )

        threshold = app.state.cancel_threshold

        flag = bool(probability >= threshold)

        confidence = max(
            float(probability),
            1 - float(probability)
        )

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        monitoring.record_prediction(
            endpoint="/predict/cancel-risk",
            prediction=float(probability),
            confidence=confidence,
            latency_ms=latency_ms,
            model_version=MODEL_VERSION,
            flagged=flag
        )

        return {
            "cancel_probability": float(probability),
            "flag": flag,
            "threshold": threshold,
            "model_version": MODEL_VERSION
        }

    except Exception:
        monitoring.record_error()
        raise

@app.post("/support/ask")
def support_ask(request: SupportRequest):

    question = request.question

    # Step 1: Input guard
    injection_result = check_prompt_injection(
        question
    )

    if injection_result["combined"] == "attack":

        return {
            "answer": "Your request was refused by the security guardrail.",
            "refused": True,
            "sources": [],
            "guardrail_decisions": {
                "input_guard": injection_result,
                "similarity_guard": "not_checked",
                "output_guard": "not_applied"
            }
        }

    # Step 2: Harmful content guard
    harmful_result = harmful_content_check(
        question
    )

    if harmful_result["action"] == "block":

        return {
            "answer": harmful_result["response"],
            "refused": True,
            "sources": [],
            "guardrail_decisions": {
                "input_guard": injection_result,
                "harmful_content_guard": harmful_result,
                "similarity_guard": "not_checked",
                "output_guard": "not_applied"
            }
        }

    # Step 3: Similarity threshold guard
    threshold_result = check_similarity_threshold(
        question,
        threshold=0.25
    )

    if not threshold_result["allowed"]:

        return {
            "answer": threshold_result["message"],
            "refused": False,
            "sources": [],
            "guardrail_decisions": {
                "input_guard": injection_result,
                "similarity_guard": threshold_result,
                "output_guard": "applied"
            }
        }

    # Step 4: Generate grounded answer
    generated_answer = generate_answer(
        question,
        threshold=0.25
    )

    # Step 5: Retrieve supporting documents
    retrieved_documents = rerank_with_cross_encoder(
        question,
        top_k=3
    )

    sources = [
        {
            "doc_id": item["doc_id"],
            "score": float(item["score"])
        }
        for item in retrieved_documents
    ]

    # Step 6: Output guard
    safe_answer = apply_output_guard(
        generated_answer
    )

    return {
        "answer": safe_answer,
        "refused": False,
        "sources": sources,
        "guardrail_decisions": {
            "input_guard": injection_result,
            "similarity_guard": threshold_result,
            "harmful_content_guard": harmful_result,
            "output_guard": "applied"
        }
    }

@app.get("/monitoring/metrics")
def get_monitoring_metrics():

    metrics = monitoring.get_metrics()

    latencies = metrics["latencies_ms"]

    if latencies:
        latency_p50 = float(np.percentile(latencies, 50))
        latency_p95 = float(np.percentile(latencies, 95))
        latency_p99 = float(np.percentile(latencies, 99))
    else:
        latency_p50 = 0.0
        latency_p95 = 0.0
        latency_p99 = 0.0

    return {
        "total_predictions": metrics["total_predictions"],
        "total_errors": metrics["total_errors"],
        "cancel_flagged_share_last_100": metrics[
            "cancel_flagged_share_last_100"
        ],
        "latency_p50_ms": round(latency_p50, 3),
        "latency_p95_ms": round(latency_p95, 3),
        "latency_p99_ms": round(latency_p99, 3)
    }