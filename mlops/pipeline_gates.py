import sys
from pathlib import Path
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_squared_error,
    average_precision_score
)

# --------------------------------------------------
# PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = Path(
    os.environ.get(
        "PIPELINE_GATES_TRAIN_PATH",
        str(ROOT / "data" / "train.csv")
    )
)
TEST_PATH = ROOT / "data" / "test.csv"

ETA_MODEL_PATH = ROOT / "models" / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"

MINORITY_SHARE_THRESHOLD = 0.05

# --------------------------------------------------
# HELPER: PRINT GATE RESULTS
# --------------------------------------------------

def report_gate(name, passed, reasons):

    print(f"\n{name}")

    if passed:
        print("STATUS: PASS")
    else:
        print("STATUS: FAIL")

    for reason in reasons:
        print("-", reason)

    return passed


# --------------------------------------------------
# GATE 1: DATA QUALITY
# --------------------------------------------------

def data_quality_gate(train_df, eta_pipeline, cancel_pipeline):

    reasons = []

    # Target validation
    if "cancelled" not in train_df.columns:
        reasons.append("Missing cancelled target column.")
        return report_gate("DATA QUALITY GATE", False, reasons)

    target = train_df["cancelled"]

    if not set(target.dropna().unique()).issubset({0, 1}):
        reasons.append("Cancelled target must be binary (0 or 1).")

    if target.isna().any():
        reasons.append("Cancelled target contains missing values.")

    # Check minority class share
    if not target.isna().any() and target.nunique() == 2:

        minority_share = target.value_counts(normalize=True).min()

        if minority_share < MINORITY_SHARE_THRESHOLD:
            reasons.append(
                f"Minority share {minority_share:.4f} "
                f"is below {MINORITY_SHARE_THRESHOLD:.2f}."
            )

    # Prepare input features using Part B exclusions
    drop_columns = [
        "cancelled",
        "refund_issued",
        "delivery_time_min",
        "is_value_outlier",
        "order_id",
        "customer_id"
    ]

    X_train = train_df.drop(
        columns=drop_columns,
        errors="ignore"
    )

    # Transform through the saved preprocessing pipelines
    for name, pipeline in [
        ("ETA", eta_pipeline),
        ("Cancellation", cancel_pipeline)
    ]:

        try:
            transformed = pipeline[:-1].transform(X_train)

            if hasattr(transformed, "toarray"):
                transformed = transformed.toarray()

            transformed = np.asarray(transformed)

            if np.isnan(transformed).any():
                reasons.append(
                    f"{name} pipeline has missing values after imputation."
                )

            if np.isinf(transformed).any():
                reasons.append(
                    f"{name} pipeline contains infinite values."
                )

            expected_count = transformed.shape[1]

            actual_count = pipeline.named_steps[
                "model"
            ].n_features_in_

            if expected_count != actual_count:
                reasons.append(
                    f"{name} feature count mismatch: "
                    f"expected {actual_count}, got {expected_count}."
                )

            if np.any(np.ptp(transformed, axis=0) == 0):
                reasons.append(
                    f"{name} pipeline contains constant features."
                )

        except Exception as error:
            reasons.append(
                f"{name} preprocessing check failed: {error}"
            )

    if not reasons:
        reasons.append("All data-quality checks passed.")

    return report_gate(
        "DATA QUALITY GATE",
        not any(
            "failed" in reason.lower()
            or "missing" in reason.lower()
            or "below" in reason.lower()
            or "mismatch" in reason.lower()
            or "constant" in reason.lower()
            or "binary" in reason.lower()
            or "infinite" in reason.lower()
            for reason in reasons
        ),
        reasons
    )


# --------------------------------------------------
# GATE 2: MODEL PERFORMANCE
# --------------------------------------------------

def model_gate(
    eta_pipeline,
    cancel_pipeline,
    test_df,
    eta_baseline_rmse
):

    reasons = []

    # Prepare test inputs
    drop_columns = [
        "cancelled",
        "refund_issued",
        "delivery_time_min",
        "is_value_outlier",
        "order_id",
        "customer_id"
    ]

    X_test = test_df.drop(
        columns=drop_columns,
        errors="ignore"
    )

    # ETA performance
    y_eta = test_df["delivery_time_min"]

    eta_predictions = eta_pipeline.predict(X_test)

    eta_rmse = np.sqrt(
        mean_squared_error(y_eta, eta_predictions)
    )

    required_eta_rmse = eta_baseline_rmse * 0.70

    print("\nETA RMSE:", round(eta_rmse, 4))
    print("Required maximum RMSE:", round(required_eta_rmse, 4))

    if eta_rmse > required_eta_rmse:
        reasons.append(
            "ETA RMSE is not at least 30% below baseline."
        )

    # Cancellation performance
    y_cancel = test_df["cancelled"].astype(int)

    probabilities = cancel_pipeline.predict_proba(X_test)[:, 1]

    positive_rate = y_cancel.mean()

    pr_auc = average_precision_score(
        y_cancel,
        probabilities
    )

    print("Cancellation PR-AUC:", round(pr_auc, 4))
    print("Positive rate:", round(positive_rate, 4))
    print("Required PR-AUC:", round(2 * positive_rate, 4))

    if np.isnan(probabilities).any():
        reasons.append("Predicted cancellation probabilities contain NaN.")

    if pr_auc < 2 * positive_rate:
        reasons.append(
            "Cancellation PR-AUC is less than twice the positive rate."
        )

    if not reasons:
        reasons.append("All model-performance checks passed.")

    return report_gate(
        "MODEL GATE",
        not any(
            "not at least" in reason.lower()
            or "less than" in reason.lower()
            or "contain nan" in reason.lower()
            for reason in reasons
        ),
        reasons
    )


# --------------------------------------------------
# GATE 3: OUTPUT VALIDATION
# --------------------------------------------------

def output_gate(eta_predictions, cancel_labels):

    reasons = []

    if not np.isin(cancel_labels, [0, 1]).all():
        reasons.append(
            "Cancellation predictions contain labels other than 0 or 1."
        )

    if not np.isfinite(eta_predictions).all():
        reasons.append("ETA predictions contain NaN or infinite values.")

    elif (eta_predictions <= 0).any():
        reasons.append("ETA predictions must all be positive.")

    if not reasons:
        reasons.append("All prediction-output checks passed.")

    return report_gate(
        "OUTPUT GATE",
        not any(
            "other than" in reason.lower()
            or "must all be positive" in reason.lower()
            or "contain nan" in reason.lower()
            for reason in reasons
        ),
        reasons
    )


# --------------------------------------------------
# MAIN RELEASE-GATE EXECUTION
# --------------------------------------------------

def main():

    print("=" * 55)
    print("ZOMATO ORDER INTELLIGENCE - RELEASE GATES")
    print("=" * 55)

    # Load datasets
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    # Load saved pipelines
    eta_pipeline = joblib.load(ETA_MODEL_PATH)
    cancel_pipeline = joblib.load(CANCEL_MODEL_PATH)

    # Gate 1
    gate1 = data_quality_gate(
        train_df,
        eta_pipeline,
        cancel_pipeline
    )

    # Gate 2
    # Replace with the actual baseline RMSE from Part B.
    # Calculate baseline RMSE using the training-set mean
    y_train_eta = train_df["delivery_time_min"]
    y_test_eta = test_df["delivery_time_min"]

    baseline_predictions = np.full(
        len(y_test_eta),
        y_train_eta.mean()
    )

    ETA_BASELINE_RMSE = np.sqrt(
        mean_squared_error(y_test_eta, baseline_predictions)
    )

    print("\nETA BASELINE RMSE:", round(ETA_BASELINE_RMSE, 4))

    gate2 = model_gate(
        eta_pipeline,
        cancel_pipeline,
        test_df,
        ETA_BASELINE_RMSE
    )

    # Gate 3
    drop_columns = [
        "cancelled",
        "refund_issued",
        "delivery_time_min",
        "is_value_outlier",
        "order_id",
        "customer_id"
    ]

    X_test = test_df.drop(
        columns=drop_columns,
        errors="ignore"
    )

    eta_predictions = eta_pipeline.predict(X_test)

    cancel_labels = cancel_pipeline.predict(X_test)

    gate3 = output_gate(
        eta_predictions,
        cancel_labels
    )

    # Final result
    print("\n" + "=" * 55)

    all_passed = gate1 and gate2 and gate3

    if all_passed:
        print("RELEASE DECISION: PASS")
        sys.exit(0)

    print("RELEASE DECISION: FAIL")
    sys.exit(1)


if __name__ == "__main__":
    main()
