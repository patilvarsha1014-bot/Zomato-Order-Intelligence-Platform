from pathlib import Path
import sys
import json
import joblib
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

MODEL_PATH = PROJECT_ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = PROJECT_ROOT / "models" / "cancel_threshold.json"

TEST_PATHS = [
    PROJECT_ROOT / "data" / "test.csv",
    PROJECT_ROOT / "test.csv"
]

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# 2. Load model, threshold and test data
# --------------------------------------------------

print("Loading cancellation model...")

model = joblib.load(MODEL_PATH)

with open(THRESHOLD_PATH, "r") as file:
    threshold_config = json.load(file)

threshold = float(threshold_config["threshold"])

test_path = next(
    (path for path in TEST_PATHS if path.exists()),
    None
)

if test_path is None:
    raise FileNotFoundError(
        "test.csv not found. Place it inside the data folder."
    )

test_df = pd.read_csv(test_path)

print("Model loaded successfully.")
print("Test dataset shape:", test_df.shape)
print("Selected threshold:", threshold)


# --------------------------------------------------
# 3. Prepare test features
# --------------------------------------------------

target_column = "cancelled"

if target_column not in test_df.columns:
    raise ValueError("The cancelled column is missing.")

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

y_test = test_df[target_column].astype(int)

cities = test_df["city"].fillna("Unknown")


# --------------------------------------------------
# 4. Generate cancellation predictions
# --------------------------------------------------

print("\nGenerating predictions...")

probabilities = model.predict_proba(X_test)[:, 1]

predictions = (probabilities >= threshold).astype(int)

print("Predictions generated successfully.")


# --------------------------------------------------
# 5. Calculate fairness metrics by city
# --------------------------------------------------

results = []

for city in sorted(cities.unique()):

    mask = cities == city

    actual = y_test[mask].to_numpy()
    predicted = predictions[mask]

    total_orders = len(actual)

    TP = int(((actual == 1) & (predicted == 1)).sum())
    FP = int(((actual == 0) & (predicted == 1)).sum())
    TN = int(((actual == 0) & (predicted == 0)).sum())
    FN = int(((actual == 1) & (predicted == 0)).sum())

    actual_cancellations = TP + FN
    actual_non_cancellations = TN + FP

    selection_rate = predicted.mean()

    TPR = (
        TP / actual_cancellations
        if actual_cancellations > 0 else np.nan
    )

    FPR = (
        FP / actual_non_cancellations
        if actual_non_cancellations > 0 else np.nan
    )

    precision = (
        TP / (TP + FP)
        if (TP + FP) > 0 else np.nan
    )

    results.append({
        "city": city,
        "total_orders": total_orders,
        "actual_cancellations": actual_cancellations,
        "TP": TP,
        "FP": FP,
        "TN": TN,
        "FN": FN,
        "selection_rate": selection_rate,
        "TPR": TPR,
        "FPR": FPR,
        "precision": precision
    })


# --------------------------------------------------
# 6. Save city-wise fairness results
# --------------------------------------------------

fairness_df = pd.DataFrame(results)

fairness_path = REPORT_DIR / "fairness_by_city.csv"

fairness_df.to_csv(fairness_path, index=False)

print("\nCITY-WISE FAIRNESS RESULTS")
print(fairness_df.to_string(index=False))


# --------------------------------------------------
# 7. Calculate overall fairness metrics
# --------------------------------------------------

selection_rates = fairness_df["selection_rate"].dropna()
tpr_values = fairness_df["TPR"].dropna()

demographic_parity_difference = (
    selection_rates.max() - selection_rates.min()
    if len(selection_rates) > 0 else np.nan
)

equal_opportunity_difference = (
    tpr_values.max() - tpr_values.min()
    if len(tpr_values) > 0 else np.nan
)

selection_ratio = (
    selection_rates.min() / selection_rates.max()
    if len(selection_rates) > 0
    and selection_rates.max() > 0
    else np.nan
)

print("\nOVERALL FAIRNESS METRICS")

print(
    "Demographic Parity Difference:",
    demographic_parity_difference
)

print(
    "Equal Opportunity Difference:",
    equal_opportunity_difference
)

print(
    "Selection Ratio:",
    selection_ratio
)

if not np.isnan(selection_ratio):
    if selection_ratio < 0.80:
        print("Fairness screening: FLAGGED (below 0.80)")
    else:
        print("Fairness screening: PASSED (at least 0.80)")


# --------------------------------------------------
# 8. Generate fairness interpretation
# --------------------------------------------------

if not selection_rates.empty:
    highest_city = fairness_df.loc[
        fairness_df["selection_rate"].idxmax(), "city"
    ]

    lowest_city = fairness_df.loc[
        fairness_df["selection_rate"].idxmin(), "city"
    ]
else:
    highest_city = "Not available"
    lowest_city = "Not available"


summary = f"""
# Cancellation Risk Model - Fairness Evaluation

## Evaluation setup

- Evaluation dataset: Test set
- Total orders: {len(test_df)}
- Cancellation threshold: {threshold}
- Grouping variable: City

## Fairness metrics

| Metric | Result |
|---|---:|
| Demographic Parity Difference | {demographic_parity_difference:.4f} |
| Equal Opportunity Difference | {equal_opportunity_difference:.4f} |
| Selection Ratio | {selection_ratio:.4f} |

## Interpretation

- Highest selection rate city: {highest_city}
- Lowest selection rate city: {lowest_city}

A selection ratio below 0.80 is flagged for further fairness investigation.
This is a screening indicator, not proof of discrimination.

The number of actual cancellations in each city should be considered
when interpreting TPR because small positive sample sizes can make
the metric unstable.

## Proposed mitigation

Investigate differences in city-level data quality and cancellation
patterns. Collect more representative data and evaluate model errors
across cities before deployment.

Do not introduce city-specific thresholds without additional
validation, fairness review and business justification.

## Limitations

- Results describe this test dataset only.
- City-level metrics may be unstable because cancellation counts are small.
- Fairness metrics do not establish the cause of observed differences.
- The 0.80 selection-ratio rule is a screening guideline.
"""

summary_path = REPORT_DIR / "fairness_summary.md"

summary_path.write_text(summary, encoding="utf-8")


# --------------------------------------------------
# 9. Completion message
# --------------------------------------------------

print("\nFairness evaluation completed.")

print("Saved:", fairness_path)
print("Saved:", summary_path)
