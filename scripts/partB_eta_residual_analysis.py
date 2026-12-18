import pandas as pd
import numpy as np
import joblib

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from partB_eta import prepare_eta_data

# Load the saved final pipeline
MODEL_PATH = PROJECT_ROOT / "models" / "eta_pipeline.joblib"
final_pipeline = joblib.load(MODEL_PATH)

# Load the existing test data
X_train, X_test, y_train, y_test, _ = prepare_eta_data()

# Generate predictions using the selected final model
predictions = final_pipeline.predict(X_test)

# Create results DataFrame
results = pd.DataFrame({
    "actual": y_test.values,
    "predicted": predictions,
    "distance_km": X_test["distance_km"].values,
    "city": X_test["city"].values
})

# Calculate residuals: actual minus predicted
results["residual"] = (
    results["actual"] - results["predicted"]
)

# Calculate squared errors
results["squared_error"] = results["residual"] ** 2

print("\nOVERALL TEST RESIDUAL ANALYSIS")
print("Residual mean:", results["residual"].mean())
print("Residual standard deviation:", results["residual"].std())
print("Test orders:", len(results))
print(
    "Missing distance orders:",
    results["distance_km"].isna().sum()
)

# Distance bands
results["distance_band"] = pd.cut(
    results["distance_km"],
    bins=[-np.inf, 2, 5, np.inf],
    labels=["short", "medium", "long"]
)

# Function to calculate segment metrics
def calculate_metrics(group):
    return pd.Series({
        "orders": len(group),
        "RMSE": np.sqrt(group["squared_error"].mean()),
        "Residual_STD": group["residual"].std()
    })

# RMSE by distance band
distance_results = (
    results.dropna(subset=["distance_km"])
    .groupby("distance_band", observed=False)
    .apply(calculate_metrics)
)

print("\nRMSE BY DISTANCE BAND")
print("Short: distance <= 2 km")
print("Medium: 2 km < distance <= 5 km")
print("Long: distance > 5 km")
print(distance_results.round(4))

# Separate missing-distance group
missing_distance = results[
    results["distance_km"].isna()
]

print("\nDISTANCE MISSING")
print(calculate_metrics(missing_distance).round(4))

# RMSE by city

city_results = (
    results.groupby("city")
    .apply(calculate_metrics)
    .sort_values("RMSE", ascending=False)
)

print("\nRMSE BY CITY")
print(city_results.round(4))
