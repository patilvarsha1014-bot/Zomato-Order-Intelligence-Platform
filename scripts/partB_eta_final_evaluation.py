import pandas as pd
import numpy as np
import json
import hashlib

from pathlib import Path
import sys


from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor
from sklearn.base import clone
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from partB_eta import prepare_eta_data

# Project paths
TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
EXPERIMENT_PATH = PROJECT_ROOT / "experiments" / "experiment_log.csv"

# Load experiment log
experiment_df = pd.read_csv(EXPERIMENT_PATH)

# Check whether final evaluation has already been performed
if (experiment_df["run_id"] == "FINAL").any():
    raise RuntimeError(
        "FINAL evaluation already exists. Do not evaluate the test set again."
    )

# Select the best XGBoost configuration
selected_row = experiment_df.loc[
    experiment_df["run_id"] == "XGB_RANDOM_17"
].iloc[0]

# Load selected parameters
selected_params = json.loads(selected_row["params_json"])

# Remove Pipeline parameter prefix
xgb_params = {
    key.replace("model__", ""): value
    for key, value in selected_params.items()
}

# Retrieve validation RMSE from the existing experiment
final_val_rmse = float(selected_row["val_rmse"])

# Calculate dataset hash
with open(TRAIN_PATH, "rb") as file:
    data_version = hashlib.sha256(file.read()).hexdigest()

print("SELECTED FINAL MODEL")
print("Run ID:", selected_row["run_id"])
print("Parameters:", xgb_params)
print("CV RMSE:", selected_row["cv_rmse_mean"])
print("Validation RMSE:", final_val_rmse)
print("Data version:", data_version)

# Verify dataset version consistency
assert (
    experiment_df["data_version"] == data_version
).all(), "Dataset hash mismatch!"

# Verify selected experiment
assert selected_row["model"] == "XGBoost"
assert selected_row["run_id"] == "XGB_RANDOM_17"

print("\nVERIFICATION")
print("Dataset hash matches all experiment rows: True")
print("Selected model: XGBoost")
print("Selected run: XGB_RANDOM_17")
print("Validation RMSE:", final_val_rmse)
print("Test evaluation: NOT PERFORMED")

# Load complete training and test datasets
X_train, X_test, y_train, y_test, preprocessing_pipeline = (
    prepare_eta_data()
)

# Build final XGBoost pipeline
final_pipeline = Pipeline([
    ("preprocessing", clone(preprocessing_pipeline)),
    ("model", XGBRegressor(
        **xgb_params,
        objective="reg:squarederror",
        eval_metric="rmse",
        random_state=42,
        n_jobs=1
    ))
])

# Fit selected model on the COMPLETE training dataset
final_pipeline.fit(X_train, y_train)

print("\nFINAL MODEL FITTED")
print("Training rows:", len(X_train))
print("Test rows:", len(X_test))
print("Test evaluation: NOT YET PERFORMED")

# ---------------------------------------
# ONE-TIME FINAL TEST EVALUATION
# ---------------------------------------

# Predict test data exactly once
test_predictions = final_pipeline.predict(X_test)

# Calculate final test metrics
final_test_rmse = np.sqrt(
    mean_squared_error(y_test, test_predictions)
)

final_test_mae = mean_absolute_error(
    y_test, test_predictions
)

final_test_r2 = r2_score(
    y_test, test_predictions
)

print("\nFINAL TEST RESULTS")
print("Test RMSE:", final_test_rmse)
print("Test MAE:", final_test_mae)
print("Test R2:", final_test_r2)

# Create the single FINAL experiment record
final_record = {
    "run_id": "FINAL",
    "model": "XGBoost",
    "data_version": data_version,
    "params_json": json.dumps(xgb_params),
    "cv_rmse_mean": float(selected_row["cv_rmse_mean"]),
    "cv_rmse_std": float(selected_row["cv_rmse_std"]),
    "val_rmse": final_val_rmse,
    "test_rmse": final_test_rmse,
    "test_mae": final_test_mae,
    "test_r2": final_test_r2,
    "notes": "Selected XGB_RANDOM_17; refitted on complete training data"
}

# Append FINAL row without overwriting existing experiments
experiment_df = pd.concat(
    [experiment_df, pd.DataFrame([final_record])],
    ignore_index=True
)

experiment_df.to_csv(EXPERIMENT_PATH, index=False)

print("\nFINAL EXPERIMENT LOG UPDATED")
print("Total rows:", len(experiment_df))
print("FINAL rows:", (experiment_df["run_id"] == "FINAL").sum())
