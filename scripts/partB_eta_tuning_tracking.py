import pandas as pd
import numpy as np
import hashlib
import json
import csv

from pathlib import Path
import sys

from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    KFold
)

from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.base import clone

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from scipy.stats import randint, uniform

from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (
    build_features,
    make_eta_validation_split,
    RestaurantFrequencyTransformer
)

from partB_eta import preprocessor

# Project paths
TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
EXPERIMENT_PATH = PROJECT_ROOT / "experiments" / "experiment_log_corrected.csv"

# Calculate SHA-256 hash of training data
with open(TRAIN_PATH, "rb") as file:
    data_version = hashlib.sha256(file.read()).hexdigest()

print("DATA VERSION (SHA-256):")
print(data_version)
print("Hash length:", len(data_version))

# Load original training dataset
train_df = pd.read_csv(TRAIN_PATH)

# Reuse the exact Task 5 validation split
X_train, X_val, y_train, y_val = make_eta_validation_split(train_df)

# Cross-validation configuration
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nDATASET SPLIT")
print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))



# Random Forest pipeline
rf_pipeline = Pipeline([

    ("feature_engineering", RestaurantFrequencyTransformer()),

    ("preprocessor", clone(preprocessor)),
    (
        "model",
        RandomForestRegressor(
            random_state=42,
            bootstrap=True,
            n_jobs=1
        )
    )
])

# Exhaustive parameter grid: 8 configurations
rf_param_grid = {
    "model__n_estimators": [200, 300],
    "model__max_depth": [None, 15],
    "model__min_samples_leaf": [1, 2]
}

# 5-fold exhaustive grid search
rf_grid_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=rf_param_grid,
    scoring="neg_root_mean_squared_error",
    cv=cv,
    n_jobs=-1,
    return_train_score=False
)

rf_grid_search.fit(X_train, y_train)

print("\nRANDOM FOREST GRID SEARCH")
print("Configurations tested:", len(rf_grid_search.cv_results_["params"]))
print("Best parameters:", rf_grid_search.best_params_)
print("Best CV RMSE:", -rf_grid_search.best_score_)

# Store experiment records
experiment_rows = []

# Record all Random Forest configurations
for index, params in enumerate(
    rf_grid_search.cv_results_["params"],
    start=1
):
    # Create a fresh pipeline with the current parameters
    model = clone(rf_pipeline)
    model.set_params(**params)

    # Fit on the 80% training split
    model.fit(X_train, y_train)

    # Predict on the 20% validation split
    val_predictions = model.predict(X_val)

    # Calculate validation RMSE
    val_rmse = np.sqrt(
        mean_squared_error(y_val, val_predictions)
    )

    # Get cross-validation results
    cv_rmse_mean = -rf_grid_search.cv_results_[
        "mean_test_score"
    ][index - 1]

    cv_rmse_std = rf_grid_search.cv_results_[
        "std_test_score"
    ][index - 1]

    # Save experiment record
    experiment_rows.append({
        "run_id": f"RF_GRID_{index:02d}",
        "model": "RandomForest",
        "data_version": data_version,
        "params_json": json.dumps(params, default=str),
        "cv_rmse_mean": cv_rmse_mean,
        "cv_rmse_std": cv_rmse_std,
        "val_rmse": val_rmse,
        "test_rmse": "",
        "test_mae": "",
        "test_r2": "",
        "notes": "Exhaustive GridSearchCV configuration"
    })

    print(
        f"RF_GRID_{index:02d}: "
        f"CV RMSE={cv_rmse_mean:.4f}, "
        f"Validation RMSE={val_rmse:.4f}"
    )

print("\nRandom Forest experiments recorded:", len(experiment_rows))

# ---------------------------------------
# XGBoost Randomized Search
# ---------------------------------------

xgb_pipeline = Pipeline([

    ("feature_engineering", RestaurantFrequencyTransformer()),

    ("preprocessor", clone(preprocessor)),
    (
        "model",
        XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            random_state=42,
            n_jobs=1
        )
    )
])

# Hyperparameter distributions
xgb_param_distributions = {
    "model__n_estimators": randint(200, 601),
    "model__max_depth": randint(3, 9),
    "model__learning_rate": uniform(0.02, 0.18),
    "model__subsample": uniform(0.7, 0.3),
    "model__colsample_bytree": uniform(0.7, 0.3),
    "model__min_child_weight": randint(1, 8),
    "model__reg_lambda": uniform(0.5, 4.5)
}

# Randomized search with 20 configurations
xgb_random_search = RandomizedSearchCV(
    estimator=xgb_pipeline,
    param_distributions=xgb_param_distributions,
    n_iter=20,
    scoring="neg_root_mean_squared_error",
    cv=cv,
    random_state=42,
    n_jobs=-1,
    return_train_score=False
)

xgb_random_search.fit(X_train, y_train)

print("\nXGBOOST RANDOMIZED SEARCH")
print(
    "Configurations tested:",
    len(xgb_random_search.cv_results_["params"])
)
print("Best parameters:", xgb_random_search.best_params_)
print("Best CV RMSE:", -xgb_random_search.best_score_)

# ---------------------------------------
# Record XGBoost experiments
# ---------------------------------------

for index, params in enumerate(
    xgb_random_search.cv_results_["params"],
    start=1
):
    # Create pipeline with current parameters
    model = clone(xgb_pipeline)
    model.set_params(**params)

    # Fit using the 80% training split
    model.fit(X_train, y_train)

    # Predict on the 20% validation split
    val_predictions = model.predict(X_val)

    # Calculate validation RMSE
    val_rmse = np.sqrt(
        mean_squared_error(y_val, val_predictions)
    )

    # Cross-validation results
    cv_rmse_mean = -xgb_random_search.cv_results_[
        "mean_test_score"
    ][index - 1]

    cv_rmse_std = xgb_random_search.cv_results_[
        "std_test_score"
    ][index - 1]

    # Store experiment
    experiment_rows.append({
        "run_id": f"XGB_RANDOM_{index:02d}",
        "model": "XGBoost",
        "data_version": data_version,
        "params_json": json.dumps(params, default=str),
        "cv_rmse_mean": cv_rmse_mean,
        "cv_rmse_std": cv_rmse_std,
        "val_rmse": val_rmse,
        "test_rmse": "",
        "test_mae": "",
        "test_r2": "",
        "notes": "RandomizedSearchCV configuration"
    })

    print(
        f"XGB_RANDOM_{index:02d}: "
        f"CV RMSE={cv_rmse_mean:.4f}, "
        f"Validation RMSE={val_rmse:.4f}"
    )

print("\nTotal tuning experiments:", len(experiment_rows))

# ---------------------------------------
# Save experiment log
# ---------------------------------------

columns = [
    "run_id",
    "model",
    "data_version",
    "params_json",
    "cv_rmse_mean",
    "cv_rmse_std",
    "val_rmse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "notes"
]

# Create experiments folder if it doesn't exist
EXPERIMENT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

# Convert records into DataFrame
experiment_df = pd.DataFrame(
    experiment_rows,
    columns=columns
)

# Save CSV
experiment_df.to_csv(
    EXPERIMENT_PATH,
    index=False
)

print("\nEXPERIMENT LOG SAVED")
print("File:", EXPERIMENT_PATH)
print("Total experiments:", len(experiment_df))
print("Unique data versions:", experiment_df["data_version"].nunique())
print("Hash length:", experiment_df["data_version"].str.len().unique())
print("\nTest metric verification:")

for column in ["test_rmse", "test_mae", "test_r2"]:
    print(
        column,
        "All tuning rows empty:",
        (experiment_df[column] == "").all()
    )
