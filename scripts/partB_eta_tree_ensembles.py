import pandas as pd
import numpy as np

from pathlib import Path
import sys

from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.base import clone
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.inspection import permutation_importance

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (
    build_features,
    make_eta_validation_split,
    RestaurantFrequencyTransformer
)

from partB_eta import preprocessor
# Load original training dataset
train_df = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")

# Create the common ETA validation split
X_train, X_val, y_train, y_val = make_eta_validation_split(train_df)



# Create Random Forest pipeline
rf_pipeline = Pipeline([
    ("feature_engineering", RestaurantFrequencyTransformer()),
    ("preprocessor", clone(preprocessor)),
    (
        "model",
        RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            oob_score=True,
            bootstrap=True,
            n_jobs=-1
        )
    )
])

# Train the Random Forest model
rf_pipeline.fit(X_train, y_train)

# Calculate OOB R-squared
oob_r2 = rf_pipeline.named_steps["model"].oob_score_

# Calculate validation R-squared
val_r2 = rf_pipeline.score(X_val, y_val)

# Display results
print("\nRANDOM FOREST RESULTS")
print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("OOB R-squared:", oob_r2)
print("Validation R-squared:", val_r2)

# --------------------------------
# Impurity-Based Feature Importance
# --------------------------------

feature_names = (
    rf_pipeline
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

importances = rf_pipeline.named_steps["model"].feature_importances_

impurity_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 5 IMPURITY-BASED FEATURES")
print(impurity_importance.head(5).to_string(index=False))


# --------------------------------
# Permutation Feature Importance
# --------------------------------

permutation_result = permutation_importance(
    rf_pipeline,
    X_val,
    y_val,
    n_repeats=5,
    random_state=42,
    scoring="r2",
    n_jobs=-1
)

permutation_importance_df = pd.DataFrame({
    "Feature": X_val.columns,
    "Importance": permutation_result.importances_mean
}).sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 5 PERMUTATION-BASED FEATURES")
print(permutation_importance_df.head(5).to_string(index=False))

# --------------------------------
# XGBoost with Early Stopping
# --------------------------------

xgb_pipeline = Pipeline([
    ("feature_engineering", RestaurantFrequencyTransformer()),
    ("preprocessor", clone(preprocessor)),
    (
        "model",
        XGBRegressor(
            n_estimators=1000,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            eval_metric="rmse",
            early_stopping_rounds=50,
            random_state=42,
            n_jobs=-1
        )
    )
])

# Fit preprocessing separately
X_train_processed = xgb_pipeline[:-1].fit_transform(X_train, y_train)
X_val_processed = xgb_pipeline[:-1].transform(X_val)

# Train XGBoost with the same ETA validation split
xgb_model = xgb_pipeline.named_steps["model"]

xgb_model.fit(
    X_train_processed,
    y_train,
    eval_set=[(X_val_processed, y_val)],
    verbose=False
)

# Predictions on validation data
xgb_predictions = xgb_model.predict(X_val_processed)

# Evaluation
xgb_val_rmse = np.sqrt(
    mean_squared_error(y_val, xgb_predictions)
)

xgb_val_r2 = r2_score(y_val, xgb_predictions)

print("\nXGBOOST RESULTS")
print("Validation RMSE:", xgb_val_rmse)
print("Validation R-squared:", xgb_val_r2)
print("Best iteration:", xgb_model.best_iteration)
