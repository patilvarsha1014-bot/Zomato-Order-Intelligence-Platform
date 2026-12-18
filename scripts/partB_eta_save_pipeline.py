from pathlib import Path
import sys
import hashlib
import joblib

from xgboost import XGBRegressor
from sklearn.pipeline import Pipeline
from sklearn.base import clone

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.partB_eta import prepare_eta_data

# Load complete training data and preprocessing pipeline
X_train, X_test, y_train, y_test, preprocessing_pipeline = (
    prepare_eta_data()
)

# Final selected XGBoost configuration: XGB_RANDOM_17
xgb_params = {
    "colsample_bytree": 0.7768204968283972,
    "learning_rate": 0.027278046116917642,
    "max_depth": 4,
    "min_child_weight": 2,
    "n_estimators": 579,
    "reg_lambda": 0.985511412146987,
    "subsample": 0.7094287557060203,
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "random_state": 42,
    "n_jobs": -1
}

# Create complete pipeline
final_pipeline = Pipeline([
    ("preprocessing", clone(preprocessing_pipeline)),
    ("model", XGBRegressor(**xgb_params))
])

# Fit on the complete training dataset
final_pipeline.fit(X_train, y_train)

print("Final model trained on complete training data.")

# Create models folder if it does not exist
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Save complete pipeline
MODEL_PATH = MODEL_DIR / "eta_pipeline.joblib"

joblib.dump(final_pipeline, MODEL_PATH)

# Check file size
file_size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)

# Calculate SHA-256 hash
sha256_hash = hashlib.sha256(
    MODEL_PATH.read_bytes()
).hexdigest()

print("\nPIPELINE SAVED")
print("File:", MODEL_PATH)
print("Size:", round(file_size_mb, 4), "MB")
print("SHA-256:", sha256_hash)

# Predict delivery time for five test rows (no test metrics)
sample_predictions = final_pipeline.predict(X_test.head(5))

print("\nSAMPLE PREDICTIONS")
for i, prediction in enumerate(sample_predictions, start=1):
    print(f"Order {i}: {prediction:.2f} minutes")
