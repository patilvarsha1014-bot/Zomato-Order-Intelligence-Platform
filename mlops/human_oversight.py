import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


import json
import joblib
import pandas as pd
import sklearn
from sklearn.metrics import confusion_matrix


# Check scikit-learn version
print("Scikit-learn version:", sklearn.__version__)

# Load model and threshold
model = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")

with open(ROOT / "models" / "cancel_threshold.json", "r") as f:
    config = json.load(f)

threshold = config["threshold"]
print("Selected threshold:", threshold)

# Load test data
test_path = ROOT / "data" / "test.csv"
if not test_path.exists():
    test_path = ROOT / "test.csv"

df = pd.read_csv(test_path)

y_true = df["cancelled"].astype(int)

drop_cols = [
    "cancelled",
    "refund_issued",
    "delivery_time_min",
    "is_value_outlier",
    "order_id",
    "customer_id"
]

X = df.drop(columns=drop_cols, errors="ignore")

# Predict cancellation probabilities
probabilities = model.predict_proba(X)[:, 1]

# Assign risk bands
bands = {
    "Low": probabilities < threshold,
    "Medium": (probabilities >= threshold) & (probabilities < 0.50),
    "High": probabilities >= 0.50
}

results = []

for band_name, mask in bands.items():

    actual = y_true[mask]
    predicted = (probabilities[mask] >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).ravel()

    count = int(mask.sum())
    volume_per_1000 = count / len(df) * 1000

    cost = (fn * 120 + fp * 15) / len(df) * 1000

    results.append({
        "Risk Band": band_name,
        "Orders": count,
        "Expected Orders per 1000": round(volume_per_1000, 2),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Cost per 1000 (INR)": round(cost, 2)
    })

result_df = pd.DataFrame(results)

print("\nHUMAN OVERSIGHT RESULTS")
print(result_df.to_string(index=False))

# Save report
report_dir = ROOT / "reports"
report_dir.mkdir(exist_ok=True)

result_df.to_csv(
    report_dir / "human_oversight_bands.csv",
    index=False
)

print("\nReport saved: reports/human_oversight_bands.csv")
