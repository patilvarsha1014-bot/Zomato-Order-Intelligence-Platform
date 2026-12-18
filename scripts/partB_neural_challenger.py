import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
import sys

import json

from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    confusion_matrix
)

import copy

from pathlib import Path
from sklearn.model_selection import train_test_split

from torch.utils.data import TensorDataset, DataLoader

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Make src package available when loading saved pipeline
sys.path.insert(0, str(PROJECT_ROOT))

# Reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Load Stage 2 fitted pipeline
stage2_pipeline = joblib.load(
    PROJECT_ROOT / "models" / "cancel_pipeline.joblib"
)

# Load training and testing datasets
train_df = pd.read_csv(
    PROJECT_ROOT / "data" / "train.csv"
)

test_df = pd.read_csv(
    PROJECT_ROOT / "data" / "test.csv"
)

# Separate target
y_train = train_df["cancelled"].astype(int).values
y_test = test_df["cancelled"].astype(int).values

# Remove target, leakage and identifier columns
drop_columns = [
    "cancelled",
    "refund_issued",
    "delivery_time_min",
    "is_value_outlier",
    "order_id",
    "customer_id"
]

X_train = train_df.drop(columns=drop_columns)
X_test = test_df.drop(columns=drop_columns)

# Reuse fitted Stage 2 feature engineering and preprocessing
feature_engineering = stage2_pipeline.named_steps[
    "feature_engineering"
]

preprocessor = stage2_pipeline.named_steps[
    "preprocessor"
]

X_train_processed = preprocessor.transform(
    feature_engineering.transform(X_train)
)

X_test_processed = preprocessor.transform(
    feature_engineering.transform(X_test)
)

# Convert to dense arrays
if hasattr(X_train_processed, "toarray"):
    X_train_processed = X_train_processed.toarray()

if hasattr(X_test_processed, "toarray"):
    X_test_processed = X_test_processed.toarray()

X_train_processed = np.asarray(
    X_train_processed, dtype=np.float32
)

X_test_processed = np.asarray(
    X_test_processed, dtype=np.float32
)

print("Training shape:", X_train_processed.shape)
print("Testing shape:", X_test_processed.shape)

input_features = X_train_processed.shape[1]

print("Input feature count:", input_features)


# TASK 17: NEURAL NETWORK ARCHITECTURE

class CancellationMLP(nn.Module):

    def __init__(self, input_features):
        super().__init__()

        self.fc1 = nn.Linear(input_features, 64)
        self.bn1 = nn.BatchNorm1d(64)

        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)

        self.relu = nn.ReLU()
        self.output = nn.Linear(32, 1)

        # He initialization
        for layer in [self.fc1, self.fc2, self.output]:
            nn.init.kaiming_normal_(
                layer.weight,
                nonlinearity="relu"
            )
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.relu(self.bn2(self.fc2(x)))
        x = self.output(x)
        return x.squeeze(1)


# Create model
model = CancellationMLP(input_features)

print("\nNEURAL NETWORK ARCHITECTURE")
print(model)

# Parameter count by formula
linear_parameters = (
    input_features * 64 + 64
    + 64 * 32 + 32
    + 32 * 1 + 1
)

batch_norm_parameters = 2 * 64 + 2 * 32

formula_count = linear_parameters + batch_norm_parameters

# Parameter count using PyTorch
pytorch_count = sum(
    p.numel() for p in model.parameters()
)

print("\nPARAMETER COUNT")
print("Linear parameters:", linear_parameters)
print("BatchNorm parameters:", batch_norm_parameters)
print("Formula count:", formula_count)
print("PyTorch count:", pytorch_count)

assert formula_count == pytorch_count

print("Parameter count assertion PASSED!")
print("TASK 17 COMPLETED")

# ============================================================
# TASK 18: LOSS FUNCTION AND OPTIMIZER
# ============================================================

# Calculate positive class weight from training labels
positive_count = int(y_train.sum())
negative_count = len(y_train) - positive_count

pos_weight = torch.tensor(
    [negative_count / positive_count],
    dtype=torch.float32
)

# Binary Cross Entropy with Logits
criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

# Adam optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

print("\nTASK 18: LOSS AND OPTIMIZER")

print("Positive samples:", positive_count)
print("Negative samples:", negative_count)
print("Positive class weight:", pos_weight.item())
print("Loss function:", criterion)
print("Optimizer:", optimizer)

print("TASK 18 COMPLETED")

# ============================================================
# TASK 19: VALIDATION SPLIT AND DATALOADERS
# ============================================================

print("\nTASK 19: VALIDATION SPLIT AND DATALOADERS")

# Stratified 80/20 split of training data
X_train_nn, X_val_nn, y_train_nn, y_val_nn = train_test_split(
    X_train_processed,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

# Convert arrays to PyTorch tensors
X_train_tensor = torch.tensor(X_train_nn, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train_nn, dtype=torch.float32)

X_val_tensor = torch.tensor(X_val_nn, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val_nn, dtype=torch.float32)

# Create datasets
train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

val_dataset = TensorDataset(
    X_val_tensor,
    y_val_tensor
)

# DataLoader: shuffle training batches only
train_loader = DataLoader(
    train_dataset,
    batch_size=256,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=256,
    shuffle=False
)

print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Batch size: 256")

print("\nTraining positive count:", int(y_train_nn.sum()))
print("Validation positive count:", int(y_val_nn.sum()))

print("TASK 19 DATA PREPARATION COMPLETED")

# ============================================================
# TASK 20: TRAINING, SCHEDULER AND EARLY STOPPING
# ============================================================

print("\nTASK 20: NEURAL NETWORK TRAINING")

# Learning-rate scheduler
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3
)

MAX_EPOCHS = 60
PATIENCE = 8

best_val_pr_auc = -1
epochs_without_improvement = 0
best_weights = None

epoch_results = []

for epoch in range(MAX_EPOCHS):

    model.train()
    total_train_loss = 0

    # Training batches
    for batch_X, batch_y in train_loader:

        # 1. Zero gradients
        optimizer.zero_grad()

        # 2. Forward pass
        logits = model(batch_X)

        # 3. Calculate loss
        loss = criterion(logits, batch_y)

        # 4. Backward pass
        loss.backward()

        # 5. Optimizer step
        optimizer.step()

        total_train_loss += loss.item() * len(batch_y)

    train_loss = total_train_loss / len(train_dataset)

    # Validation without gradient tracking
    model.eval()

    val_probabilities = []
    val_actuals = []

    with torch.no_grad():

        for batch_X, batch_y in val_loader:

            logits = model(batch_X)

            probabilities = torch.sigmoid(logits)

            val_probabilities.extend(
                probabilities.cpu().numpy()
            )

            val_actuals.extend(
                batch_y.cpu().numpy()
            )

    val_pr_auc = average_precision_score(
        val_actuals,
        val_probabilities
    )

    # Update scheduler
    scheduler.step(val_pr_auc)

    current_lr = optimizer.param_groups[0]["lr"]

    epoch_results.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_pr_auc": val_pr_auc,
        "learning_rate": current_lr
    })

    print(
        f"Epoch {epoch + 1:02d}/{MAX_EPOCHS} | "
        f"Loss: {train_loss:.5f} | "
        f"Val PR-AUC: {val_pr_auc:.5f} | "
        f"LR: {current_lr:.7f}"
    )

    # Early stopping
    if val_pr_auc > best_val_pr_auc:

        best_val_pr_auc = val_pr_auc
        best_weights = copy.deepcopy(model.state_dict())

        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:

        print(
            f"\nEarly stopping triggered at epoch {epoch + 1}"
        )

        break


# Restore best weights
model.load_state_dict(best_weights)

print("\nBest validation PR-AUC:", best_val_pr_auc)
print("Training epochs completed:", len(epoch_results))


# Save best model weights
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = MODEL_DIR / "cancel_mlp.pt"

torch.save(model.state_dict(), CHECKPOINT_PATH)

# Save epoch results to report
REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = REPORT_DIR / "partB_neural_challenger.md"

with open(REPORT_PATH, "w", encoding="utf-8") as f:

    f.write("# Stage 3 — Neural Network Challenger\n\n")

    f.write("## Training Results\n\n")

    f.write(
        "| Epoch | Training Loss | Validation PR-AUC | Learning Rate |\n"
    )

    f.write("|---:|---:|---:|---:|\n")

    for result in epoch_results:

        f.write(
            f"| {result['epoch']} "
            f"| {result['train_loss']:.6f} "
            f"| {result['val_pr_auc']:.6f} "
            f"| {result['learning_rate']:.8f} |\n"
        )

    f.write(
        f"\nBest validation PR-AUC: {best_val_pr_auc:.6f}\n"
    )

    f.write(
        f"\nEarly stopping patience: {PATIENCE}\n"
    )

print("\nBest model saved:", CHECKPOINT_PATH)
print("Training report saved:", REPORT_PATH)

# Verify checkpoint reload
reloaded_model = CancellationMLP(input_features)

reloaded_model.load_state_dict(
    torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
)

model.eval()
reloaded_model.eval()

with torch.no_grad():

    original_logits = model(X_val_tensor)
    reloaded_logits = reloaded_model(X_val_tensor)

    max_difference = torch.max(
        torch.abs(original_logits - reloaded_logits)
    ).item()

print("\nCHECKPOINT RELOAD VERIFICATION")
print("Maximum logit difference:", max_difference)

assert max_difference < 1e-6

print("Checkpoint reload assertion PASSED!")
print("TASK 20 COMPLETED")

# ============================================================
# TASK 21: FINAL TEST-SET COMPARISON
# ============================================================

print("\nTASK 21: FINAL MODEL COMPARISON")

# 1. Load test data
test_df = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")

# 2. Separate target
y_test = test_df["cancelled"].astype(int).values

# 3. Remove leakage columns
drop_columns = [
    "cancelled",
    "refund_issued",
    "delivery_time_min",
    "is_value_outlier",
    "order_id",
    "customer_id"
]

# 4. Define X_test_raw BEFORE transforming
X_test_raw = test_df.drop(columns=drop_columns)

# 5. Load Stage 2 fitted pipeline
stage2_pipeline = joblib.load(
    PROJECT_ROOT / "models" / "cancel_pipeline.joblib"
)

# 6. Transform test features
X_test_processed = stage2_pipeline[:-1].transform(X_test_raw)

if hasattr(X_test_processed, "toarray"):
    X_test_processed = X_test_processed.toarray()

# 7. Convert to PyTorch tensor
X_test_tensor = torch.tensor(
    X_test_processed,
    dtype=torch.float32
)

# ------------------------------------------------------------
# 8. Load Stage 2 threshold
# ------------------------------------------------------------

with open(
    PROJECT_ROOT / "models" / "cancel_threshold.json",
    "r"
) as file:
    threshold_data = json.load(file)

threshold = float(threshold_data["threshold"])

print("Stage 2 threshold:", threshold)


# ------------------------------------------------------------
# 9. Stage 2 Logistic Regression predictions
# ------------------------------------------------------------

stage2_probabilities = stage2_pipeline.predict_proba(
    X_test_raw
)[:, 1]

stage2_predictions = (
    stage2_probabilities >= threshold
).astype(int)


# ------------------------------------------------------------
# 10. Neural Network predictions
# ------------------------------------------------------------

reloaded_model.eval()

with torch.no_grad():
    neural_logits = reloaded_model(
        X_test_tensor
    )

    neural_probabilities = torch.sigmoid(
        neural_logits
    ).cpu().numpy()

neural_predictions = (
    neural_probabilities >= threshold
).astype(int)


# ------------------------------------------------------------
# 11. Business cost
# ------------------------------------------------------------

def calculate_cost(y_true, y_pred):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    return (
        (120 * fn + 15 * fp)
        / len(y_true)
        * 1000
    )


# ------------------------------------------------------------
# 12. Evaluation
# ------------------------------------------------------------

def evaluate_model(name, probabilities, predictions):

    pr_auc = average_precision_score(
        y_test,
        probabilities
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    cost = calculate_cost(
        y_test,
        predictions
    )

    cm = confusion_matrix(
        y_test,
        predictions
    )

    print(f"\n{name}")
    print("PR-AUC:", round(pr_auc, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("Cost per 1000 orders:", round(cost, 2))
    print("Confusion Matrix:")
    print(cm)

    return {
        "Model": name,
        "PR-AUC": pr_auc,
        "Recall": recall,
        "Precision": precision,
        "Cost per 1000 orders (INR)": cost
    }


# ------------------------------------------------------------
# 13. Compare both models
# ------------------------------------------------------------

stage2_results = evaluate_model(
    "Stage 2 Logistic Regression",
    stage2_probabilities,
    stage2_predictions
)

neural_results = evaluate_model(
    "PyTorch Neural Network",
    neural_probabilities,
    neural_predictions
)

comparison = pd.DataFrame([
    stage2_results,
    neural_results
])

print("\nFINAL COMPARISON")
print(comparison.to_string(index=False))


# ------------------------------------------------------------
# 14. Recommendation
# ------------------------------------------------------------

if neural_results["Cost per 1000 orders (INR)"] < stage2_results["Cost per 1000 orders (INR)"]:
    recommendation = (
        "The neural network has the lower operating cost at the "
        "selected threshold. However, its PR-AUC and interpretability "
        "should also be considered before deployment. The Stage 2 "
        "logistic regression is easier to explain, while the neural "
        "network is more complex. The neural network is the preferred "
        "candidate only if its performance improvement justifies that "
        "additional complexity."
    )
else:
    recommendation = (
        "The Stage 2 logistic regression should be served because it "
        "has the lower operating cost at the selected threshold. "
        "It also offers easier interpretation and operational "
        "transparency. The neural network is a challenger, but its "
        "additional complexity is not justified unless it provides "
        "a meaningful improvement in predictive performance and "
        "business cost."
    )

print("\nRECOMMENDATION")
print(recommendation)


# ------------------------------------------------------------
# 15. Save comparison and recommendation
# ------------------------------------------------------------

with open(
    REPORT_PATH,
    "a",
    encoding="utf-8"
) as file:

    file.write("\n\n## Task 21 — Final Test-Set Comparison\n\n")

    file.write(
        f"Evaluation threshold: **{threshold:.2f}** "
        "(selected using training out-of-fold predictions only).\n\n"
    )

    file.write(
        comparison.to_markdown(
            index=False,
            floatfmt=".4f"
        )
    )

    file.write("\n\n### Recommendation\n\n")
    file.write(recommendation)
    file.write("\n")


print("\nTask 21 comparison saved to report.")
print("TASK 21 COMPLETED")
