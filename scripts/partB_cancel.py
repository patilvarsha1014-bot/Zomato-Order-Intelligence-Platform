
import numpy as np
from pathlib import Path
import sys
import json

import joblib
import hashlib
from sklearn.preprocessing import FunctionTransformer

import shap

from xgboost import XGBClassifier

from sklearn.tree import DecisionTreeClassifier, export_text

from sklearn.model_selection import cross_val_predict

from sklearn.base import clone
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features import build_features

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    FunctionTransformer
)
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, average_precision_score

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score
)

from src.features import RestaurantFrequencyTransformer


numeric_features = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "restaurant_frequency",
    "hour_sin",
    "hour_cos",
    "peak_hour",
    "distance_rain_interaction"
]

categorical_features = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "price_tier",
    "distance_band"
]

# Categorical preprocessing for logistic regression
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        drop="first",
        handle_unknown="ignore"
    ))
])

# Load Part A train and test splits
train_df = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
test_df = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")

# Positive class: cancelled = 1
y_train = train_df["cancelled"].astype(int)
y_test = test_df["cancelled"].astype(int)

print("\nTASK 9: CANCELLATION-RISK DIAGNOSTICS")

print("\nTRAINING CLASS COUNTS")
print(y_train.value_counts().sort_index())

print("\nTEST CLASS COUNTS")
print(y_test.value_counts().sort_index())

# Never-cancelled dummy classifier
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(y_train.to_frame(), y_train)

dummy_predictions = dummy.predict(y_test.to_frame())

dummy_accuracy = accuracy_score(y_test, dummy_predictions)

# No-skill PR-AUC equals the positive-class rate
positive_rate = y_test.mean()
no_skill_pr_auc = average_precision_score(
    y_test,
    [positive_rate] * len(y_test)
)

print("\nBASELINE RESULTS")
print("Dummy accuracy:", round(dummy_accuracy, 4))
print("No-skill PR-AUC:", round(no_skill_pr_auc, 4))
print("Test positive rate:", round(positive_rate, 4))

# ============================================================
# TASK 10: LEAKAGE AUDIT WITH EVIDENCE
# ============================================================

print("\n\nTASK 10: LEAKAGE AUDIT")

# Load the same Part A split
train_df = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
test_df = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")

y_train = train_df["cancelled"].astype(int)
y_test = test_df["cancelled"].astype(int)

# ------------------------------------------------------------
# EXPERIMENT A: INTENTIONALLY LEAKY MODEL
# ------------------------------------------------------------

leaky_drop_columns = [
    "cancelled",
    "is_value_outlier",
    "order_id",
    "customer_id"
]

X_train_leaky = train_df.drop(columns=leaky_drop_columns)
X_test_leaky = test_df.drop(columns=leaky_drop_columns)

# Restaurant frequency learned from training data only
freq_counts = X_train_leaky["restaurant_id"].value_counts().to_dict()

# Include leakage variables in the numeric features
leaky_numeric_features = numeric_features + [
    "delivery_time_min",
    "refund_issued"
]

leaky_numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

leaky_preprocessor = ColumnTransformer([
    ("num", leaky_numeric_transformer, leaky_numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

leaky_pipeline = Pipeline([
    (
        "feature_engineering",
        FunctionTransformer(
            build_features,
            kw_args={"freq_counts": freq_counts},
            validate=False
        )
    ),
    ("preprocessor", leaky_preprocessor),
    ("model", LogisticRegression())
])

leaky_pipeline.fit(X_train_leaky, y_train)

leaky_probabilities = leaky_pipeline.predict_proba(X_test_leaky)[:, 1]

leaky_roc_auc = roc_auc_score(y_test, leaky_probabilities)

print("\nLEAKAGE DEMONSTRATION")
print("Test ROC-AUC with leakage:", round(leaky_roc_auc, 4))

# ============================================================
# TASK 11: LOGISTIC REGRESSION
# ============================================================

print("\n\nTASK 11: LOGISTIC REGRESSION")

# Load the original Part A split
train_df = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
test_df = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")

y_train = train_df["cancelled"].astype(int)
y_test = test_df["cancelled"].astype(int)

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

# Restaurant frequency learned from training data only
cancel_freq_counts = (
    X_train["restaurant_id"].value_counts().to_dict()
)

# Numeric preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing for Logistic Regression
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        drop="first",
        handle_unknown="ignore"
    ))
])

cancel_preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Common preprocessing pipeline
def make_logistic_pipeline(class_weight=None):

    return Pipeline([
        (
            "feature_engineering",
            FunctionTransformer(
                build_features,
                kw_args={"freq_counts": cancel_freq_counts},
                validate=False
            )
        ),
        ("preprocessor", clone(cancel_preprocessor)),
        ("model", LogisticRegression(class_weight=class_weight))
    ])


# Evaluation function
def evaluate_logistic_model(model, X_test, y_test, model_name):

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, predictions, labels=[0, 1])

    tn, fp, fn, tp = cm.ravel()

    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    # Hand calculations
    manual_precision = tp / (tp + fp) if tp + fp else 0
    manual_recall = tp / (tp + fn) if tp + fn else 0

    manual_f1 = (
        2 * manual_precision * manual_recall /
        (manual_precision + manual_recall)
        if manual_precision + manual_recall else 0
    )

    # Verify hand calculations
    assert np.isclose(precision, manual_precision)
    assert np.isclose(recall, manual_recall)
    assert np.isclose(f1, manual_f1)

    print(f"\n{model_name}")
    print("Confusion Matrix:")
    print(cm)

    print("TN:", tn, "FP:", fp)
    print("FN:", fn, "TP:", tp)

    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1:", round(f1, 4))

    print("\nManual metric verification:")
    print("Manual precision:", round(manual_precision, 4))
    print("Manual recall:", round(manual_recall, 4))
    print("Manual F1:", round(manual_f1, 4))
    print("All manual assertions passed!")

    return predictions, probabilities


# ------------------------------------------------------------
# MODEL A: DEFAULT LOGISTIC REGRESSION
# ------------------------------------------------------------

default_model = make_logistic_pipeline()

default_model.fit(X_train, y_train)

default_predictions, default_probabilities = (
    evaluate_logistic_model(
        default_model,
        X_test,
        y_test,
        "DEFAULT LOGISTIC REGRESSION"
    )
)

# Compare predicted classes and probabilities for five orders
print("\nFIRST FIVE TEST ORDERS")

five_order_results = pd.DataFrame({
    "Actual Class": y_test.iloc[:5].values,
    "Predicted Class": default_predictions[:5],
    "Predicted Probability": default_probabilities[:5]
})

print(five_order_results.to_string(index=False))


# ------------------------------------------------------------
# MODEL B: CLASS-WEIGHTED LOGISTIC REGRESSION
# ------------------------------------------------------------

weighted_model = make_logistic_pipeline(
    class_weight="balanced"
)

weighted_model.fit(X_train, y_train)

weighted_predictions, weighted_probabilities = (
    evaluate_logistic_model(
        weighted_model,
        X_test,
        y_test,
        "CLASS-WEIGHTED LOGISTIC REGRESSION"
    )
)

print("\nTASK 11 COMPLETED")

# ============================================================
# TASK 12: CROSS-VALIDATION AND RESAMPLING
# ============================================================

print("\n\nTASK 12: FIVE-MODEL CROSS-VALIDATION")

# Load training data only
train_df = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")

y = train_df["cancelled"].astype(int)

drop_columns = [
    "cancelled",
    "refund_issued",
    "delivery_time_min",
    "is_value_outlier",
    "order_id",
    "customer_id"
]

X = train_df.drop(columns=drop_columns)

# Same stratified folds for every model
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Numeric preprocessing
numeric_transformer_cv = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Logistic Regression: drop first category
logistic_categorical = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        drop="first",
        handle_unknown="ignore"
    ))
])

# Tree models: full one-hot encoding
tree_categorical = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore"
    ))
])

logistic_preprocessor = ColumnTransformer([
    ("num", numeric_transformer_cv, numeric_features),
    ("cat", logistic_categorical, categorical_features)
])

tree_preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numeric_features),
    ("cat", tree_categorical, categorical_features)
])

# Scoring metrics
scoring = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc"
}

# Training class imbalance ratio
negative_count = (y == 0).sum()
positive_count = (y == 1).sum()

scale_pos_weight = negative_count / positive_count

print("Negative class:", negative_count)
print("Positive class:", positive_count)
print("Scale positive weight:", round(scale_pos_weight, 4))


# Common feature engineering step
def make_frequency_step():
    return ("feature_engineering", RestaurantFrequencyTransformer())


# ------------------------------------------------------------
# MODEL 1: DEFAULT LOGISTIC REGRESSION
# ------------------------------------------------------------

model_1 = ImbPipeline([
    make_frequency_step(),
    ("preprocessor", clone(logistic_preprocessor)),
    ("model", LogisticRegression())
])


# ------------------------------------------------------------
# MODEL 2: BALANCED LOGISTIC REGRESSION
# ------------------------------------------------------------

model_2 = ImbPipeline([
    make_frequency_step(),
    ("preprocessor", clone(logistic_preprocessor)),
    ("model", LogisticRegression(class_weight="balanced"))
])


# ------------------------------------------------------------
# MODEL 3: LOGISTIC REGRESSION + SMOTE
# ------------------------------------------------------------

model_3 = ImbPipeline([
    make_frequency_step(),
    ("preprocessor", clone(logistic_preprocessor)),
    ("smote", SMOTE(random_state=42)),
    ("model", LogisticRegression())
])


# ------------------------------------------------------------
# MODEL 4: RANDOM FOREST WITH CLASS WEIGHTS
# ------------------------------------------------------------

model_4 = ImbPipeline([
    make_frequency_step(),
    ("preprocessor", clone(tree_preprocessor)),
    ("model", RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])


# ------------------------------------------------------------
# MODEL 5: XGBOOST WITH SCALE_POS_WEIGHT
# ------------------------------------------------------------

model_5 = ImbPipeline([
    make_frequency_step(),
    ("preprocessor", clone(tree_preprocessor)),
    ("model", XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    ))
])


models = {
    "Logistic Regression - Default": model_1,
    "Logistic Regression - Balanced": model_2,
    "Logistic Regression - SMOTE": model_3,
    "Random Forest - Balanced": model_4,
    "XGBoost - Weighted": model_5
}


# ------------------------------------------------------------
# RUN CROSS-VALIDATION
# ------------------------------------------------------------

results = []

for model_name, model in models.items():

    print("\nRunning:", model_name)

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False
    )

    row = {
        "Model": model_name,
        "Precision": scores["test_precision"].mean(),
        "Recall": scores["test_recall"].mean(),
        "F1": scores["test_f1"].mean(),
        "PR_AUC": scores["test_pr_auc"].mean(),
        "PR_AUC_STD": scores["test_pr_auc"].std(ddof=1),
        "ROC_AUC": scores["test_roc_auc"].mean()
    }

    results.append(row)

    print("Mean PR-AUC:", round(row["PR_AUC"], 4))
    print("PR-AUC standard deviation:", round(row["PR_AUC_STD"], 4))


# Results table
results_df = pd.DataFrame(results)

print("\nFINAL FIVE-MODEL COMPARISON")
print(results_df.round(4).to_string(index=False))

# Select best model by mean PR-AUC
results_df = results_df.sort_values(
    by="PR_AUC",
    ascending=False
).reset_index(drop=True)

best_model_name = results_df.loc[0, "Model"]
best_pr_auc = results_df.loc[0, "PR_AUC"]

print("\nBEST MODEL:", best_model_name)
print("Best mean PR-AUC:", round(best_pr_auc, 4))

# Check whether the top two are within one fold standard deviation
if len(results_df) >= 2:

    second_best = results_df.loc[1, "PR_AUC"]
    top_std = results_df.loc[0, "PR_AUC_STD"]

    difference = best_pr_auc - second_best

    print("Difference between top two:", round(difference, 4))
    print("Top model PR-AUC standard deviation:", round(top_std, 4))

    if difference < top_std:
        print("Near-tie: difference is less than one fold standard deviation.")
    else:
        print("Top model leads by at least one fold standard deviation.")

# Save comparison results
results_df.to_csv(
    PROJECT_ROOT / "experiments" / "cancel_cv_comparison.csv",
    index=False
)

print("\nTask 12 cross-validation completed.")

# ============================================================
# TASK 13: DECISION TREE AND PRUNING
# ============================================================

print("\n\nTASK 13: DECISION TREE AND PRUNING")

# Load Part A train and test splits
train_df = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
test_df = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")

y_train = train_df["cancelled"].astype(int)
y_test = test_df["cancelled"].astype(int)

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

# Common tree preprocessing: full one-hot encoding
def make_tree_pipeline(classifier):
    return Pipeline([
        ("feature_engineering", RestaurantFrequencyTransformer()),
        ("preprocessor", clone(tree_preprocessor)),
        ("model", classifier)
    ])


# ------------------------------------------------------------
# MODEL A: UNPRUNED DECISION TREE
# ------------------------------------------------------------

unpruned_model = make_tree_pipeline(
    DecisionTreeClassifier(
        criterion="gini",
        random_state=42
    )
)

unpruned_model.fit(X_train, y_train)

unpruned_train_prob = unpruned_model.predict_proba(X_train)[:, 1]
unpruned_test_prob = unpruned_model.predict_proba(X_test)[:, 1]

unpruned_train_pr_auc = average_precision_score(
    y_train, unpruned_train_prob
)

unpruned_test_pr_auc = average_precision_score(
    y_test, unpruned_test_prob
)

print("\nUNPRUNED DECISION TREE")
print("Training PR-AUC:", round(unpruned_train_pr_auc, 4))
print("Test PR-AUC:", round(unpruned_test_pr_auc, 4))
print(
    "Train-test gap:",
    round(unpruned_train_pr_auc - unpruned_test_pr_auc, 4)
)


# ------------------------------------------------------------
# ROOT GINI IMPURITY: MANUAL VERIFICATION
# ------------------------------------------------------------

class_counts = y_train.value_counts().sort_index()

class_proportions = class_counts / len(y_train)

manual_root_gini = 1 - np.sum(class_proportions ** 2)

library_root_gini = (
    unpruned_model.named_steps["model"].tree_.impurity[0]
)

print("\nROOT GINI IMPURITY VERIFICATION")
print("Class counts:", class_counts.to_dict())
print("Class proportions:", class_proportions.to_dict())
print("Manual root Gini:", manual_root_gini)
print("Library root Gini:", library_root_gini)

assert abs(manual_root_gini - library_root_gini) < 1e-9

print("Root Gini assertion PASSED!")


# ------------------------------------------------------------
# MODEL B: PRUNED DECISION TREE
# ------------------------------------------------------------

pruned_model = make_tree_pipeline(
    DecisionTreeClassifier(
        criterion="gini",
        max_depth=4,
        min_samples_leaf=50,
        random_state=42
    )
)

pruned_model.fit(X_train, y_train)

pruned_train_prob = pruned_model.predict_proba(X_train)[:, 1]
pruned_test_prob = pruned_model.predict_proba(X_test)[:, 1]

pruned_train_pr_auc = average_precision_score(
    y_train, pruned_train_prob
)

pruned_test_pr_auc = average_precision_score(
    y_test, pruned_test_prob
)

print("\nPRUNED DECISION TREE")
print("Maximum depth:", pruned_model.named_steps["model"].get_depth())
print("Number of leaves:", pruned_model.named_steps["model"].get_n_leaves())
print("Training PR-AUC:", round(pruned_train_pr_auc, 4))
print("Test PR-AUC:", round(pruned_test_pr_auc, 4))

pruned_gap = pruned_train_pr_auc - pruned_test_pr_auc

print("Train-test gap:", round(pruned_gap, 4))


# ------------------------------------------------------------
# COMPARE TRAIN-TEST GAPS
# ------------------------------------------------------------

unpruned_gap = unpruned_train_pr_auc - unpruned_test_pr_auc

print("\nTRAIN-TEST GAP COMPARISON")
print("Unpruned gap:", round(unpruned_gap, 4))
print("Pruned gap:", round(pruned_gap, 4))
print("Gap reduction:", round(unpruned_gap - pruned_gap, 4))


# ------------------------------------------------------------
# PRINT PRUNED TREE RULES
# ------------------------------------------------------------

feature_names = (
    pruned_model.named_steps["preprocessor"].get_feature_names_out()
)

tree_rules = export_text(
    pruned_model.named_steps["model"],
    feature_names=list(feature_names),
    max_depth=4
)

print("\nPRUNED TREE RULES")
print(tree_rules)

# Save tree rules
rules_path = (
    PROJECT_ROOT / "reports" / "cancel_pruned_tree_rules.txt"
)

rules_path.write_text(tree_rules, encoding="utf-8")

print("\nTree rules saved to:", rules_path)

print("\nTASK 13 COMPLETED")

# ============================================================
# TASK 14: THRESHOLD TUNING BY BUSINESS COST
# ============================================================

print("\n\nTASK 14: THRESHOLD TUNING BY BUSINESS COST")

# Business costs
FN_COST = 120
FP_COST = 15

# Load the same Part A training and test splits
train_df = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
test_df = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")

y_train = train_df["cancelled"].astype(int)
y_test = test_df["cancelled"].astype(int)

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

# ------------------------------------------------------------
# STEP 1: OUT-OF-FOLD TRAINING PROBABILITIES
# ------------------------------------------------------------

print("\nGenerating out-of-fold training probabilities...")

# model_1 is the selected default Logistic Regression
# from Task 12.
oof_probabilities = cross_val_predict(
    model_1,
    X_train,
    y_train,
    cv=cv,
    method="predict_proba",
    n_jobs=1
)[:, 1]

print("OOF probabilities generated:", len(oof_probabilities))


# ------------------------------------------------------------
# STEP 2: THRESHOLD SWEEP
# ------------------------------------------------------------

thresholds = np.arange(0.05, 0.951, 0.01)

threshold_results = []

for threshold in thresholds:

    oof_predictions = (
        oof_probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_train,
        oof_predictions,
        labels=[0, 1]
    ).ravel()

    total_cost = (
        FN_COST * fn +
        FP_COST * fp
    )

    cost_per_1000 = (
        total_cost / len(y_train)
    ) * 1000

    threshold_results.append({
        "threshold": round(float(threshold), 2),
        "false_negatives": int(fn),
        "false_positives": int(fp),
        "cost_per_1000": float(cost_per_1000)
    })

threshold_df = pd.DataFrame(threshold_results)

# Select threshold with minimum training OOF cost
best_index = threshold_df["cost_per_1000"].idxmin()

best_threshold = float(
    threshold_df.loc[best_index, "threshold"]
)

best_training_cost = float(
    threshold_df.loc[best_index, "cost_per_1000"]
)

print("\nOPTIMAL THRESHOLD")
print("Threshold:", best_threshold)
print(
    "Training OOF cost per 1000 orders:",
    round(best_training_cost, 2)
)


# ------------------------------------------------------------
# STEP 3: SAVE THE THRESHOLD
# ------------------------------------------------------------

threshold_path = (
    PROJECT_ROOT / "models" / "cancel_threshold.json"
)

threshold_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

threshold_data = {
    "selected_model": "Logistic Regression - Default",
    "threshold": best_threshold,
    "false_negative_cost_inr": FN_COST,
    "false_positive_cost_inr": FP_COST,
    "selection_method": "5-fold out-of-fold training probabilities",
    "training_oof_cost_inr_per_1000": best_training_cost
}

with open(threshold_path, "w", encoding="utf-8") as file:
    json.dump(threshold_data, file, indent=4)

print("\nThreshold saved to:", threshold_path)


# ------------------------------------------------------------
# STEP 4: FIT MODEL ON COMPLETE TRAINING DATA
# ------------------------------------------------------------

final_cancel_model = clone(model_1)

final_cancel_model.fit(
    X_train,
    y_train
)

test_probabilities = final_cancel_model.predict_proba(
    X_test
)[:, 1]


# ------------------------------------------------------------
# STEP 5: TEST EVALUATION AT EACH THRESHOLD
# ------------------------------------------------------------

def evaluate_business_threshold(
    y_true,
    probabilities,
    threshold,
    label
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    cost = (
        FN_COST * fn +
        FP_COST * fp
    )

    cost_per_1000 = (
        cost / len(y_true)
    ) * 1000

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    print(f"\n{label}")
    print("Threshold:", threshold)
    print("Confusion Matrix:")
    print([[tn, fp], [fn, tp]])
    print("TN:", tn, "FP:", fp)
    print("FN:", fn, "TP:", tp)
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("Cost per 1000 orders:", round(cost_per_1000, 2))

    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "cost_per_1000": cost_per_1000,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


# Tuned threshold
tuned_test_results = evaluate_business_threshold(
    y_test,
    test_probabilities,
    best_threshold,
    "TEST RESULTS - OPTIMAL THRESHOLD"
)

# Default threshold for comparison
default_test_results = evaluate_business_threshold(
    y_test,
    test_probabilities,
    0.5,
    "TEST RESULTS - DEFAULT THRESHOLD 0.5"
)


print("\nTASK 14 COMPLETED")

# ============================================================
# TASK 15: SHAP EXPLAINABILITY
# ============================================================

print("\n\nTASK 15: SHAP EXPLAINABILITY")

# Load the same Part A train and test datasets
train_df = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
test_df = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")

y_train = train_df["cancelled"].astype(int)
y_test = test_df["cancelled"].astype(int)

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

# ------------------------------------------------------------
# STEP 1: FIT XGBOOST MODEL
# ------------------------------------------------------------

# Reuse the XGBoost configuration from Task 12
shap_model = clone(model_5)

shap_model.fit(X_train, y_train)

print("\nXGBoost model fitted on complete training data.")

# Obtain the fitted pipeline components
feature_engineering = shap_model.named_steps[
    "feature_engineering"
]

preprocessor = shap_model.named_steps["preprocessor"]

xgb_model = shap_model.named_steps["model"]

# Transform test data using fitted training components
X_test_features = feature_engineering.transform(X_test)

X_test_processed = preprocessor.transform(X_test_features)

# Convert sparse matrix to dense if necessary
if hasattr(X_test_processed, "toarray"):
    X_test_processed = X_test_processed.toarray()

# Get transformed feature names
feature_names = preprocessor.get_feature_names_out()

# ------------------------------------------------------------
# STEP 2: GLOBAL SHAP IMPORTANCE
# ------------------------------------------------------------

print("\nCalculating SHAP values...")

explainer = shap.TreeExplainer(xgb_model)

shap_explanation = explainer(X_test_processed)

shap_values = shap_explanation.values

# Handle binary-class SHAP output dimensions
if shap_values.ndim == 3:
    shap_values = shap_values[:, :, 1]

base_values = shap_explanation.base_values

if np.ndim(base_values) == 2:
    base_values = base_values[:, 1]

# Mean absolute SHAP importance
mean_abs_shap = np.abs(shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Mean_Absolute_SHAP": mean_abs_shap
})

importance_df = importance_df.sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
).reset_index(drop=True)

top_five = importance_df.head(5)

print("\nGLOBAL TOP FIVE SHAP FEATURES")
print(top_five.to_string(index=False))

# Save global importance
importance_df.to_csv(
    PROJECT_ROOT / "reports" / "cancel_shap_global_importance.csv",
    index=False
)

# ------------------------------------------------------------
# STEP 3: IDENTIFY THREE TEST ORDERS
# ------------------------------------------------------------

test_probabilities = shap_model.predict_proba(X_test)[:, 1]

highest_risk_index = int(np.argmax(test_probabilities))

median_risk_index = int(
    np.argsort(test_probabilities)[len(test_probabilities) // 2]
)

lowest_risk_index = int(np.argmin(test_probabilities))

selected_orders = {
    "Highest-risk order": highest_risk_index,
    "Median-risk order": median_risk_index,
    "Lowest-risk order": lowest_risk_index
}

print("\nSELECTED TEST ORDERS")


# ------------------------------------------------------------
# STEP 4: SHAP ADDITIVITY AND INDIVIDUAL EXPLANATIONS
# ------------------------------------------------------------

individual_results = []

for order_label, index in selected_orders.items():

    contributions = shap_values[index]

    base_value = float(np.ravel(base_values)[
        index if np.size(base_values) > 1 else 0
    ])

    # XGBoost raw output = log-odds margin
    raw_margin = float(
        xgb_model.predict(
            X_test_processed[index:index + 1],
            output_margin=True
        )[0]
    )

    shap_sum = base_value + float(np.sum(contributions))

    # Verify SHAP additivity
    assert np.isclose(
        shap_sum,
        raw_margin,
        atol=1e-4
    ), (
        f"SHAP additivity failed for {order_label}: "
        f"{shap_sum} != {raw_margin}"
    )

    # Select three strongest absolute contributions
    top_indices = np.argsort(
        np.abs(contributions)
    )[::-1][:3]

    print("\n" + "=" * 60)
    print(order_label)

    print("Test row index:", index)
    print("Order ID:", test_df.iloc[index]["order_id"])
    print("Cancellation probability:", round(
        float(test_probabilities[index]), 6
    ))

    print("Base value:", round(base_value, 6))
    print("Raw XGBoost margin:", round(raw_margin, 6))
    print("Base + SHAP sum:", round(shap_sum, 6))

    print("\nTOP THREE SHAP CONTRIBUTIONS")

    top_contributions = []

    for feature_index in top_indices:

        feature_name = str(feature_names[feature_index])
        contribution = float(contributions[feature_index])

        print(
            feature_name,
            ":",
            round(contribution, 6),
            "(",
            "increases risk" if contribution > 0
            else "decreases risk",
            ")"
        )

        top_contributions.append({
            "feature": feature_name,
            "contribution": contribution
        })

    print("SHAP additivity assertion PASSED!")

    individual_results.append({
        "order_label": order_label,
        "test_row_index": index,
        "order_id": str(test_df.iloc[index]["order_id"]),
        "cancellation_probability": float(test_probabilities[index]),
        "base_value": base_value,
        "raw_margin": raw_margin,
        "top_contributions": top_contributions
    })


# ------------------------------------------------------------
# STEP 5: SAVE INDIVIDUAL EXPLANATIONS
# ------------------------------------------------------------

explanation_path = (
    PROJECT_ROOT / "reports" / "cancel_shap_order_explanations.json"
)

with open(explanation_path, "w", encoding="utf-8") as file:
    json.dump(individual_results, file, indent=4)

print("\nGlobal importance saved.")
print("Individual explanations saved:", explanation_path)

print("\nALL THREE SHAP ADDITIVITY ASSERTIONS PASSED!")
print("TASK 15 COMPLETED")

# ============================================================
# TASK 16: SAVE FINAL CANCELLATION PIPELINE
# ============================================================

print("\n\nTASK 16: SAVE FINAL CANCELLATION PIPELINE")

# Load the original Part A training data
train_df = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")

y_train = train_df["cancelled"].astype(int)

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

# Learn restaurant frequency from the complete training data only
freq_counts = (
    X_train["restaurant_id"].value_counts().to_dict()
)

# Create the final Logistic Regression preprocessing pipeline
final_numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

final_categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        drop="first",
        handle_unknown="ignore"
    ))
])

final_preprocessor = ColumnTransformer([
    ("num", final_numeric_transformer, numeric_features),
    ("cat", final_categorical_transformer, categorical_features)
])

# Build complete pipeline
cancel_pipeline = Pipeline([
    (
        "feature_engineering",
        FunctionTransformer(
            build_features,
            kw_args={"freq_counts": freq_counts},
            validate=False
        )
    ),
    ("preprocessor", final_preprocessor),
    ("model", LogisticRegression())
])

# Fit on the complete training dataset
cancel_pipeline.fit(X_train, y_train)

# Save pipeline
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "cancel_pipeline.joblib"

joblib.dump(cancel_pipeline, MODEL_PATH)

# Check file size
file_size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)

# Calculate SHA-256
sha256_hash = hashlib.sha256(
    MODEL_PATH.read_bytes()
).hexdigest()

print("\nCANCELLATION PIPELINE SAVED")
print("File:", MODEL_PATH)
print("Size:", round(file_size_mb, 4), "MB")
print("SHA-256:", sha256_hash)

# Verify file size requirement
assert file_size_mb < 25, "Pipeline exceeds 25 MB!"

# Reload saved pipeline
loaded_pipeline = joblib.load(MODEL_PATH)

# Verify predictions on five test orders
test_df = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")

X_test = test_df.drop(columns=drop_columns)

sample_predictions = loaded_pipeline.predict_proba(
    X_test.head(5)
)[:, 1]

print("\nFIRST FIVE CANCELLATION PROBABILITIES")

for i, probability in enumerate(sample_predictions):
    print(f"Order {i + 1}: {probability:.6f}")

print("\nPipeline reload and prediction successful!")
print("TASK 16 COMPLETED")
