import pandas as pd
import numpy as np
import hashlib
import json

from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.features import build_features, make_eta_validation_split

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.base import clone


from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    FunctionTransformer
)
from sklearn.impute import SimpleImputer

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
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)
categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            drop="first",
            handle_unknown="ignore"
        ))
    ]
)
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ],
    remainder="drop"
)

def prepare_eta_data():

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")

        # Separate target variable
    y_train = train_df["delivery_time_min"]
    y_test = test_df["delivery_time_min"]

    # Remove unwanted columns
    drop_columns = [
        "delivery_time_min",
        "cancelled",
        "refund_issued",
        "is_value_outlier",
        "order_id",
        "customer_id"
    ]

    X_train = train_df.drop(columns=drop_columns)
    X_test = test_df.drop(columns=drop_columns)

    # Calculate restaurant frequency using training data only
    freq_counts = X_train["restaurant_id"].value_counts().to_dict()

    # Create the required ETA preprocessing pipeline
    eta_preprocessing_pipeline = Pipeline(
        steps=[
            (
                "feature_engineering",
                FunctionTransformer(
                    build_features,
                    kw_args={"freq_counts": freq_counts},
                    validate=False
                )
            ),
            ("preprocessor", preprocessor)
        ]
    )

    # Fit pipeline using training data
    X_train_processed = eta_preprocessing_pipeline.fit_transform(X_train, y_train)

    # Transform testing data using training pipeline
    X_test_processed = eta_preprocessing_pipeline.transform(X_test)

    # Convert to dense arrays if necessary
    if hasattr(X_train_processed, "toarray"):
        X_train_processed = X_train_processed.toarray()

    if hasattr(X_test_processed, "toarray"):
        X_test_processed = X_test_processed.toarray()

    # Check missing values
    print("\nMissing values after preprocessing:")
    print("Training:", np.isnan(X_train_processed).sum())
    print("Testing:", np.isnan(X_test_processed).sum())

    # Check design matrix rank, including intercept
    design_matrix = np.column_stack([
        np.ones(len(X_train_processed)),
        X_train_processed
    ])

    matrix_rank = np.linalg.matrix_rank(design_matrix)
    expected_rank = X_train_processed.shape[1] + 1

    print("\nDesign Matrix Rank Check:")
    print("Matrix rank:", matrix_rank)
    print("Expected rank:", expected_rank)
    print("Full rank:", matrix_rank == expected_rank)

    print("\nProcessed dataset shapes:")
    print("X_train_processed:", X_train_processed.shape)
    print("X_test_processed:", X_test_processed.shape)

    print("\nFeature dataset shapes:")
    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)

    print("\nTarget dataset shapes:")
    print("y_train:", y_train.shape)
    print("y_test:", y_test.shape)


    print("\nData types:")
    print(train_df.dtypes)

    print("Training dataset:", train_df.shape)
    print("Testing dataset:", test_df.shape)

    print("\nTraining cancellation distribution:")
    print(train_df["cancelled"].value_counts())

    print("\nTesting cancellation distribution:")
    print(test_df["cancelled"].value_counts())
    return (
    X_train,
    X_test,
    y_train,
    y_test,
    eta_preprocessing_pipeline
)
if __name__ == "__main__":
    prepare_eta_data()

if __name__ == "__main__":
    train_df = pd.read_csv("data/train.csv")

    X_train_eta, X_val_eta, y_train_eta, y_val_eta = (
        make_eta_validation_split(train_df)
    )

    print("Training shape:", X_train_eta.shape)
    print("Validation shape:", X_val_eta.shape)

    print("Training rows:", len(X_train_eta))
    print("Validation rows:", len(X_val_eta))
