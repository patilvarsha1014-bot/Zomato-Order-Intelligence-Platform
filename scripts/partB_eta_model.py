import numpy as np
import pandas as pd
import joblib

from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from scripts.partB_eta import (
    prepare_eta_data,
    eta_preprocessing_pipeline
)


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)


def train_eta_models():

    # Load processed data
    X_train, X_test, y_train, y_test = prepare_eta_data()

    # Define regression models
    models = {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=150,
            random_state=42,
            n_jobs=-1
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=150,
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        )
    }

    results = []

    best_mae = float("inf")
    best_model = None
    best_model_name = None

    # Train and evaluate models
    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        r2 = r2_score(y_test, predictions)

        print("MAE:", round(mae, 3))
        print("RMSE:", round(rmse, 3))
        print("R2 Score:", round(r2, 3))

        results.append({
            "Model": name,
            "MAE": mae,
            "RMSE": rmse,
            "R2 Score": r2
        })

        # Select best model using MAE
        if mae < best_mae:

            best_mae = mae
            best_model = model
            best_model_name = name

    # Save comparison results
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="MAE"
    )

    results_df.to_csv(
        REPORT_DIR / "eta_model_comparison.csv",
        index=False
    )

    print("\nModel Comparison:")
    print(results_df)


    # Save preprocessing pipeline and model together
    eta_model_bundle = {
        "preprocessing_pipeline": eta_preprocessing_pipeline,
        "model": best_model,
        "model_name": best_model_name
    }

    joblib.dump(
        eta_model_bundle,
        MODEL_DIR / "best_eta_model.pkl"
    )

    print("\nBest ETA Model:", best_model_name)

    print("\nBest model saved successfully!")


if __name__ == "__main__":
    train_eta_models()
