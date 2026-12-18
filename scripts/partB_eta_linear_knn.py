import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.base import clone

from partB_eta import prepare_eta_data


# Load training data and preprocessing pipeline
X_train, X_test, y_train, y_test, preprocessing_pipeline = prepare_eta_data()


# Define 5-fold cross-validation
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ---------------------------------
# 1. Linear Regression
# ---------------------------------

linear_pipeline = Pipeline(
    steps=[
        ("preprocessing", clone(preprocessing_pipeline)),
        ("model", LinearRegression())
    ]
)

linear_scores = cross_val_score(
    linear_pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)

print("\nLINEAR REGRESSION")
print("Mean CV RMSE:", -linear_scores.mean())
print("CV RMSE standard deviation:", linear_scores.std())


# ---------------------------------
# 2. KNN Regression
# ---------------------------------

k_values = range(3, 32, 2)

knn_results = []

for k in k_values:

    knn_pipeline = Pipeline(
        steps=[
            ("preprocessing", clone(preprocessing_pipeline)),
            ("model", KNeighborsRegressor(n_neighbors=k))
        ]
    )

    scores = cross_val_score(
        knn_pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1
    )

    knn_results.append({
        "k": k,
        "mean_cv_rmse": -scores.mean()
    })


knn_results_df = pd.DataFrame(knn_results)

print("\nKNN CROSS-VALIDATION RESULTS")
print(knn_results_df.to_string(index=False))

best_k = knn_results_df.loc[
    knn_results_df["mean_cv_rmse"].idxmin(),
    "k"
]

print("\nBest K:", best_k)

# --------------------------------
# 3. TOP 3 LINEAR REGRESSION COEFFICIENTS
# --------------------------------

# Fit the complete pipeline on training data
linear_pipeline.fit(X_train, y_train)

# Get feature names after preprocessing
feature_names = (
    linear_pipeline.named_steps["preprocessing"]
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

# Get model coefficients
coefficients = linear_pipeline.named_steps["model"].coef_

# Create coefficient table
coef_df = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefficients
})

# Sort by absolute coefficient value
coef_df["absolute_coefficient"] = coef_df["coefficient"].abs()

top_3 = coef_df.sort_values(
    by="absolute_coefficient",
    ascending=False
).head(3)

print("\nTOP 3 LINEAR REGRESSION COEFFICIENTS")
print(top_3[["feature", "coefficient"]].to_string(index=False))

encoder = (
    linear_pipeline
    .named_steps["preprocessing"]
    .named_steps["preprocessor"]
    .named_transformers_["cat"]
    .named_steps["encoder"]
)

weather_baseline = encoder.categories_[1][encoder.drop_idx_[1]]

print("\nBaseline Weather Category:", weather_baseline)
