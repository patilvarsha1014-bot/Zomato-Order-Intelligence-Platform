import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import KFold, GridSearchCV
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

# Define logarithmic alpha grid (10 values)
alpha_grid = np.logspace(-4, 4, 10)

print("Alpha values:", alpha_grid)

# Define the three regularized models
models = {
    "Ridge": Ridge(),
    "Lasso": Lasso(max_iter=20000),
    "ElasticNet": ElasticNet(max_iter=20000)
}

results = []

# Perform GridSearchCV for each model
for model_name, model in models.items():

    pipeline = Pipeline([
        ("preprocessing", clone(preprocessing_pipeline)),
        ("model", model)
    ])

    param_grid = {
        "model__alpha": alpha_grid
    }

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)

    best_cv_rmse = -grid_search.best_score_

    results.append({
        "Model": model_name,
        "Best Alpha": grid_search.best_params_["model__alpha"],
        "Best CV RMSE": best_cv_rmse
    })

    print(f"\n{model_name} Results")
    print("Best Alpha:", grid_search.best_params_["model__alpha"])
    print("Best CV RMSE:", best_cv_rmse)

# Display comparison
results_df = pd.DataFrame(results)

print("\nRegularization Model Comparison:")
print(results_df.to_string(index=False))

# Get the best alpha selected for Lasso
lasso_alpha = results_df.loc[
    results_df["Model"] == "Lasso",
    "Best Alpha"
].iloc[0]

# Build and train the best Lasso pipeline
best_lasso_pipeline = Pipeline([
    ("preprocessing", clone(preprocessing_pipeline)),
    ("model", Lasso(alpha=lasso_alpha, max_iter=20000))
])

best_lasso_pipeline.fit(X_train, y_train)

# Get feature names and coefficients
feature_names = (
    best_lasso_pipeline
    .named_steps["preprocessing"]
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

lasso_coefficients = (
    best_lasso_pipeline
    .named_steps["model"]
    .coef_
)

# Identify exact-zero coefficients
zero_mask = lasso_coefficients == 0

zero_features = feature_names[zero_mask]
zero_count = zero_mask.sum()

print("\nLasso Feature Selection:")
print("Total features:", len(feature_names))
print("Exact-zero coefficients:", zero_count)
print("Features removed by Lasso:")

for feature in zero_features:
    print("-", feature)
