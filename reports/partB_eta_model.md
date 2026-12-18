# Part B – Delivery Time Prediction

## 1. Problem Framing

### Business Problem
The objective is to predict the delivery time of a Zomato order so that customers receive a reliable estimated time of arrival (ETA).

### Machine Learning Problem
- Problem Type: Supervised Learning – Regression
- Target Variable: `delivery_time_min`
- Evaluation Metric: Root Mean Squared Error (RMSE)
- Baseline Model: Training-set mean predictor.

### Baseline Results

The baseline model predicts the mean delivery time calculated from the training dataset for every test order.

| Metric | Value |
|---|---:|
| Training Mean | 53.9166 minutes |
| Baseline Test RMSE | 14.7496 minutes |
| Required RMSE Reduction | 30% |
| Maximum Acceptable Final RMSE | 10.3247 minutes |

### Success Criterion

The final ETA prediction model must reduce test RMSE by at least 30% compared with the baseline model.

The test dataset will only be used for final evaluation and will not be used for model selection or hyperparameter tuning.

## Stage 1 – Task 2: Leakage Register

The following columns are excluded from the final model input or transformed before model training to prevent leakage and avoid using unnecessary identifiers.

| Column | Decision | Reason |
|---|---|---|
| order_id | Excluded | Unique order identifier; not a predictive feature. |
| customer_id | Excluded | Customer identifier; not required for ETA prediction. |
| restaurant_id | Frequency encoded | Used to calculate restaurant frequency; raw identifier is not passed to the model. |
| order_ts | Transformed | Used to extract hour, cyclic time features and peak-hour flag. |
| delivery_time_min | Excluded from features | Target variable being predicted. |
| cancelled | Excluded | Outcome information; not available as a valid ETA input. |
| refund_issued | Excluded | Post-order outcome information; potential leakage. |
| is_value_outlier | Excluded | Data-quality indicator, not an operational ETA input. |
| prep_time_min | Kept | Assumed to represent the estimated preparation time available when the ETA is displayed. |
| rider_load | Kept | Assumed to represent the current rider workload available when the ETA is displayed. |

**Restaurant frequency encoding**

Restaurant frequency encoding uses no target information.

During validation and cross-validation experiments, a custom `RestaurantFrequencyTransformer` calculates restaurant frequencies using only the training portion of the data supplied to its `fit()` method. During cross-validation, each fold learns its own frequency mapping, preventing information from its validation fold from influencing the frequency feature.

For the final saved pipeline, restaurant frequencies are calculated using the complete training dataset containing 9,568 rows. The mapping is stored inside the pipeline and reused for new data. Unknown restaurant IDs receive a frequency of 0.

### Feature Availability Decisions

**prep_time_min — Provisionally retained**

Assumed to represent an estimated preparation duration available when the ETA prediction is requested. This assumption must be confirmed against the serving-time data source. Actual preparation duration measured after prediction must not be used.

**rider_load — Provisionally retained**

Assumed to represent the rider's workload snapshot available at prediction time. The serving system must use the workload value available at that moment, not a future or retrospectively updated value.

If either feature is unavailable at serving time, it must be removed from both training and inference pipelines.

## Task 3: Linear Regression and KNN Regression

### Objective
Linear Regression and K-Nearest Neighbors (KNN) regression models were implemented as baseline machine-learning approaches for delivery-time prediction.

Both models used the same preprocessing pipeline, including missing-value imputation, numerical feature scaling, and categorical encoding.

### Cross-Validation Methodology
- 5-fold cross-validation was used.
- KFold was configured with `shuffle=True` and `random_state=42`.
- KNN hyperparameter K was evaluated using odd values from 3 to 31.
- Model performance was measured using Root Mean Squared Error (RMSE).

### Linear Regression Results

Linear Regression achieved a mean cross-validation RMSE of approximately **4.7954 minutes**.

### KNN Results

| K | Mean CV RMSE |
|---:|---:|
| 3 | 7.6863 |
| 5 | 7.2897 |
| 7 | 7.1098 |
| 9 | 7.0307 |
| 11 | 6.9862 |
| 13 | 6.9833 |
| 15 | **6.9687** |
| 17 | 6.9807 |
| 19 | 6.9896 |
| 21 | 6.9984 |
| 23 | 7.0097 |
| 25 | 7.0269 |
| 27 | 7.0454 |
| 29 | 7.0652 |
| 31 | 7.0841 |

The best KNN configuration was **K = 15**, with a mean CV RMSE of approximately **6.9687 minutes**.

### Top Three Linear Regression Coefficients

| Feature | Coefficient |
|---|---:|
| `cat__weather_heavy_rain` | +14.0789 |
| `num__distance_km` | +11.2506 |
| `cat__weather_rain` | +6.0160 |

Interpretation:

1. Heavy rain has a positive coefficient, indicating higher predicted delivery time relative to the reference weather category.
2. Distance has a positive coefficient, indicating that longer delivery distances are associated with higher predicted delivery time. Since numerical features were standardized, this coefficient represents the effect of a one-standard-deviation increase in distance.
3. Rain also has a positive coefficient relative to the reference weather category.

Categorical coefficients are interpreted relative to the reference category omitted by OneHotEncoder.

### Conclusion

Linear Regression achieved better cross-validation performance than KNN in these experiments. Linear Regression obtained a mean CV RMSE of approximately 4.7954 minutes, while the best KNN model (K = 15) obtained approximately 6.9687 minutes.

Therefore, Linear Regression performed better than KNN for this ETA prediction experiment.

## Task 4: Regularisation

### 1. Objective

Ridge, Lasso and ElasticNet regression models were implemented to evaluate the effect of regularisation on delivery-time prediction.

The penalty strength (`alpha`) was selected using 5-fold cross-validation on the training dataset. Model performance was evaluated using Root Mean Squared Error (RMSE).

### 2. Cross-Validation Methodology

The following configuration was used:

- Cross-validation: 5-fold KFold.
- Shuffle: True.
- Random seed: 42.
- Alpha selection: Logarithmic grid.
- Number of alpha values: 10.
- Alpha range: 0.0001 to 10,000.
- Evaluation metric: Negative Root Mean Squared Error.

The same preprocessing pipeline was used for all three models. Numerical features were imputed and scaled, while categorical features were imputed and one-hot encoded.

### 3. Regularisation Model Results

| Model | Best Alpha | Mean CV RMSE |
|---|---:|---:|
| Ridge | 0.359381 | 4.794534 |
| Lasso | 0.005995 | 4.792400 |
| ElasticNet | 0.000774 | 4.794421 |

Lasso achieved the lowest mean cross-validation RMSE of **4.792400 minutes** among the three models.

### 4. Lasso Feature Selection

The best Lasso model was fitted using the selected alpha value of 0.005995.

The model produced the following results:

- Total features: 31
- Exact-zero coefficients: 5
- Non-zero coefficients: 26

The five features with exactly zero coefficients were:

| No. | Feature | Interpretation |
|---|---|---|
| 1 | `num__hour_sin` | The cyclic hour sine feature was assigned zero coefficient. |
| 2 | `cat__city_Mumbai` | The model assigns a zero coefficient to Mumbai relative to the omitted baseline city. |
| 3 | `cat__payment_mode_wallet` | No learned difference between wallet and the baseline payment mode. |
| 4 | `cat__cuisine_Pizza` | No learned difference between Pizza and the baseline cuisine. |
| 5 | `cat__distance_band_medium` | No learned difference between the medium distance band and the baseline distance band. |

For one-hot encoded categorical features, a zero coefficient means that the model does not learn an additional effect relative to the corresponding omitted baseline category, holding other features constant.

### 5. Ridge vs Lasso

**Ridge Regression (L2 Regularisation)**

Ridge uses the L2 penalty, which shrinks coefficient values towards zero. However, it generally does not make coefficients exactly zero. Therefore, most features remain in the model.

**Lasso Regression (L1 Regularisation)**

Lasso uses the L1 penalty, which can force some coefficients to become exactly zero. This provides automatic feature selection by removing features that contribute less to the model.

Therefore, Lasso can produce sparse models, whereas Ridge generally retains all features with smaller coefficient values.

### 6. Conclusion

Ridge, Lasso and ElasticNet were successfully implemented and evaluated using 5-fold cross-validation.

Lasso achieved the lowest mean CV RMSE of **4.792400 minutes**, with an optimal alpha of **0.005995**.

It also assigned exactly zero coefficients to 5 out of 31 features, demonstrating its ability to perform automatic feature selection.

Based on cross-validation RMSE, Lasso performed best among the three regularised models in this experiment.

## Task 5: Tree Ensembles

### 1. Objective

Random Forest and XGBoost regression models were implemented for delivery-time prediction.

Both models used the same ETA validation split, created using an 80/20 random split of the original training dataset with `random_state=42`.

Restaurant frequency encoding was implemented using a custom transformer. Frequency counts are learned separately within each training fold during cross-validation and from the training portion during validation.

### 2. ETA Validation Split

The following configuration was used:

- Original training dataset: 9,568 rows.
- Training split (80%): 7,654 rows.
- ETA validation split (20%): 1,914 rows.
- Random state: 42.
- Stratification: Not used.

The same validation split was reused for Random Forest and XGBoost.

### 3. Random Forest Regressor

A Random Forest Regressor was trained with the following configuration:

| Parameter | Value |
|---|---:|
| Number of estimators | 300 |
| Random state | 42 |
| Bootstrap | True |
| OOB scoring | True |
| Number of jobs | -1 |

#### Random Forest Performance

| Metric | Score |
|---|---:|
| Out-of-Bag R² | 0.8677 |
| ETA Validation R² | 0.8663 |

The OOB R² of 0.8677 indicates that the model explains approximately 86.77% of the variation in delivery time using out-of-bag predictions.

The validation R² of 0.8663 indicates that the model explains approximately 86.63% of the variation in delivery time on the separate validation dataset.

The close OOB and validation scores indicate consistent model performance.

### 4. Random Forest Feature Importance

Two feature-importance methods were used to identify the most influential features.

#### A. Impurity-Based Feature Importance

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | `num__distance_km` | 0.622205 |
| 2 | `num__prep_time_min` | 0.147504 |
| 3 | `num__distance_rain_interaction` | 0.066324 |
| 4 | `num__rider_load` | 0.028393 |
| 5 | `num__peak_hour` | 0.021533 |

Distance was the most important feature, followed by preparation time and the distance-rain interaction.

#### B. Permutation-Based Feature Importance

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | `distance_km` | 1.143990 |
| 2 | `prep_time_min` | 0.224028 |
| 3 | `weather` | 0.159018 |
| 4 | `order_ts` | 0.047974 |
| 5 | `rider_load` | 0.043452 |

Distance and preparation time were also the two most important features according to permutation importance.

#### Why the Two Methods May Disagree

Impurity-based importance measures the reduction in impurity contributed by a feature across tree splits, whereas permutation importance measures the decrease in validation performance when a feature is shuffled. Correlated features and differences in their calculation methods can therefore produce different rankings.

### 5. XGBoost Regressor with Early Stopping

An XGBoost Regressor was trained using the same ETA training and validation split.

The following configuration was used:

| Parameter | Value |
|---|---:|
| Number of estimators | 1,000 |
| Learning rate | 0.05 |
| Maximum depth | 6 |
| Subsample | 0.8 |
| Column sample by tree | 0.8 |
| Objective | `reg:squarederror` |
| Evaluation metric | RMSE |
| Early stopping rounds | 50 |
| Random state | 42 |

Early stopping was performed using the ETA validation dataset. The model stopped adding trees when validation performance no longer improved within the specified patience.

#### XGBoost Results

| Metric | Result |
|---|---:|
| Validation RMSE | 4.9479 minutes |
| Validation R² | 0.8804 |
| Best iteration | 111 |

The best iteration was 111, indicating that the best validation performance was achieved at that boosting iteration.

### 6. Model Comparison and Conclusion

Random Forest achieved an OOB R² of 0.8677 and an ETA validation R² of 0.8663.

XGBoost achieved a validation R² of 0.8804 and a validation RMSE of 4.9479 minutes, with the best iteration at 111.

XGBoost achieved a higher validation R² than Random Forest. Both models demonstrated useful predictive performance for delivery-time estimation.

Distance and preparation time were consistently identified as important features by both Random Forest feature-importance methods.

## Task 6: Hyperparameter Tuning and Experiment Tracking

### 1. Objective

Hyperparameter tuning was performed to improve ETA prediction performance and identify the best model configuration.

Two search strategies were implemented:

- Exhaustive GridSearchCV for Random Forest.
- RandomizedSearchCV for XGBoost.

Both experiments used the same ETA validation split and 5-fold cross-validation.

### 2. Dataset Split

| Dataset | Rows |
|---|---:|
| Original training dataset | 9,568 |
| Training split (80%) | 7,654 |
| Validation split (20%) | 1,914 |

The validation split was created using `random_state=42` and reused across the experiments.

Restaurant frequency encoding was implemented using a custom transformer. Frequency statistics are learned independently within each cross-validation training fold, preventing validation-fold observations from influencing the corresponding training-fold frequency statistics.

### 3. Random Forest GridSearchCV

An exhaustive GridSearchCV experiment was conducted using 8 hyperparameter configurations and 5-fold cross-validation.

The search evaluated combinations of:

- `n_estimators`: 200, 300
- `max_depth`: None, 15
- `min_samples_leaf`: 1, 2

**Best Random Forest Configuration**

| Parameter | Best Value |
|---|---:|
| Number of estimators | 300 |
| Maximum depth | 15 |
| Minimum samples per leaf | 2 |

Best cross-validation RMSE: **5.3637 minutes**.

### 4. XGBoost RandomizedSearchCV

RandomizedSearchCV was performed using 20 randomly sampled hyperparameter configurations and 5-fold cross-validation.

The search explored:

- Number of estimators
- Maximum depth
- Learning rate
- Subsample
- Column sample by tree
- Minimum child weight
- L2 regularization (`reg_lambda`)

**Best XGBoost Configuration**

| Parameter | Best Value |
|---|---:|
| Number of estimators | 579 |
| Maximum depth | 4 |
| Learning rate | 0.027278 |
| Subsample | 0.709429 |
| Column sample by tree | 0.776820 |
| Minimum child weight | 2 |
| L2 regularization | 0.985511 |

Best experiment: `XGB_RANDOM_17`.

### 5. Best XGBoost Performance

| Metric | Result |
|---|---:|
| Cross-validation RMSE Mean | 4.938648 |
| Cross-validation RMSE Standard Deviation | 0.114625 |
| ETA Validation RMSE | 4.912544 |

The selected XGBoost configuration achieved the lowest cross-validation RMSE among the tested configurations.

### 6. Experiment Tracking

All tuning experiments were recorded in:

`experiments/experiment_log.csv`

The experiment log contains:

| Experiment Type | Number of Runs |
|---|---:|
| Random Forest GridSearchCV | 8 |
| XGBoost RandomizedSearchCV | 20 |
| Total tuning experiments | 28 |
| Final evaluation | 1 |
| Total records | 29 |

The experiment log records:

- Run ID and model name.
- Dataset version using SHA-256.
- Hyperparameters in JSON format.
- Cross-validation RMSE mean and standard deviation.
- Validation RMSE.
- Final test RMSE, MAE and R².

Test metrics are recorded only in the single `FINAL` row. All tuning experiment rows have empty test metric fields.

The dataset SHA-256 hash is:

`8fc6af94f30a8fff49fcc2371134952f8dd7baa3da6c13c0413a3f52b0bd4780`

### 7. Final Model Evaluation

The selected configuration, `XGB_RANDOM_17`, was used for the final model evaluation.

The existing FINAL test metrics were preserved from the original final evaluation.

| Metric | Final Test Result |
|---|---:|
| RMSE | 4.955461 minutes |
| MAE | 3.594660 minutes |
| R² | 0.887114 |

| Baseline RMSE | 14.7496 minutes |
| Required RMSE threshold (30% reduction) | 10.3247 minutes |
| Final test RMSE | 4.955461 minutes |
| Target achieved | Yes |

The final test RMSE is approximately 66.4% lower than the baseline RMSE of 14.7496 minutes, exceeding the required 30% improvement target.

### 8. Conclusion

XGBoost achieved the best cross-validation and validation performance among the configurations evaluated.

The experiment-tracking process maintains reproducibility through dataset hashing, recorded hyperparameters and separate validation and test metrics.

The final experiment log contains 28 tuning experiments and exactly one FINAL evaluation record.

## Task 7: Residual and Segment Analysis

### 1. Overall Test Residual Analysis

Residuals were calculated as actual delivery time minus predicted delivery time.

| Metric | Result |
|---|---:|
| Total test orders | 2,392 |
| Residual mean | 0.0343 minutes |
| Residual standard deviation | 4.9727 minutes |

The residual mean is close to zero, indicating that the model has very little overall systematic prediction bias. The residual standard deviation is approximately 4.97 minutes.

### 2. RMSE by City

| City | Orders | RMSE (minutes) | Residual STD |
|---|---:|---:|---:|
| Pune | 473 | 5.5963 | 5.5974 |
| Hyderabad | 426 | 5.0348 | 5.0407 |
| Bengaluru | 518 | 4.8520 | 4.8566 |
| Mumbai | 525 | 4.7218 | 4.7240 |
| Delhi | 450 | 4.6222 | 4.6220 |

Pune has the highest RMSE at 5.5963 minutes, while Delhi has the lowest at 4.6222 minutes. This indicates that prediction accuracy varies across cities.

### 3. RMSE by Distance Band

Distance bands were defined as follows:

- Short: Distance ≤ 2 km
- Medium: 2 km < Distance ≤ 5 km
- Long: Distance > 5 km

| Distance Band | Orders | RMSE (minutes) | Residual STD |
|---|---:|---:|---:|
| Short | 540 | 3.5639 | 3.5670 |
| Medium | 1,075 | 4.0203 | 4.0218 |
| Long | 686 | 5.1337 | 5.1375 |

The results show a widening error pattern as delivery distance increases. RMSE rises from 3.5639 minutes for short-distance orders to 5.1337 minutes for long-distance orders.

### 4. Missing Distance Analysis

A total of 91 test orders had missing distance values. These orders were excluded from the three distance bands and evaluated separately.

| Category | Orders | RMSE (minutes) | Residual STD |
|---|---:|---:|---:|
| Distance Missing | 91 | 13.5923 | 13.6675 |

The missing-distance segment has substantially higher prediction error than the other distance groups.

### 5. Business Interpretation

The overall test RMSE is approximately 4.96 minutes, meaning that the model's typical prediction error is around five minutes in RMSE terms. Delivery estimates should communicate greater uncertainty for long-distance orders and especially for orders with missing distance information.

### 6. Model Limitations

The model is less reliable for orders with missing distance information, where RMSE increases to 13.5923 minutes, and for long-distance deliveries compared with short-distance deliveries. Prediction accuracy also varies by city, with Pune showing the highest city-wise RMSE, suggesting that local traffic and operational conditions may not be fully captured by the available features.

### Model Security Warning

The saved model file uses Joblib serialization. Model files must only be loaded from trusted sources because loading an untrusted Joblib or pickle file can execute malicious code.
