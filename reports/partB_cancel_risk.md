## 1. Framing and Imbalance Diagnostics

The positive class is `cancelled = 1`, representing an order that gets cancelled.

### Class Distribution

| Dataset | Not Cancelled (0) | Cancelled (1) | Total |
|---|---:|---:|---:|
| Training | 8,942 | 626 | 9,568 |
| Testing | 2,235 | 157 | 2,392 |

The cancellation rate in the test set is 6.56%, indicating a significant class imbalance.

### Baseline Performance

| Metric | Result |
|---|---:|
| Never-cancelled dummy classifier accuracy | 0.9344 |
| No-skill precision-recall AUC | 0.0656 |

A dummy classifier achieves 93.44% accuracy simply by predicting that every order will be completed, demonstrating why accuracy is misleading for this imbalanced dataset. ROC-AUC can also hide poor performance on the rare positive class, so precision-recall AUC is preferred because it focuses on the precision and recall of cancelled orders.

## 2. Leakage Audit with Evidence

### 2.1 Deliberately Leaky Experiment

A plain Logistic Regression model was trained using `refund_issued` and `delivery_time_min` as additional features.

| Experiment | Test ROC-AUC |
|---|---:|
| Logistic Regression with leakage features | 0.9979 |

This score is a reporting-only demonstration and must not be interpreted as valid order-time predictive performance.

### 2.2 Leakage Register

| Column | Decision | Reason |
|---|---|---|
| `order_id` | Excluded | Unique order identifier, not a predictive feature. |
| `customer_id` | Excluded | Customer identifier; raw ID is not used. |
| `restaurant_id` | Transformed | Raw ID excluded; restaurant frequency is derived from training data. |
| `order_ts` | Transformed | Used to derive hour, cyclic time and peak-hour features. |
| `cancelled` | Excluded from features | Target variable being predicted. |
| `refund_issued` | Excluded | Refund status is a post-order outcome unavailable at order time. |
| `delivery_time_min` | Excluded | Actual delivery duration is known only after delivery. |
| `is_value_outlier` | Excluded | Data-quality flag, not an order-time operational feature. |
| `prep_time_min` | Retained provisionally | Assumed to represent estimated preparation time available when the prediction is made. |
| `rider_load` | Retained provisionally | Assumed to represent the current rider workload snapshot available at prediction time. |

### 2.3 Final Feature Availability Decision

The two leakage columns, `refund_issued` and `delivery_time_min`, are removed from all subsequent cancellation-risk models. The leak-free feature set uses only information assumed to be available at prediction time.

The availability of `prep_time_min` and `rider_load` must be verified against actual serving-time data. Their observed post-order values must never be used as substitutes for order-time estimates or snapshots.

## 3. Logistic Regression

Two Logistic Regression models were evaluated using the leak-free feature set and a default classification threshold of 0.5.

### 3.1 Default Logistic Regression

Confusion matrix:

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 2228 | 7 |
| Actual 1 | 144 | 13 |

| Metric | Score |
|---|---:|
| Precision | 0.6500 |
| Recall | 0.0828 |
| F1-score | 0.1469 |

The default model has high precision but low recall. It identifies only 13 of the 157 cancelled test orders.

### 3.2 Five-Test-Order Prediction Comparison

| Actual Class | Predicted Class | Predicted Probability |
|---:|---:|---:|
| 0 | 0 | 0.022382 |
| 0 | 0 | 0.202382 |
| 0 | 0 | 0.010465 |
| 0 | 0 | 0.007204 |
| 1 | 1 | 0.552317 |

The predicted class is obtained by applying the 0.5 threshold to the predicted probability. The probability represents the model's estimated likelihood of cancellation, whereas the predicted class is the resulting binary decision.

### 3.3 Class-Weighted Logistic Regression

The second model used `class_weight="balanced"`, which assigns weights inversely proportional to class frequencies.

Confusion matrix:

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 1652 | 583 |
| Actual 1 | 44 | 113 |

| Metric | Score |
|---|---:|
| Precision | 0.1624 |
| Recall | 0.7197 |
| F1-score | 0.2649 |

Class weighting increased recall from 0.0828 to 0.7197, identifying substantially more cancelled orders. However, precision decreased because the model generated more false-positive predictions.

### 3.4 Manual Metric Verification

Precision, recall and F1 were independently calculated from TP, FP and FN values obtained from each confusion matrix.

All manual calculations matched the corresponding scikit-learn metrics. All six numerical assertions passed successfully.

## 4. Cross-Validation and Resampling

Five classification approaches were compared using stratified five-fold cross-validation on the training dataset.

The folds were generated using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. The same folds were used for all five approaches.

### 4.1 Cross-Validation Results

| Model | Mean Precision | Mean Recall | Mean F1 | Mean PR-AUC | PR-AUC Std | Mean ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression — Default | 0.5212 | 0.0559 | 0.1005 | 0.2611 | 0.0377 | 0.7790 |
| Logistic Regression — Balanced | 0.1542 | 0.6822 | 0.2514 | 0.2521 | 0.0351 | 0.7770 |
| Logistic Regression — SMOTE | 0.1524 | 0.6806 | 0.2490 | 0.2486 | 0.0336 | 0.7745 |
| Random Forest — Balanced | 0.4609 | 0.0895 | 0.1487 | 0.2327 | 0.0213 | 0.7560 |
| XGBoost — Weighted | 0.1935 | 0.5049 | 0.2796 | 0.2331 | 0.0222 | 0.7544 |

### 4.2 SMOTE Implementation

SMOTE was implemented using `imblearn.pipeline.Pipeline`.

The pipeline applies feature engineering and preprocessing before SMOTE, followed by Logistic Regression. During each cross-validation iteration, SMOTE is fitted only on the transformed training fold. The validation fold is never oversampled.

Restaurant-frequency features are also learned separately within each training fold using `RestaurantFrequencyTransformer`.

The test dataset was not used during this cross-validation comparison.

### 4.3 Best Model Selection

The default Logistic Regression achieved the highest mean precision-recall AUC of 0.2611.

The second-best approach was class-weighted Logistic Regression, with a mean PR-AUC of 0.2521.

The difference between the two leading approaches is 0.0090, which is smaller than the leading model's fold standard deviation of 0.0377. Therefore, the two approaches are a near-tie in this comparison.

Nevertheless, default Logistic Regression was selected because it achieved the highest mean cross-validated PR-AUC, following the specified selection criterion.

Although XGBoost achieved the highest mean F1-score of 0.2796, it did not achieve the highest mean PR-AUC.

## 5. Interpretable Decision Tree and Pruning

Two decision tree classifiers using the Gini criterion were evaluated.

### 5.1 Unpruned Decision Tree

The first decision tree was trained without a maximum depth restriction.

| Metric | Result |
|---|---:|
| Training PR-AUC | 1.0000 |
| Test PR-AUC | 0.0766 |
| Train-test gap | 0.9234 |

The unpruned tree achieved perfect training performance but poor test performance, indicating severe overfitting.

### 5.2 Pruned Decision Tree

The second tree controlled growth using `max_depth=4` and `min_samples_leaf=50`.

| Metric | Result |
|---|---:|
| Maximum depth | 4 |
| Number of leaves | 14 |
| Training PR-AUC | 0.2033 |
| Test PR-AUC | 0.2041 |
| Train-test gap | -0.0008 |

The pruned tree achieved a much smaller train-test gap and improved test PR-AUC from 0.0766 to 0.2041.

### 5.3 Train-Test Gap Comparison

| Model | Train-Test Gap |
|---|---:|
| Unpruned tree | 0.9234 |
| Pruned tree | -0.0008 |
| Gap reduction | 0.9242 |

Pruning substantially reduced overfitting. The slightly negative pruned gap indicates that test PR-AUC was marginally higher than training PR-AUC.

### 5.4 Root Gini Impurity Verification

The root-node Gini impurity was calculated manually using the class proportions.

| Class | Count | Proportion |
|---|---:|---:|
| Not cancelled (0) | 8,942 | 0.9345736 |
| Cancelled (1) | 626 | 0.0654264 |

| Calculation | Result |
|---|---:|
| Manual root Gini | 0.12229160957371832 |
| Library root Gini | 0.12229160957371843 |

The manual calculation matched the decision tree library's root impurity within the required tolerance of 1e-9. The numerical assertion passed successfully.

### 5.5 Pruned Decision Tree Rules

The following rules were extracted from the pruned tree using `export_text`, with a maximum displayed depth of four.

```text
|--- num__distance_km <= 8.27
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 1073.50
|   |   |   |--- num__rider_load <= 2.50
|   |   |   |   |--- class: 0
|   |


## 6. Threshold Tuning by Business Cost

### 6.1 Business Cost Definition

The operational costs used for threshold optimization were:

| Error Type | Business Cost |
|---|---:|
| False Negative — cancellation not flagged | ₹120 |
| False Positive — completed order flagged | ₹15 |

Expected cost per 1,000 orders was calculated by multiplying false negatives by ₹120 and false positives by ₹15, dividing the total by the number of orders, and scaling to 1,000 orders.

### 6.2 Training Out-of-Fold Threshold Selection

Five-fold out-of-fold predicted probabilities were generated using the selected default Logistic Regression model.

The threshold search covered values from 0.05 to 0.95 in increments of 0.01. Threshold selection used training out-of-fold predictions only.

| Metric | Result |
|---|---:|
| Number of OOF predictions | 9,568 |
| Selected threshold | 0.09 |
| Minimum training OOF cost per 1,000 orders | ₹5,679.87 |

The threshold of 0.09 achieved the lowest expected business cost on the training out-of-fold predictions.

### 6.3 Test Evaluation at the Tuned Threshold

The selected threshold of 0.09 was applied unchanged to the test dataset.

Confusion matrix:

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 1836 | 399 |
| Actual 1 | 60 | 97 |

| Metric | Result |
|---|---:|
| Precision | 0.1956 |
| Recall | 0.6178 |
| False Positives | 399 |
| False Negatives | 60 |
| Cost per 1,000 orders | ₹5,512.12 |

### 6.4 Test Evaluation at Default Threshold

For comparison, the default threshold of 0.50 was also evaluated.

Confusion matrix:

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 2228 | 7 |
| Actual 1 | 144 | 13 |

| Metric | Result |
|---|---:|
| Precision | 0.6500 |
| Recall | 0.0828 |
| False Positives | 7 |
| False Negatives | 144 |
| Cost per 1,000 orders | ₹7,267.98 |

### 6.5 Business Comparison

| Metric | Threshold 0.09 | Threshold 0.50 |
|---|---:|---:|
| Precision | 0.1956 | 0.6500 |
| Recall | 0.6178 | 0.0828 |
| False Positives | 399 | 7 |
| False Negatives | 60 | 144 |
| Cost per 1,000 orders | ₹5,512.12 | ₹7,267.98 |

The tuned threshold reduced the test-set expected cost by ₹1,755.86 per 1,000 orders compared with the default threshold.

It substantially improved cancellation detection by increasing recall from 0.0828 to 0.6178. This came at the cost of lower precision and more false-positive confirmation calls.

The threshold was selected exclusively from training out-of-fold predictions and then applied unchanged to the test set.

### 6.6 Saved Threshold

The selected threshold and business cost settings were saved to:

`models/cancel_threshold.json`

## 7. SHAP Explainability

XGBoost was used for SHAP explainability because Task 15 requires a tree-based model. The model was fitted on the complete training dataset using the leak-free feature set.

SHAP TreeExplainer was used to calculate global and individual feature contributions.

### 7.1 Global Feature Importance

The five most important features were identified using mean absolute SHAP values.

| Rank | Feature | Mean Absolute SHAP |
|---:|---|---:|
| 1 | `num__rider_load` | 0.519049 |
| 2 | `num__distance_km` | 0.516104 |
| 3 | `num__order_value_inr` | 0.505405 |
| 4 | `cat__payment_mode_cod` | 0.430832 |
| 5 | `num__promo_used` | 0.248849 |

Rider load, distance and order value have the highest average influence on the model's predictions.

### 7.2 Highest-Risk Test Order

- Order ID: 110762
- Cancellation probability: 0.945877
- Base value: 0.204901
- Raw XGBoost margin: 2.860845

| Feature | SHAP Contribution | Effect |
|---|---:|---|
| `num__order_value_inr` | +0.853325 | Increases risk |
| `cat__payment_mode_cod` | +0.718681 | Increases risk |
| `num__rider_load` | +0.596627 | Increases risk |

**Operations interpretation:** This order has a very high predicted cancellation risk, with order value, cash-on-delivery payment and rider workload contributing positively to the model's risk estimate.

### 7.3 Median-Risk Test Order

- Order ID: 100283
- Cancellation probability: 0.210624
- Base value: 0.204901
- Raw XGBoost margin: -1.321166

| Feature | SHAP Contribution | Effect |
|---|---:|---|
| `num__rider_load` | +0.607099 | Increases risk |
| `num__order_value_inr` | -0.526018 | Decreases risk |
| `num__distance_km` | -0.473119 | Decreases risk |

**Operations interpretation:** Rider workload increases the predicted cancellation risk, but order value and delivery distance reduce the overall risk estimate.

### 7.4 Lowest-Risk Test Order

- Order ID: 108288
- Cancellation probability: 0.001909
- Base value: 0.204901
- Raw XGBoost margin: -6.259098

| Feature | SHAP Contribution | Effect |
|---|---:|---|
| `num__order_value_inr` | -2.249891 | Decreases risk |
| `num__rating` | -0.847214 | Decreases risk |
| `num__distance_km` | -0.672632 | Decreases risk |

**Operations interpretation:** This order has a very low predicted cancellation risk, with order value, customer rating and distance all contributing negatively to the model's risk estimate.

### 7.5 SHAP Additivity Verification

For each selected order, the base value plus the sum of all SHAP feature contributions was compared against the XGBoost raw output obtained using `predict(output_margin=True)`.

| Order | Base + SHAP Sum | Raw XGBoost Margin | Verification |
|---|---:|---:|---|
| Highest risk | 2.860847 | 2.860845 | Passed |
| Median risk | -1.321166 | -1.321166 | Passed |
| Lowest risk | -6.259100 | -6.259098 | Passed |

All three numerical assertions passed within the required tolerance of 1e-4.

The verification used raw log-odds margins rather than predicted probabilities.

### 7.6 Saved SHAP Outputs

The following files were generated:

- `reports/cancel_shap_global_importance.csv`
- `reports/cancel_shap_order_explanations.json`
