# Project Decision Records and Risk Register

## 1. Purpose

This document records important technical and operational decisions made during the development of the Zomato Order Intelligence Platform.

Each decision includes its context, selected decision and consequences.

---

## 2. Decision Records

### DR-001: Selection of ETA Prediction Model

**Context:**

Multiple regression algorithms were evaluated for delivery-time prediction, including Linear Regression, KNN, Ridge, Lasso, ElasticNet, Random Forest and XGBoost.

The project required a model with reliable prediction accuracy and a minimum 30% reduction in RMSE compared with the baseline.

**Decision:**

XGBoost Regressor was selected using the best hyperparameter configuration from RandomizedSearchCV.

The selected experiment was `XGB_RANDOM_17`.

**Evidence:**

- Cross-validation RMSE: 4.938648 minutes.
- Final test RMSE: 4.955461 minutes.
- Final test MAE: 3.594660 minutes.
- Final test R²: 0.887114.

**Consequences:**

- The model achieved approximately 66.4% lower test RMSE than the baseline.
- The selected model was saved for API integration.
- The model requires continued monitoring for data drift and prediction accuracy.

---

### DR-002: Selection of Cancellation-Risk Model

**Context:**

Cancellation data is highly imbalanced, with only approximately 6.56% cancelled orders in the test dataset.

Accuracy alone would not adequately measure the model's ability to detect cancelled orders.

**Decision:**

Default Logistic Regression was selected because it achieved the highest mean PR-AUC during five-fold stratified cross-validation.

**Evidence:**

- Mean cross-validation PR-AUC: 0.2611.
- Second-best mean PR-AUC: 0.2521.
- The difference between the two leading models was smaller than the leading model's fold standard deviation.

**Consequences:**

- The model was selected according to the specified PR-AUC criterion.
- The result is a near-tie, so the selection is not evidence of a decisive performance advantage.
- The model's precision and recall must be monitored after deployment.

---

### DR-003: Business-Cost-Based Cancellation Threshold

**Context:**

A default classification threshold of 0.50 produced low cancellation recall.

The project assigned different business costs to false-negative and false-positive predictions.

**Decision:**

A threshold of 0.09 was selected using five-fold out-of-fold training probabilities.

The cost assumptions were:

- False Negative: ₹120.
- False Positive: ₹15.

**Evidence:**

| Metric | Threshold 0.09 | Threshold 0.50 |
|---|---:|---:|
| Test Precision | 0.1956 | 0.6500 |
| Test Recall | 0.6178 | 0.0828 |
| Test Cost per 1,000 Orders | ₹5,512.12 | ₹7,267.98 |

**Consequences:**

- More cancelled orders are identified.
- False-positive predictions increase.
- The model requires operational confirmation and human oversight.
- The selected threshold must be reviewed if business costs or cancellation patterns change.

---

### DR-004: Privacy-Conscious Prediction Logging

**Context:**

Prediction monitoring requires operational information such as model version, prediction output and response latency.

Storing customer or order identifiers is unnecessary for basic model monitoring.

**Decision:**

Prediction logs should store no direct identifiers or raw customer request bodies.

Only operational monitoring fields should be retained.

**Consequences:**

- Reduces unnecessary exposure of personal information.
- Supports monitoring without storing customer identities.
- Limits the ability to trace individual predictions back to customers, which is an intentional privacy protection.

---

### DR-005: Human Oversight for Cancellation Predictions

**Context:**

The cancellation-risk model produces false positives, and its city-wise fairness evaluation identified a selection ratio below 0.80.

Automatic intervention could inconvenience customers or create unfair outcomes.

**Decision:**

Cancellation-risk predictions should support operational decisions rather than automatically cancel orders or penalise customers.

High-risk cases should be escalated for human review.

**Consequences:**

- Customers receive more appropriate support.
- Human staff can review uncertain predictions.
- Operational intervention may increase support workload and associated costs.
- Fairness and model performance require continuous monitoring.

---

## 3. Risk Register

| Risk ID | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R-001 | ETA prediction accuracy decreases because of data drift | Medium | High | Monitor PSI and prediction errors; retrain when necessary. |
| R-002 | Cancellation model generates excessive false positives | High | Medium | Monitor precision, recall and business cost; review threshold periodically. |
| R-003 | Different cancellation detection rates across cities | Medium | High | Conduct city-wise fairness audits and investigate data quality. |
| R-004 | Personal information appears in prediction logs | Medium | High | Exclude identifiers and raw request bodies; restrict log access. |
| R-005 | Preparation time or rider workload is unavailable at prediction time | Medium | High | Validate feature availability before deployment. |
| R-006 | API or model-serving failure | Medium | High | Implement health checks, error monitoring and pipeline verification. |
| R-007 | High-risk predictions cause unnecessary customer contact | Medium | Medium | Use human oversight and monitor false-positive rates. |
| R-008 | Unauthorised access to saved model files | Low | High | Restrict access and load serialized models only from trusted sources. |

---

## 4. Risk Review and Monitoring

The risk register should be reviewed periodically and whenever a significant model, data or operational change occurs.

The team should:

1. Monitor ETA prediction error and cancellation classification metrics.
2. Review data drift reports.
3. Audit city-wise fairness metrics.
4. Check prediction logs for personal information.
5. Validate model inputs and feature availability.
6. Review human intervention outcomes and operational costs.

---

## 5. Final Conclusion

The project decisions prioritise predictive performance, business cost, privacy, fairness and responsible human oversight.

The ETA model provides delivery-time estimates, while the cancellation-risk model identifies orders that may require additional attention.

Both models should remain under continuous monitoring. Predictions must support human decision-making rather than replace it in sensitive operational situations.
