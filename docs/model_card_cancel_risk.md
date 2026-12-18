# Model Card: Order Cancellation Risk Prediction

## 1. Model Overview

| Attribute | Details |
|---|---|
| Project | Zomato Order Intelligence Platform |
| Model name | Logistic Regression – Default |
| Model type | Supervised Machine Learning – Binary Classification |
| Target variable | cancelled |
| Positive class | 1 – Cancelled |
| Negative class | 0 – Not Cancelled |
| Selected threshold | 0.09 |
| Evaluation dataset | Held-out test dataset |

## 2. Intended Use

The model estimates the probability that an order will be cancelled.

Intended uses:
- Identifying orders that may require additional attention.
- Supporting proactive customer confirmation.
- Helping support teams prioritise potentially risky orders.
- Improving operational awareness of cancellation patterns.

The prediction is intended to support human decision-making. It must not automatically cancel orders or penalise customers, restaurants or delivery partners.

## 3. Training Data

| Dataset | Orders |
|---|---:|
| Training | 9,568 |
| Testing | 2,392 |
| Total | 11,960 |

### Class Distribution

| Dataset | Not Cancelled | Cancelled |
|---|---:|---:|
| Training | 8,942 | 626 |
| Testing | 2,235 | 157 |

The test cancellation rate is approximately 6.56%, indicating class imbalance.

### Important Features

- Order value.
- Delivery distance.
- Number of items.
- Preparation time.
- Rider workload.
- Promotion usage.
- Restaurant rating and frequency.
- Weather.
- City.
- Payment mode.
- Time-based features.

### Leakage Prevention

The following columns are excluded:

- order_id
- customer_id
- cancelled from model inputs
- refund_issued
- delivery_time_min
- is_value_outlier

Restaurant IDs are transformed into training-data frequency features.

Preparation time and rider workload are provisionally retained and must represent information available at prediction time.

## 4. Model Selection

Five classification approaches were compared using stratified five-fold cross-validation.

| Model | Mean PR-AUC |
|---|---:|
| Logistic Regression – Default | 0.2611 |
| Logistic Regression – Balanced | 0.2521 |
| Logistic Regression – SMOTE | 0.2486 |
| Random Forest – Balanced | 0.2327 |
| XGBoost – Weighted | 0.2331 |

Default Logistic Regression achieved the highest mean PR-AUC and was selected.

The difference between the two leading models was smaller than the leading model's cross-validation standard deviation. Therefore, the result should be treated as a near-tie rather than a decisive advantage.

## 5. Overall Model Performance

### Test Performance at Selected Threshold

Selected threshold: 0.09.

| Metric | Test Result |
|---|---:|
| Precision | 0.1956 |
| Recall | 0.6178 |
| True Positives | 97 |
| False Positives | 399 |
| True Negatives | 1,836 |
| False Negatives | 60 |
| Cost per 1,000 orders | ₹5,512.12 |

### Comparison with Default Threshold

| Metric | Threshold 0.09 | Threshold 0.50 |
|---|---:|---:|
| Precision | 0.1956 | 0.6500 |
| Recall | 0.6178 | 0.0828 |
| False Positives | 399 | 7 |
| False Negatives | 60 | 144 |
| Cost per 1,000 orders | ₹5,512.12 | ₹7,267.98 |

The selected threshold increases cancellation detection but also increases false-positive predictions.

The threshold was selected using five-fold out-of-fold training probabilities, not the test set.

### Business Cost Definition

| Error Type | Cost |
|---|---:|
| False Negative | ₹120 |
| False Positive | ₹15 |

The selected threshold reduced the estimated test-set cost by ₹1,755.86 per 1,000 orders compared with the default threshold.

## 6. Performance by Segment

### 6.1 City-wise Performance at Threshold 0.09

| City | Orders | Actual Cancellations | Selection Rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 0.2104 | 0.5758 | 0.1856 | 0.1743 |
| Delhi | 450 | 25 | 0.1844 | 0.5600 | 0.1624 | 0.1687 |
| Hyderabad | 426 | 29 | 0.1854 | 0.7241 | 0.1461 | 0.2658 |
| Mumbai | 525 | 29 | 0.2552 | 0.6897 | 0.2298 | 0.1493 |
| Pune | 473 | 41 | 0.1924 | 0.5610 | 0.1574 | 0.2527 |

### 6.2 Fairness Metrics

| Metric | Result |
|---|---:|
| Demographic Parity Difference | 0.0708 |
| Equal Opportunity Difference | 0.1641 |
| Selection Ratio | 0.7226 |
| 80% Selection Ratio Check | Flagged |

The selection ratio is below 0.80, indicating a potential fairness concern that requires investigation.

City-wise cancellation counts are relatively small, so the estimated TPR values may be unstable.

## 7. Explainability

SHAP analysis was performed using a tree-based XGBoost model as an explainability analysis.

The most influential features identified were:

| Rank | Feature |
|---|---|
| 1 | Rider load |
| 2 | Distance |
| 3 | Order value |
| 4 | Cash-on-delivery payment mode |
| 5 | Promotion usage |

These findings describe the XGBoost explainability analysis and should not be interpreted as coefficients or feature contributions from the selected Logistic Regression model.

## 8. Model Limitations

1. The dataset has an imbalanced cancellation distribution.
2. The selected threshold produces many false-positive predictions.
3. Model precision is relatively low at the business-selected threshold.
4. Performance varies across cities.
5. City-wise fairness estimates may be unstable because the number of actual cancellations is small.
6. The model depends on the quality and availability of operational features.
7. Changes in customer behaviour or delivery operations may reduce future performance.

## 9. Ethical Considerations

- Risk predictions must not be used to penalise customers.
- A high predicted cancellation probability does not prove that a customer intends to cancel.
- Human support staff should review high-risk cases.
- City-wise performance differences should be monitored.
- Customer identifiers must not be stored in prediction logs.
- Prediction decisions should be explainable and auditable.
- Customer confirmation messages should be neutral and non-discriminatory.

## 10. Monitoring and Maintenance

The following should be monitored:

- Cancellation prediction rate.
- Precision and recall.
- False-positive and false-negative counts.
- City-wise selection rates and TPR.
- Input data drift.
- Model prediction latency.
- Changes in cancellation patterns.

The model should be reviewed when significant drift, fairness concerns or sustained performance deterioration occurs.

## 11. Conclusion

The selected Logistic Regression model achieved a cross-validated PR-AUC of 0.2611.

At the selected threshold of 0.09, test recall was 0.6178 and precision was 0.1956. The threshold reduced the estimated business cost compared with the default threshold, but generated more false positives.

The model should be used as a decision-support system with human oversight, fairness monitoring and privacy safeguards.
