# Model Card: ETA Prediction Model

## 1. Model Overview

| Attribute | Details |
|---|---|
| Project | Zomato Order Intelligence Platform |
| Model name | XGBoost Regressor |
| Model type | Supervised Machine Learning – Regression |
| Target variable | delivery_time_min |
| Prediction output | Estimated delivery time in minutes |
| Final experiment | XGB_RANDOM_17 |
| Evaluation dataset | Held-out test dataset |

## 2. Intended Use

The model predicts the estimated delivery time of a Zomato order using operational information available when the prediction is requested.

Intended uses:
- Providing estimated delivery times to customers.
- Helping delivery operations understand expected delivery duration.
- Supporting operational planning and delivery monitoring.

The model is intended as a decision-support tool. Its predictions should not be treated as guaranteed delivery times.

## 3. Training Data

- Training dataset: 9,568 orders.
- Test dataset: 2,392 orders.
- Dataset split: Separate training and test datasets.
- Dataset version: SHA-256 tracked in the experiment log.
- Validation: 5-fold cross-validation and a separate validation split.

### Important Features

- Delivery distance.
- Estimated preparation time.
- Rider workload.
- Weather conditions.
- Order value and number of items.
- Restaurant frequency.
- Time-based features.
- City and restaurant characteristics.

### Leakage Prevention

The following columns are excluded from model inputs:

- order_id
- customer_id
- delivery_time_min
- cancelled
- refund_issued
- is_value_outlier

Restaurant IDs are transformed into training-data frequency features. Order timestamps are transformed into time-based features.

Preparation time and rider workload are retained provisionally and must represent values available at prediction time.

## 4. Overall Model Performance

The selected XGBoost configuration achieved:

| Metric | Test Result |
|---|---:|
| RMSE | 4.9555 minutes |
| MAE | 3.5947 minutes |
| R² | 0.8871 |

### Baseline Comparison

| Metric | Result |
|---|---:|
| Baseline RMSE | 14.7496 minutes |
| Final RMSE | 4.9555 minutes |
| RMSE reduction | Approximately 66.4% |
| Required reduction | 30% |
| Target achieved | Yes |

The final model substantially improves upon the baseline mean predictor.

## 5. Performance by Segment

### 5.1 City-wise Performance

| City | Orders | RMSE (minutes) |
|---|---:|---:|
| Pune | 473 | 5.5963 |
| Hyderabad | 426 | 5.0348 |
| Bengaluru | 518 | 4.8520 |
| Mumbai | 525 | 4.7218 |
| Delhi | 450 | 4.6222 |

Pune has the highest city-wise prediction error, while Delhi has the lowest.

### 5.2 Distance-wise Performance

| Distance Band | Orders | RMSE (minutes) |
|---|---:|---:|
| Short (≤2 km) | 540 | 3.5639 |
| Medium (>2 to 5 km) | 1,075 | 4.0203 |
| Long (>5 km) | 686 | 5.1337 |
| Missing distance | 91 | 13.5923 |

Prediction error increases with delivery distance. Orders with missing distance have substantially higher prediction error.

## 6. Model Limitations

1. Performance varies across cities and delivery-distance groups.
2. Missing distance information significantly reduces prediction reliability.
3. The model depends on the quality and availability of operational input features.
4. Traffic incidents, restaurant delays and unexpected operational disruptions may not be fully represented.
5. The evaluation reflects the available dataset and may not represent every future operating condition.
6. Preparation time and rider workload must be verified as genuine prediction-time inputs.

## 7. Ethical Considerations

- Predictions should not be used to penalise customers, restaurants or delivery riders.
- City-level performance differences should be monitored.
- Missing or unreliable input data should be handled transparently.
- Customer identifiers should not be included in prediction logs.
- ETA estimates should be communicated as estimates rather than guaranteed delivery times.
- Human review should be available when predictions appear unreliable.

## 8. Monitoring and Maintenance

The model should be monitored for:

- Changes in delivery-time prediction error.
- Data drift in distance, preparation time, rider workload and weather.
- City-wise performance deterioration.
- Missing or unexpected input values.

Retraining should be considered when sustained data drift or a meaningful increase in prediction error is observed.

## 9. Conclusion

The XGBoost ETA model achieved a test RMSE of approximately 4.96 minutes and an R² of 0.8871.

It exceeded the required 30% RMSE reduction compared with the baseline. However, the model is less reliable for long-distance orders and orders with missing distance information.

The model should therefore be used as an operational estimation tool with continuous monitoring and appropriate human oversight.
