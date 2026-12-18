# Part C — Customer Segmentation, Anomaly Detection and Restaurant Recommendation

## 1. Customer Segmentation

### 1.1 Methodology

Customer segmentation was performed using K-Means clustering on four behavioural features from `customers.csv`:

- monthly_orders
- avg_order_value_inr
- promo_share
- late_night_share

The dataset contained 1,800 customers and no missing values in the selected features.

StandardScaler was applied before clustering to ensure that all four features contributed on comparable scales.

K-Means was executed for K values from 2 to 7, using 10 initialisations and random_state=42.

### 1.2 WCSS and Dunn Index

| K | WCSS | Dunn Index |
|---|---:|---:|
| 2 | 3587.042519 | 0.174048 |
| 3 | 900.642647 | 0.334182 |
| 4 | 811.790502 | 0.010842 |
| 5 | 741.751326 | 0.013770 |
| 6 | 702.148664 | 0.028165 |
| 7 | 667.213076 | 0.028165 |

The Dunn Index was calculated as the minimum distance between points belonging to different clusters divided by the maximum distance between two points belonging to the same cluster.

### 1.3 Optimal K Selection

K=3 was selected as the optimal number of clusters.

The WCSS decreases substantially from K=2 to K=3, after which the improvements become considerably smaller, indicating an elbow around K=3.

Additionally, K=3 achieves the highest Dunn Index of 0.334182, indicating better cluster separation relative to the maximum within-cluster diameter.

Therefore, both the elbow method and Dunn Index support selecting three customer segments.

---

## 2. Segment Profiles and PCA

### 2.1 Customer Segment Profiles

The following table presents the mean of the original, unscaled behavioural features for each segment.

| Segment | Customers | Monthly Orders | Avg. Order Value | Promo Share | Late-Night Share | Business Action |
|---|---:|---:|---:|---:|---:|---|
| 0 | 338 | 5.075976 | 647.267929 | 0.150118 | 0.401598 | Offer premium late-night restaurant deals. |
| 1 | 842 | 3.063040 | 280.618480 | 0.100843 | 0.054454 | Introduce affordable meal combos and personalised discounts. |
| 2 | 620 | 9.007887 | 421.313806 | 0.450790 | 0.097419 | Provide targeted loyalty rewards and promotional campaigns. |

### 2.2 Business Names and Recommendations

**Segment 0 — Premium Night-Owl Customers**

These customers have a high average order value and the highest late-night ordering share.

Recommended action: Provide exclusive late-night restaurant recommendations and premium dining offers.

**Segment 1 — Occasional Budget Customers**

These customers have relatively low monthly orders and the lowest average order value.

Recommended action: Introduce affordable meal combos and personalised discounts to encourage repeat orders.

**Segment 2 — Frequent Promo-Responsive Customers**

These customers have the highest monthly order frequency and promotional usage.

Recommended action: Introduce targeted loyalty rewards and personalised promotional campaigns to maintain engagement.

### 2.3 PCA Explained Variance

Principal Component Analysis was performed on the four standardised behavioural features.

| Component | Explained Variance Ratio | Cumulative Variance |
|---|---:|---:|
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

The explained-variance ratios sum to 1.000000.

Three principal components are required to retain at least 95% of the total variance. Together, the first three components explain approximately 97.24% of the variance.

### 2.4 PCA Cluster Centroids

| Segment | PC1 | PC2 |
|---|---:|---:|
| 0 | 1.433960 | 2.230463 |
| 1 | -1.510578 | 0.039807 |
| 2 | 1.269723 | -1.270023 |

### 2.5 PCA Limitations

PCA is a linear dimensionality-reduction technique and may not capture complex nonlinear relationships between customer behaviours. Reducing the data to two dimensions also loses some information because the first two components explain approximately 93.87% of the total variance.

---

## 3. Anomaly Detection

### 3.1 Methodology

Anomaly detection was performed on the combined cleaned training and testing orders.

The combined dataset contained 11,960 orders.

Missing numerical values were imputed using the median.

Three anomaly detection methods were implemented:

1. Z-score rule: Flags orders with an absolute z-score greater than 3 on order_value_inr.
2. Interquartile Range (IQR): Flags values below Q1 - 1.5 × IQR or above Q3 + 1.5 × IQR.
3. Isolation Forest: Uses items, order_value_inr, distance_km, prep_time_min and rider_load, with contamination=0.01 and random_state=42.

The predictions were evaluated against anomaly_truth.csv.

### 3.2 Anomaly Detection Results

| Method | Flagged Count | True Positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Z-Score | 120 | 120 | 1.000000 | 1.000000 | 1.000000 |
| IQR | 156 | 120 | 0.769231 | 1.000000 | 0.869565 |
| Isolation Forest | 120 | 117 | 0.975000 | 0.975000 | 0.975000 |

### 3.3 Interpretation

Z-score achieved perfect precision, recall and F1, detecting all 120 actual anomalies without false positives.

IQR detected all actual anomalies but flagged 36 additional normal orders, reducing its precision.

Isolation Forest detected 117 of the 120 actual anomalies and incorrectly flagged three normal orders.

Among the three methods, Z-score achieved the best evaluation metrics on this dataset.

---

## 4. Sensitivity Analysis and Deployment Decision

### 4.1 Isolation Forest Sensitivity Analysis

Isolation Forest was evaluated using contamination values of 0.005, 0.01 and 0.02.

| Contamination | Flagged Count | True Positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| 0.005 | 60 | 60 | 1.000000 | 0.500000 | 0.666667 |
| 0.010 | 120 | 117 | 0.975000 | 0.975000 | 0.975000 |
| 0.020 | 240 | 120 | 0.500000 | 1.000000 | 0.666667 |

Contamination=0.01 provides the best balance between precision and recall among the tested Isolation Forest configurations.

### 4.2 Deployment Decision and Limitations

I would deploy the Z-score method because it achieved the highest F1 score of 1.0000, with perfect precision and recall on this dataset.

Z-score can fail under strong skewness and when numerous extreme values mask anomalies by inflating the mean and standard deviation. Part A reported an original order-value skewness of 10.5778, indicating strong positive skewness. Therefore, the strong-skewness condition is present. However, the current evaluation provides no evidence of masking-related detection failure because Z-score identified all 120 actual anomalies without false positives. Thus, Z-score performs best on the current dataset, although its performance should be monitored if the data distribution changes.

---

## 5. Item-Based Collaborative Filtering

### 5.1 Dataset and Matrix Sparsity

The interactions.csv dataset contained:

- Total interactions: 19,694
- Unique users: 2,996
- Unique restaurants: 80
- Total possible user-restaurant combinations: 239,680
- Missing values: 0
- Duplicate user-restaurant pairs: 0

Matrix sparsity was calculated as:

Sparsity = 1 - (Actual Ratings / Total Possible Ratings)

Sparsity = 1 - (19,694 / 239,680)

**Matrix sparsity = 91.7832%**

This indicates that most user-restaurant combinations are unrated.

### 5.2 Train-Test Split

The ratings were randomly divided into 80% training and 20% testing data using random_state=42.

| Dataset | Number of Ratings |
|---|---:|
| Training | 15,755 |
| Testing | 3,939 |
| Total | 19,694 |

User means and item-item similarities were fitted using only the training ratings.

### 5.3 Recommendation Methodology

An item-based collaborative filtering model was implemented.

The following steps were performed:

1. Constructed the user-restaurant matrix using training ratings.
2. Calculated each user's mean rating from their training ratings.
3. Mean-centred each user's ratings.
4. Replaced unrated entries with zero.
5. Calculated item-item cosine similarity between restaurant columns.
6. Selected only positively similar restaurants rated by the target user.
7. Selected at most 10 neighbours with the highest similarity.
8. Applied restaurant ID ascending as the tie-breaker.
9. Predicted ratings using the user's mean plus the similarity-weighted sum of centred neighbour ratings divided by the sum of absolute similarities.

If no positively similar neighbours were available, the user's mean rating was used. For a user with no training ratings, the global training mean was used.

### 5.4 RMSE Comparison

| Prediction Model | Test RMSE |
|---|---:|
| Global-Mean Predictor | 1.175105 |
| Item-Based Collaborative Filtering | 1.005450 |

Item-based collaborative filtering achieved a lower RMSE than the global-mean predictor.

The reduction in RMSE demonstrates that restaurant similarities provide useful information for predicting user preferences.

The high matrix sparsity of 91.7832% means that most possible user-restaurant ratings are missing. Item-based filtering uses similarities between restaurants to make predictions from the limited available ratings, improving upon the global-mean baseline.

### 5.5 Final Top-5 Restaurant Recommendations

After evaluating the model, similarities and user means were refitted using all ratings from interactions.csv.

Restaurants already rated by each user were excluded from the recommendation lists.

Recommendations were sorted by predicted rating rounded to six decimal places in descending order, with ties broken by smaller restaurant_id.

**User 1**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 71 | 2.469076 |
| 2 | 58 | 2.343936 |
| 3 | 56 | 2.288605 |
| 4 | 46 | 2.282392 |
| 5 | 6 | 2.278685 |

**User 2**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 42 | 4.781524 |
| 2 | 68 | 4.723649 |
| 3 | 10 | 4.698831 |
| 4 | 8 | 4.680101 |
| 5 | 59 | 4.644614 |

**User 3**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 1 | 4.000000 |
| 2 | 11 | 4.000000 |
| 3 | 12 | 4.000000 |
| 4 | 13 | 4.000000 |
| 5 | 14 | 4.000000 |

User 3 has only three ratings, resulting in predictions equal to the user's mean rating of 4.0 for these recommendations. Restaurant IDs were therefore ordered using the specified tie-breaking rule.

---

## 6. Conclusion

Part C successfully implemented customer segmentation, dimensionality reduction, anomaly detection, sensitivity analysis and item-based collaborative filtering.

K-Means identified three meaningful customer segments, and PCA showed that three components retain approximately 97.24% of the variance.

Among the anomaly detection methods, Z-score achieved the best performance on the current dataset, with an F1 score of 1.0000.

The item-based collaborative filtering model achieved a test RMSE of 1.005450, outperforming the global-mean baseline of 1.175105.

The final recommendation system generated five previously unrated restaurant recommendations for each of users 1, 2 and 3.
