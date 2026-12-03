# Part A — Data Cleaning Audit Report

## 1. Dataset Overview

- Original dataset rows: 12,400
- Final cleaned dataset rows: 11,960
- Duplicate rows removed: 400

## 2. Cleaning Audit

| Cleaning Step | Rows Remaining | Missing Cells |
|---|---:|---:|
| Raw dataset | 12,400 | 1,245 |
| Step 1: Remove duplicates | 12,000 | 1,200 |
| Step 2: Standardise text | 12,000 | 1,440 |
| Step 3: Convert data types | 12,000 | 1,440 |
| Step 4: Remove invalid records | 11,960 | 1,437 |

## 3. Cleaning Operations

1. Removed exact duplicate rows, keeping the first occurrence.
2. Removed extra whitespace, standardised city names, mapped Bangalore to Bengaluru, and converted "NA" weather values into missing values.
3. Converted order values into numeric format and parsed timestamps using the specified date formats.
4. Removed records with zero items and negative distances while preserving missing distances.

## 4. Final Validation

- Duplicate rows remaining: 0
- Unique cities: 5
- Minimum items: 1
- Minimum distance: 0.4 km
- Missing order values: 0
- Missing timestamps: 0
- Missing weather values retained for later imputation: 239
**Final cleaned dataset: 11,960 rows.**

### 5. Training and Testing Methodology

The cleaned dataset was divided into training and testing datasets before statistical analysis and preprocessing.

| Dataset | Number of Rows | Percentage |
|---|---:|---:|
| Training | 9,568 | 80% |
| Testing | 2,392 | 20% |
| Total | 11,960 | 100% |

- Splitting method: Stratified train-test split.
- Target column: `cancelled`.
- Random state: 42.
- The stratified approach maintained the cancellation distribution in both datasets.

**Data leakage prevention:** Outlier fences, median and mode imputation values, and statistical analysis were calculated using training data only. Training-derived preprocessing values were applied to the testing dataset where required.

### 6. Outlier Detection

The Interquartile Range (IQR) method was used to identify extreme order values. The IQR fences were calculated using the training dataset only. Outliers were flagged rather than removed.

| Metric | Result |
|---|---:|
| Training outliers | 124 |
| Testing outliers | 30 |
| Method | IQR |
| Outlier treatment | Flagged, not removed |


### 7. Missing-Value Imputation

Missing values were handled after splitting the cleaned dataset into training and testing sets.

- Numeric missing values were replaced using the median calculated from the training dataset.
- Missing weather values were replaced using the mode calculated from the training dataset.
- The same training-derived values were applied to the testing dataset to prevent data leakage.

| Dataset | Rows | Missing Cells After Imputation |
|---|---:|---:|
| Training | 9,568 | 0 |
| Testing | 2,392 | 0 |

**Result:** Both datasets contain zero missing values after imputation.

| Column | Method | Training value |
|---|---|---:|
| distance_km | Median | 3.56 |
| prep_time_min | Median | 18.2 |
| rider_load | Median | 2.0 |
| weather | Mode | clear |


### 8. Pandas and NumPy Consistency Results

Pandas and NumPy were used independently to calculate delivery statistics. Their results were compared to verify consistency.

**Per-city percentage of deliveries above 60 minutes**

| City | Percentage (%) |
|---|---:|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

**Consistency validation**

| Check | Maximum Absolute Difference |
|---|---:|
| Per-city percentage | 0.000000 |
| 5 × 3 mean delivery-time matrix | 0.0000000000000142 |

**Result:** Both Pandas and NumPy calculations matched within the required tolerance of 1e-6.

**Delivery Statistics by City and Weather**

| City | Weather | Mean Delivery Time (minutes) | Order Count | Cancellation Rate (%) |
|---|---|---:|---:|---:|
| Bengaluru | Clear | 51.6830 | 1332 | 5.9309 |
| Bengaluru | Heavy Rain | 65.6164 | 140 | 16.4286 |
| Bengaluru | Rain | 57.9879 | 420 | 5.2381 |
| Delhi | Clear | 51.3877 | 1304 | 5.2147 |
| Delhi | Heavy Rain | 64.7141 | 149 | 13.4228 |
| Delhi | Rain | 57.2132 | 409 | 4.6455 |
| Hyderabad | Clear | 51.4180 | 1249 | 5.6845 |
| Hyderabad | Heavy Rain | 65.8387 | 119 | 11.7647 |
| Hyderabad | Rain | 56.6504 | 365 | 6.3014 |
| Mumbai | Clear | 51.4955 | 1502 | 7.3236 |
| Mumbai | Heavy Rain | 64.6113 | 186 | 13.4409 |
| Mumbai | Rain | 58.1499 | 431 | 7.4246 |
| Pune | Clear | 51.6214 | 1372 | 5.1020 |
| Pune | Heavy Rain | 67.6938 | 162 | 16.0494 |
| Pune | Rain | 57.2152 | 428 | 5.6075 |


### 9. Exploratory Data Analysis — Skewness

| Variable | Skewness Before Log Transformation | Skewness After Log Transformation |
|---|---:|---:|
| Delivery time | 0.7173 | -0.0730 |
| Order value | 10.5778 | 0.6741 |

**Interpretation:** Delivery time became approximately symmetrical after log transformation. Order value showed a substantial reduction in positive skewness, indicating that the transformation reduced the impact of extreme order values.


### 10. Top 3 Features Correlated with Delivery Time

| Feature | Correlation Coefficient |
|---|---:|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.3310 |

**Interpretation:** Distance has the strongest positive correlation with delivery time (0.7820), followed by preparation time (0.3703) and average preparation time (0.3310). This suggests that delivery distance and food preparation time are important factors associated with delivery duration. Correlation does not establish causation.


### 11.  Data Quality Assessment

| Dimension | Defect identified | Number of affected rows | Cleaning step |
|---|---|---:|---|
| Accuracy | 25 rows had zero items and 15 rows had negative delivery distances. | 25 zero-item records; 15 negative-distance records | Step 4 – Remove impossible values |
| Completeness | Missing distance (493), preparation time (376), rider load (376), and weather stored as text NA (246). | Counts shown individually | Step 2 – Convert text NA to missing; Task 4 – Imputation |
| Consistency | Two timestamp formats (9,916 year-first and 2,484 day-first), 76 Bangalore spellings, and 1,254 order values stored as INR text. | Counts shown individually | Step 2 – Standardise strings; Step 3 – Correct data types |
| Timeliness | No timestamps were found outside the required January 1 to April 30, 2026 date range. | 0 | No correction required |

**Conclusion:** The dataset contained defects across accuracy, completeness and consistency. The cleaning process corrected impossible records, standardised text, converted data types and handled missing values. No timeliness defects were identified.

### 12. Hypothesis Tests

### Hypothesis Test 1: Clear vs Rain Weather

**Normality test: Shapiro-Wilk**

| Weather | Sample size | W statistic | P-value | Result |
|---|---:|---:|---:|---|
| Clear | 500 | 0.96582 | 2.1747 × 10⁻⁹ | Not normally distributed |
| Rain | 500 | 0.98234 | 9.2317 × 10⁻⁶ | Not normally distributed |

Both p-values are below 0.05. Therefore, the normality assumption is rejected for both samples.

**Comparison test: Mann-Whitney U**

- H₀: Delivery-time distributions are the same for clear and rainy weather.
- H₁: Delivery-time distributions differ between clear and rainy weather.
- Test statistic: 89,128.5
- P-value: 3.99596 × 10⁻¹⁵
- Significance level: 0.05

**Decision:** Reject H₀ because the p-value is below 0.05.

**Business interpretation:** Delivery-time distributions differ significantly between clear and rainy weather, suggesting that weather conditions are associated with delivery performance.


### Hypothesis Test 2: Delivery Time Across Five Cities

**Test used:** Kruskal-Wallis test, because the normality check indicated non-normal distributions.

- H₀: Delivery-time distributions are the same across all five cities.
- H₁: At least one city's delivery-time distribution differs.
- Test statistic (H): 2.9936
- P-value: 0.5589
- Significance level: 0.05

**Decision:** Fail to reject H₀ because the p-value is greater than 0.05.

**Business interpretation:** There is insufficient statistical evidence of differences in delivery-time distributions across the five cities. This suggests that delivery performance is broadly comparable across the cities in this training dataset.

### Hypothesis Test 3: Payment Mode and Order Cancellation

**Test used:** Chi-square test of independence.

**Hypotheses:**
- H₀: Payment mode and order cancellation are independent.
- H₁: Payment mode and order cancellation are associated.

**Observed frequency table**

| Payment mode | Not cancelled (0) | Cancelled (1) |
|---|---:|---:|
| Card | 1841 | 96 |
| COD | 1574 | 247 |
| UPI | 4653 | 245 |
| Wallet | 874 | 38 |

**Expected frequency table**

| Payment mode | Not cancelled (0) | Cancelled (1) |
|---|---:|---:|
| Card | 1810.27 | 126.73 |
| COD | 1701.86 | 119.14 |
| UPI | 4577.54 | 320.46 |
| Wallet | 852.33 | 59.67 |

**Test results:**
- Chi-square statistic: 182.2249
- Degrees of freedom: 3
- P-value: 2.9172 × 10⁻³⁹
- Significance level: 0.05

**Decision:** Reject H₀ because the p-value is below 0.05.

**Business interpretation:** Payment mode and order cancellation are significantly associated. The business should investigate cancellation patterns across payment methods. However, a significant association does not prove that payment mode causes order cancellation.


### Hypothesis Test 4: 95% Confidence Interval for Mean Delivery Time

Hypotheses: H₀ and H₁ are not applicable because this analysis estimates a 95% confidence interval rather than conducting a hypothesis test.

**Formula:**

95% CI = x̄ ± 1.96 × (s / √n)

| Metric | Value |
|---|---:|
| Sample size | 9,568 |
| Mean delivery time | 53.9166 minutes |
| Standard deviation | 14.5575 |
| Margin of error | 0.2917 |
| Lower confidence limit | 53.6249 |
| Upper confidence limit | 54.2083 |

**Final 95% Confidence Interval:** (53.62, 54.21) minutes.

**Interpretation:** We are 95% confident that the population mean delivery time lies between 53.62 and 54.21 minutes. In repeated sampling, approximately 95% of intervals constructed using this method would contain the true population mean.

### Type I and Type II Errors for Hypothesis Test 1

- **Type I Error:** Concluding that delivery-time distributions differ between clear and rainy weather when, in reality, they do not. This is a false positive.
- **Type II Error:** Concluding that there is insufficient evidence of a difference between clear and rainy weather when, in reality, the distributions differ. This is a false negative.