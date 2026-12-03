# Part A — Data Foundation and Statistical Audit

## 1. Project Overview

This project focuses on building a reliable data foundation for analysing food delivery operations.

Part A includes:
- Generating datasets.
- Cleaning and standardising raw order data.
- Handling missing values and duplicate records.
- Splitting data into training and testing datasets.
- Detecting outliers using the IQR method.
- Imputing missing values using training data statistics.
- Performing data analysis using Pandas and NumPy.
- Exploratory Data Analysis (EDA).
- Statistical hypothesis testing and confidence interval estimation.

## 2. Project Structure

```text
Cap_Project/
│
├── data/
│   ├── generate_data.py
│   ├── orders.csv
│   ├── restaurants.csv
│   ├── customers.csv
│   ├── anomaly_truth.csv
│   ├── interactions.csv
│   ├── tickets.csv
│   ├── help_center.json
│   ├── golden_set.json
│   ├── train.csv
│   ├── test.csv
│   ├── train_imputed.csv
│   └── test_imputed.csv
│
├── reports/
│   └── partA_data_audit.md
│
├── scripts/
│   └── partA_clean_and_audit.py
│
├── src/
│   ├── cleaning.py
│   ├── preprocessing.py
│   └── analysis.py
│
└── README.md
```

## 3. Data Dictionary — orders.csv

The `orders.csv` file contains raw food delivery order information.

| Column | Description |
|---|---|
| id | Unique identifier for each order. |
| restaurant_id | Unique identifier of the restaurant associated with the order. |
| order_ts | Date and time when the order was placed. |
| city | City where the order was placed. |
| items | Number of items included in the order. |
| order_value_inr | Total order value in Indian Rupees (INR). |
| distance_km | Delivery distance in kilometres. |
| prep_time_min | Restaurant food preparation time in minutes. |
| rider_load | Number of orders assigned to the delivery rider. |
| weather | Weather condition during delivery. |
| payment_mode | Payment method used for the order. |
| promo_used | Indicates whether a promotional offer was used. |
| delivery_time_min | Total delivery time in minutes. |
| cancelled | Indicates whether the order was cancelled. |
| refund_issued | Indicates whether a refund was issued. |

## 4. Description of Other Data Files

| File | Description |
|---|---|
| restaurants.csv | Contains restaurant information and restaurant-related attributes. |
| customers.csv | Contains customer information and customer-related attributes. |
| anomaly_truth.csv | Contains ground-truth information about anomalies in the generated data. |
| interactions.csv | Contains customer interaction records. |
| tickets.csv | Contains customer support ticket records. |
| help_center.json | Contains help-centre information in JSON format. |
| golden_set.json | Contains a reference set of records for validation and evaluation. |
| train.csv | Training dataset created using stratified sampling, retaining original missing values. |
| test.csv | Testing dataset created using stratified sampling, retaining original missing values. |
| train_imputed.csv | Training dataset after missing-value imputation. |
| test_imputed.csv | Testing dataset after applying training-derived imputation values. |

## 5. Source Code Description

| File | Description |
|---|---|
| data/generate_data.py | Generates the raw datasets used in the project. |
| src/cleaning.py | Implements the four data-cleaning steps and records the audit log. |
| src/preprocessing.py | Performs train-test splitting, outlier detection and missing-value imputation. |
| src/analysis.py | Performs data merging, Pandas and NumPy analysis, EDA and statistical tests. |
| scripts/partA_clean_and_audit.py | Main execution script for the complete Part A workflow. |

## 6. Part A Data Cleaning Summary

| Stage | Rows | Missing Cells |
|---|---:|---:|
| Raw dataset | 12,400 | 1,245 |
| After removing duplicates | 12,000 | 1,200 |
| After standardising text | 12,000 | 1,440 |
| After converting data types | 12,000 | 1,440 |
| After removing invalid records | 11,960 | 1,437 |

Final cleaned dataset: **11,960 rows**.

## 7. Train-Test Split and Preprocessing

- Training data: 9,568 rows (80%).
- Testing data: 2,392 rows (20%).
- Stratified splitting based on the `cancelled` column.
- Random state: 42.
- Outliers detected using the Interquartile Range (IQR) method.
- Missing numerical values imputed using training-set medians.
- Missing weather values imputed using the training-set mode.
- The same training-derived imputation values are applied to the testing dataset.

### Imputation Values

| Column | Training Value Used |
|---|---:|
| distance_km | 3.56 |
| prep_time_min | 18.2 |
| rider_load | 2.0 |
| weather | clear |

## 8. Analysis and Statistical Methods

The following methods are implemented in Part A:

- Pandas groupby aggregation by city and weather.
- Left joins with restaurant and customer datasets.
- NumPy Boolean masking and array operations.
- Comparison of Pandas and NumPy results.
- Skewness analysis and log transformation.
- Correlation analysis.
- Data quality assessment.
- Mann-Whitney U test.
- Kruskal-Wallis test.
- Chi-square test of independence.
- 95% confidence interval for mean delivery time.

## 9. How to Run the Project

### Step 1: Install required libraries

```bash
pip install pandas numpy scipy scikit-learn
```

### Step 2: Generate the datasets

Run from the project root directory:

```bash
python data/generate_data.py
```

### Step 3: Execute the complete Part A workflow

```bash
python -m scripts.partA_clean_and_audit
```

The master script performs data cleaning, preprocessing and analysis.

## 10. Part A Execution Result

The complete Part A workflow was executed successfully.

Key results:

- Final cleaned records: 11,960.
- Training records: 9,568.
- Testing records: 2,392.
- Training outliers detected: 124.
- Testing outliers detected: 30.
- Missing values after imputation: 0.
- Pandas and NumPy consistency checks passed.

Detailed cleaning results and audit information are available in:

`reports/partA_data_audit.md`