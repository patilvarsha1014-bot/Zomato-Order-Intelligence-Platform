
# Cancellation Risk Model - Fairness Evaluation

## Evaluation setup

- Evaluation dataset: Test set
- Total orders: 2392
- Cancellation threshold: 0.09
- Grouping variable: City

## Fairness metrics

| Metric | Result |
|---|---:|
| Demographic Parity Difference | 0.0708 |
| Equal Opportunity Difference | 0.1641 |
| Selection Ratio | 0.7226 |

## Interpretation

- Highest selection rate city: Mumbai
- Lowest selection rate city: Delhi

A selection ratio below 0.80 is flagged for further fairness investigation.
This is a screening indicator, not proof of discrimination.

The number of actual cancellations in each city should be considered
when interpreting TPR because small positive sample sizes can make
the metric unstable.

## Proposed mitigation

Investigate differences in city-level data quality and cancellation
patterns. Collect more representative data and evaluate model errors
across cities before deployment.

Do not introduce city-specific thresholds without additional
validation, fairness review and business justification.

## Limitations

- Results describe this test dataset only.
- City-level metrics may be unstable because cancellation counts are small.
- Fairness metrics do not establish the cause of observed differences.
- The 0.80 selection-ratio rule is a screening guideline.
