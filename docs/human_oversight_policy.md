# Human Oversight Policy – Cancellation Risk

## 1. Objective

The objective of this policy is to define how cancellation-risk predictions should be handled by the operations team.

The model estimates the probability that an order will be cancelled. Predictions are used to prioritise appropriate support actions and must not automatically cancel orders or penalise customers.

## 2. Risk Band Definitions

The bands use thresholds evaluated in the Part B Stage 2 business-cost sweep.

| Risk Band | Cancellation Probability | Operational Action |
|---|---|---|
| Low Risk | Below 0.09 | No action |
| Medium Risk | 0.09 to below 0.50 | Send proactive confirmation message |
| High Risk | 0.50 or above | Human support call |

The 0.09 threshold was selected using five-fold out-of-fold training probabilities because it minimised the estimated business cost. The 0.50 threshold was also evaluated as the default comparison threshold.

## 3. Expected Orders per 1,000 Orders

The expected volumes were calculated using predicted probabilities from the 2,392-order test dataset.

| Risk Band | Test Orders | Expected Orders per 1,000 |
|---|---:|---:|
| Low Risk | 1,896 | 793 |
| Medium Risk | 476 | 199 |
| High Risk | 20 | 8 |
| **Total** | **2,392** | **1,000** |

These are estimated volumes based on the test dataset, not guaranteed future operational volumes.

## 4. Operational Actions

### Low Risk – No Action

- Do not initiate additional cancellation-related intervention.
- Continue normal order processing.
- Monitor the order through standard operational systems.

### Medium Risk – Proactive Confirmation Message

- Send a neutral confirmation message to the customer.
- Allow the customer to confirm or clarify the order.
- Avoid suggesting that the customer is expected to cancel.
- Do not automatically cancel the order.

### High Risk – Human Support Call

- Escalate the order to a human support representative.
- Review the available order information.
- Contact the customer politely when appropriate.
- Allow the support representative to decide whether additional assistance is necessary.
- Record the intervention outcome without unnecessarily storing personal information in prediction logs.

## 5. Cost Implications

The Part B business-cost assumptions are:

| Error Type | Cost |
|---|---:|
| False Negative | ₹120 |
| False Positive | ₹15 |

The following table shows the estimated contribution of classification errors to business cost in each risk band.

| Risk Band | False Negatives | False Positives | Model Error Cost per 1,000 Orders |
|---|---:|---:|---:|
| Low Risk | 60 | 0 | ₹3,010.03 |
| Medium Risk | 0 | 392 | ₹2,458.19 |
| High Risk | 0 | 7 | ₹43.90 |
| **Total** | **60** | **399** | **₹5,512.12** |

The estimated model error cost is calculated using:

**Total cost = (False Negatives × ₹120) + (False Positives × ₹15)**

The total estimated cost is scaled to 1,000 orders.

### Human Intervention Costs

The actual cost of sending a confirmation message or making a support call was not provided.

Therefore, these operational costs are not included in the model error cost calculation.

The business can estimate intervention costs using:

- Confirmation message cost = Number of messages × Cost per message.
- Human support cost = Number of calls × Cost per call.

These costs should be monitored separately when real operational data becomes available.

## 6. Human Oversight and Safeguards

1. Model predictions must support human decisions, not replace them.
2. No order should be automatically cancelled based only on predicted risk.
3. High-risk predictions should be reviewed by support staff.
4. Customers must be treated respectfully and consistently.
5. City-wise fairness metrics should be monitored.
6. False-positive and false-negative rates should be reviewed periodically.
7. The risk thresholds should be reassessed when business costs or cancellation patterns change.

## 7. Limitations

- The expected order volumes are based on one held-out test dataset.
- Future order distributions may differ.
- The model produces false-positive predictions.
- The model's fairness evaluation identified a selection ratio below 0.80.
- Human intervention costs are not yet available.
- Risk bands should be reviewed before real-world deployment.

## 8. Conclusion

The human oversight policy defines three cancellation-risk bands and maps each band to an appropriate operational action.

Low-risk orders receive normal processing, medium-risk orders receive proactive confirmation, and high-risk orders are escalated to human support.

This approach balances operational efficiency, business cost, customer experience, fairness and human accountability.
