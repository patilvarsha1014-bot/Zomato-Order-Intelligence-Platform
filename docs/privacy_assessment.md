# Part E – Task 6.2: Privacy Assessment

## 1. Objective

The objective of this assessment is to identify privacy risks in the eight generated project data files, classify their columns and JSON keys, and define a privacy-conscious policy for prediction logging.

The classification uses three categories:

- **Direct Identifier:** A field that uniquely identifies or directly links to a specific record, customer, order, restaurant or ticket.
- **Quasi-Identifier:** A field that may identify or help profile an individual when combined with other information.
- **Non-Identifying:** A field that does not directly identify an individual and has relatively low identification risk in the project's context.

## 2. Privacy Classification of Generated Data

### 2.1 restaurants.csv

| Column | Classification | Reason |
|---|---|---|
| restaurant_id | Direct Identifier | Uniquely identifies a restaurant record. |
| cuisine | Non-Identifying | Describes the restaurant's food category. |
| rating | Non-Identifying | Represents an aggregated restaurant rating. |
| avg_prep_min | Non-Identifying | Represents average food preparation time. |
| price_tier | Non-Identifying | Represents a general restaurant price category. |

### 2.2 customers.csv

| Column | Classification | Reason |
|---|---|---|
| customer_id | Direct Identifier | Uniquely identifies a customer record. |
| city | Quasi-Identifier | Location information can contribute to identification when combined with other data. |
| monthly_orders | Non-Identifying | Represents an aggregated monthly order count. |
| avg_order_value_inr | Quasi-Identifier | Spending behaviour can contribute to profiling when combined with other information. |
| promo_share | Non-Identifying | Represents an aggregated promotional-order proportion. |
| late_night_share | Quasi-Identifier | Behavioural patterns may contribute to profiling. |

### 2.3 orders.csv

| Column | Classification | Reason |
|---|---|---|
| order_id | Direct Identifier | Uniquely identifies an order. |
| customer_id | Direct Identifier | Links an order to a specific customer record. |
| restaurant_id | Direct Identifier | Links an order to a specific restaurant record. |
| order_ts | Quasi-Identifier | Order date and time may reveal behavioural patterns. |
| city | Quasi-Identifier | Location information can contribute to identification. |
| items | Non-Identifying | Represents the number of items in an order. |
| order_value_inr | Quasi-Identifier | Transaction value may contribute to profiling when combined with other fields. |
| distance_km | Non-Identifying | Represents delivery distance. |
| prep_time_min | Non-Identifying | Represents food preparation duration. |
| rider_load | Non-Identifying | Represents delivery workload. |
| weather | Non-Identifying | Represents weather conditions. |
| payment_mode | Quasi-Identifier | Payment behaviour may contribute to profiling. |
| promo_used | Non-Identifying | Indicates whether a promotion was used. |
| delivery_time_min | Non-Identifying | Represents delivery duration. |
| cancelled | Non-Identifying | Represents the order cancellation outcome. |
| refund_issued | Non-Identifying | Represents refund status. |

### 2.4 anomaly_truth.csv

| Column | Classification | Reason |
|---|---|---|
| order_id | Direct Identifier | Links the anomaly label to a specific order record. |

### 2.5 interactions.csv

| Column | Classification | Reason |
|---|---|---|
| user_id | Direct Identifier | Identifies or links to a specific user record. |
| restaurant_id | Direct Identifier | Identifies or links to a specific restaurant record. |
| rating | Non-Identifying | Represents a numerical rating. |

### 2.6 tickets.csv

| Column | Classification | Reason |
|---|---|---|
| ticket_id | Direct Identifier | Uniquely identifies a support ticket. |
| text | Quasi-Identifier | Free-text content may contain personal or sensitive information. |
| category | Non-Identifying | Represents a general support-ticket category. |

### 2.7 help_center.json

| Key | Classification | Reason |
|---|---|---|
| doc_id | Non-Identifying | Identifies a general policy document, not an individual. |
| text | Non-Identifying | Contains general help-centre policy information. |

### 2.8 golden_set.json

| Key | Classification | Reason |
|---|---|---|
| question | Quasi-Identifier | Free-text questions may contain personal information or identifying details. |
| expected_doc_id | Non-Identifying | References a general policy document. |

## 3. Prediction Logging Privacy Decision

### Decision: Do not store direct identifiers or quasi-identifiers in prediction logs.

The prediction monitoring system should store only operational information required for monitoring model performance.

Permitted prediction log fields:

| Field | Purpose |
|---|---|
| timestamp | Records when the prediction occurred. |
| model_version | Identifies the deployed model version. |
| endpoint | Identifies the prediction endpoint. |
| prediction | Stores the model prediction. |
| confidence | Stores prediction confidence, where applicable. |
| latency_ms | Records prediction response time. |

The prediction logs should not contain:

- customer_id
- user_id
- order_id
- ticket_id
- restaurant_id
- Names, phone numbers or email addresses
- Raw customer request bodies
- Unredacted support-ticket text

**Privacy decision:** Prediction logs will store no direct identifiers. The system will use data minimisation rather than pseudonymising identifiers that are not required for monitoring.

## 4. Pseudonymisation and Anonymisation

**Pseudonymisation:** Pseudonymisation replaces identifying information with artificial identifiers or tokens, while a separately protected mapping can still allow re-identification.

**Anonymisation:** Anonymisation irreversibly removes or transforms identifying information so that an individual cannot reasonably be re-identified.

## 5. Privacy Risks and Mitigation

| Risk | Potential Impact | Mitigation |
|---|---|---|
| Direct identifiers in datasets | Unauthorised record linkage | Restrict access and remove identifiers from prediction logs. |
| Quasi-identifiers combined | Re-identification or profiling | Minimise collected fields and restrict access. |
| Free-text support tickets | Exposure of personal information | Redact personal information before processing or logging. |
| Excessive prediction logging | Unnecessary personal-data retention | Store only operational monitoring fields. |
| Unauthorised access | Exposure of customer or transaction information | Apply access controls and secure storage. |

## 6. Conclusion

The privacy assessment identified direct identifiers, quasi-identifiers and non-identifying fields across all eight generated data files.

Direct identifiers should be protected and excluded from prediction logs. Quasi-identifiers should be minimised and handled carefully because combinations of fields may reveal personal information.

The monitoring system follows a data-minimisation approach by storing operational prediction information without customer or order identifiers.

This approach reduces unnecessary personal-data exposure while allowing model monitoring and operational analysis.
