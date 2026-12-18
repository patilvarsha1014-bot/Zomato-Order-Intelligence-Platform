# Part D: Support Assistant

## Task 1: Prompt-Engineered Ticket Triage

### 1. Objective

The objective of this task is to classify customer support tickets into six predefined categories using a locally hosted Large Language Model (LLM).

Two prompt-engineering approaches were evaluated:

- Zero-shot prompting
- Few-shot prompting

Both approaches were tested on the same 100-ticket evaluation sample to compare their classification performance.

### 2. Methodology

#### 2.1 Dataset

The ticket dataset was loaded from `data/tickets.csv`.

A fixed evaluation sample of exactly 100 tickets was selected using:

- Sampling method: Random sampling
- Sample size: 100 tickets
- Random state: 42

This ensures reproducibility of the evaluation.

#### 2.2 Classification Categories

The model was instructed to classify each ticket into exactly one of the following six categories:

1. wrong_item
2. payment_failure
3. refund
4. account
5. delivery_delay
6. food_quality

#### 2.3 Zero-Shot Prompting

The zero-shot approach provided the model with classification instructions, the six allowed categories, and a strict JSON output format.

No classification examples were included in the prompt.

#### 2.4 Few-Shot Prompting

The few-shot approach included six examples, with one example representing each category.

The examples were selected from ticket texts outside the evaluation sample. Text-based comparison was used to verify that the examples did not overlap with evaluation ticket texts.

#### 2.5 Model and Inference Configuration

The locally hosted model used was `Qwen/Qwen2.5-0.5B-Instruct`.

The same model and evaluation sample were used for both prompting approaches.

Deterministic greedy decoding was used with sampling disabled (`do_sample=False`).

Model outputs were parsed as JSON, and predicted categories were validated against the six allowed labels. Invalid or unparsable outputs were counted as errors.

### 3. Evaluation Results

Both prompting approaches were evaluated on the same 100-ticket sample.

#### 3.1 Overall Performance

| Metric | Zero-Shot | Few-Shot |
|---|---:|---:|
| Evaluation tickets | 100 | 100 |
| Accuracy | 0.37 (37%) | 0.80 (80%) |
| Invalid outputs | 0 | 0 |
| Invalid-output rate | 0% | 0% |

#### 3.2 Zero-Shot Per-Class Metrics

| Category | Precision | Recall |
|---|---:|---:|
| wrong_item | 0.2466 | 1.0000 |
| payment_failure | 0.5455 | 0.2609 |
| refund | 1.0000 | 0.3846 |
| account | 1.0000 | 0.3846 |
| delivery_delay | 0.5000 | 0.1667 |
| food_quality | 0.0000 | 0.0000 |

#### 3.3 Zero-Shot Confusion Matrix

Rows represent actual categories, and columns represent predicted categories.

| Actual / Predicted | wrong_item | payment_failure | refund | account | delivery_delay | food_quality |
|---|---:|---:|---:|---:|---:|---:|
| wrong_item | 18 | 0 | 0 | 0 | 0 | 0 |
| payment_failure | 17 | 6 | 0 | 0 | 0 | 0 |
| refund | 0 | 5 | 5 | 0 | 3 | 0 |
| account | 8 | 0 | 0 | 5 | 0 | 0 |
| delivery_delay | 15 | 0 | 0 | 0 | 3 | 0 |
| food_quality | 15 | 0 | 0 | 0 | 0 | 0 |

#### 3.4 Few-Shot Per-Class Metrics

| Category | Precision | Recall |
|---|---:|---:|
| wrong_item | 0.5625 | 1.0000 |
| payment_failure | 1.0000 | 0.6957 |
| refund | 1.0000 | 1.0000 |
| account | 1.0000 | 0.9231 |
| delivery_delay | 0.7273 | 0.8889 |
| food_quality | 1.0000 | 0.3333 |

#### 3.5 Few-Shot Confusion Matrix

| Actual / Predicted | wrong_item | payment_failure | refund | account | delivery_delay | food_quality |
|---|---:|---:|---:|---:|---:|---:|
| wrong_item | 18 | 0 | 0 | 0 | 0 | 0 |
| payment_failure | 6 | 16 | 0 | 0 | 1 | 0 |
| refund | 0 | 0 | 13 | 0 | 0 | 0 |
| account | 1 | 0 | 0 | 12 | 0 | 0 |
| delivery_delay | 2 | 0 | 0 | 0 | 16 | 0 |
| food_quality | 5 | 0 | 0 | 0 | 5 | 5 |


### 4. Few-Shot Prompting Impact

Few-shot prompting significantly improved ticket classification performance. Accuracy increased from 37% with zero-shot prompting to 80% with few-shot prompting, an improvement of 43 percentage points. Both approaches produced valid JSON outputs for all 100 evaluation tickets, resulting in an invalid-output rate of 0%.

The few-shot examples improved classification across most categories. Refund classification achieved 100% precision and recall, while account classification achieved 100% precision and 92.31% recall. However, food_quality recall remained low at 33.33%, indicating that the model still missed some food-quality tickets. The wrong_item category achieved 100% recall but had lower precision (56.25%), showing that some tickets from other categories were incorrectly classified as wrong_item.

Overall, few-shot prompting performed substantially better than zero-shot prompting on this evaluation sample, although some category-level errors remain.
