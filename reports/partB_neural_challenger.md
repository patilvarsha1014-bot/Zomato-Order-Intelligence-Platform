# Stage 3 — Neural Network Challenger

## Model Architecture

The cancellation neural network was implemented by subclassing `torch.nn.Module`.

- Input features: 31
- First hidden layer: 64 units, followed by Batch Normalisation and ReLU.
- Second hidden layer: 32 units, followed by Batch Normalisation and ReLU.
- Output layer: 1 unit, without Batch Normalisation or ReLU.
- Linear layers use He (Kaiming) initialisation.

### Parameter Count Verification

| Parameter Category | Count |
|---|---:|
| Linear layer parameters | 4,161 |
| Batch Normalisation parameters | 192 |
| Total calculated using the formula | 4,353 |
| Total calculated using PyTorch | 4,353 |

The assertion comparing both parameter counts passed.

## Training Results

| Epoch | Training Loss | Validation PR-AUC | Learning Rate |
|---:|---:|---:|---:|
| 1 | 1.314194 | 0.223475 | 0.00100000 |
| 2 | 1.171578 | 0.251484 | 0.00100000 |
| 3 | 1.116692 | 0.271506 | 0.00100000 |
| 4 | 1.072744 | 0.281820 | 0.00100000 |
| 5 | 1.044294 | 0.286306 | 0.00100000 |
| 6 | 1.019905 | 0.293161 | 0.00100000 |
| 7 | 1.000484 | 0.294639 | 0.00100000 |
| 8 | 0.980506 | 0.294435 | 0.00100000 |
| 9 | 0.956266 | 0.298217 | 0.00100000 |
| 10 | 0.946479 | 0.301984 | 0.00100000 |
| 11 | 0.929291 | 0.289953 | 0.00100000 |
| 12 | 0.908805 | 0.288147 | 0.00100000 |
| 13 | 0.897134 | 0.288288 | 0.00100000 |
| 14 | 0.886973 | 0.277966 | 0.00050000 |
| 15 | 0.865572 | 0.277589 | 0.00050000 |
| 16 | 0.860014 | 0.275583 | 0.00050000 |
| 17 | 0.856463 | 0.274925 | 0.00050000 |
| 18 | 0.846697 | 0.271773 | 0.00025000 |

Best validation PR-AUC: 0.301984

- Maximum epochs: 60
- Actual epochs completed: 18
- Early stopping triggered at epoch 18.
- Best validation PR-AUC: 0.301984 (epoch 10).
- Learning rate reduced from 0.001 to 0.0005 at epoch 14 and to 0.00025 at epoch 18.
- Best model checkpoint saved as `models/cancel_mlp.pt`.
- Checkpoint reload verification passed; maximum logit difference was 0.0.

Early stopping patience: 8


## Task 21 — Final Test-Set Comparison

Evaluation threshold: **0.09** (selected using training out-of-fold predictions only).

| Model                       |   PR-AUC |   Recall |   Precision |   Cost per 1000 orders (INR) |
|:----------------------------|---------:|---------:|------------:|-----------------------------:|
| Stage 2 Logistic Regression |   0.3279 |   0.6178 |      0.1956 |                    5512.1237 |
| PyTorch Neural Network      |   0.3151 |   0.9745 |      0.0713 |                   12698.5786 |

### Recommendation

The Stage 2 logistic regression should be served because it has the lower operating cost at the selected threshold. It also offers easier interpretation and operational transparency. The neural network is a challenger, but its additional complexity is not justified unless it provides a meaningful improvement in predictive performance and business cost.
