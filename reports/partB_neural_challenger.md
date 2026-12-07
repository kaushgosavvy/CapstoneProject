# Part B — Stage 3: PyTorch Neural-Network Challenger

## 17. Architecture & Parameter Count
- **Architecture:** `Input(31) -> Linear(64)+BN+ReLU -> Linear(32)+BN+ReLU -> Linear(1)` with He (`kaiming_normal_`) initialisation.
- **Parameter Count Verification:** Formula = `4353`, `sum(p.numel())` = `4353` (asserted equal).

## 18–20. Training Log (Early Stopping Patience = 8, Best Epoch = 9)
| Epoch | Train Loss | Val Loss | Val PR-AUC | Learning Rate |
| :--- | :--- | :--- | :--- | :--- |
| 1 | 1.3371 | 1.1539 | 0.1689 | 0.001 |
| 2 | 1.1710 | 1.0939 | 0.2002 | 0.001 |
| 3 | 1.1115 | 1.0672 | 0.2352 | 0.001 |
| 4 | 1.0711 | 1.0538 | 0.2527 | 0.001 |
| 5 | 1.0400 | 1.0535 | 0.2618 | 0.001 |
| 6 | 1.0192 | 1.0471 | 0.2691 | 0.001 |
| 7 | 0.9970 | 1.0484 | 0.2714 | 0.001 |
| 8 | 0.9780 | 1.0553 | 0.2677 | 0.001 |
| 9 | 0.9624 | 1.0515 | 0.2743 | 0.001 |
| 10 | 0.9501 | 1.0521 | 0.2688 | 0.001 |
| 11 | 0.9384 | 1.0581 | 0.2669 | 0.001 |
| 12 | 0.9214 | 1.0584 | 0.2717 | 0.001 |
| 13 | 0.9078 | 1.0693 | 0.2647 | 0.001 |
| 14 | 0.8885 | 1.0670 | 0.2667 | 0.0005 |
| 15 | 0.8840 | 1.0754 | 0.2611 | 0.0005 |
| 16 | 0.8744 | 1.0731 | 0.2662 | 0.0005 |
| 17 | 0.8703 | 1.0790 | 0.2625 | 0.0005 |

- **Checkpoint Reload Assertion:** Reloaded `models/cancel_mlp.pt` validation logits match within `1e-6` (max diff = `0.00e+00`).

## 21. Test Set Comparison vs. Stage 2 Best Model
| Model | Threshold | PR-AUC | Recall | Precision | Cost (INR / 1,000 orders) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Stage 2 Best (`cancel_pipeline.joblib`) | 0.12 | 0.3294 | 0.5414 | 0.2478 | 5229.93 |
| Stage 3 PyTorch MLP (`cancel_mlp.pt`) | 0.68 | 0.3062 | 0.5096 | 0.2462 | 5399.25 |

### Recommendation
Serve the **Stage 2 Logistic Regression** (`models/cancel_pipeline.joblib`) rather than the PyTorch MLP. On the same test set, Logistic Regression achieves `0.3294` PR-AUC and `INR 5229.93` cost per 1,000 orders (compared with `0.3062` PR-AUC and `INR 5399.25` for the MLP), while offering direct coefficient interpretability, zero extra PyTorch serving complexity, and faster CPU inference.
