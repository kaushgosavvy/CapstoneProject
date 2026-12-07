# Part B — Stage 2: Cancellation-Risk Classifier

## 9. Framing & Imbalance Diagnostics
- **Positive Class:** `cancelled = 1` (Train: `{0: 8942, 1: 626}`, Test: `{0: 2235, 1: 157}`).
- **Dummy "Never Cancelled" Accuracy:** `0.9344` | **No-Skill PR-AUC:** `0.0656`.
- **Why Accuracy & ROC-AUC Mislead Here:** With ~6.5% cancellations, a trivial all-zero model scores ~93.4% accuracy, and ROC-AUC rewards large true-negative counts even when precision is poor. Precision-recall AUC focuses directly on the rare positive class and reflects how reliable flagged alerts are for operations.

## 10. Leakage Audit with Evidence
- **Leaky Logistic Regression Test ROC-AUC (with `refund_issued` & `delivery_time_min`):** `0.9978`. Both features are post-outcome variables unavailable at order placement and are excluded below.
- **Leakage Register:** `order_id`, `customer_id`, `order_ts`, `delivery_time_min`, `refund_issued`, and `cancelled` are excluded; `prep_time_min` and `rider_load` are kept using the same checkout-availability rationale as Stage 1.

## 11. Logistic Regression (Default vs. Balanced, Threshold 0.5)
- **Default LR:** Precision = `0.6000`, Recall = `0.0764`, F1 = `0.1356`, CM = `[[2227, 8], [145, 12]]` (hand-verified against CM cells).
- **Balanced LR:** Precision = `0.1636`, Recall = `0.7325`, F1 = `0.2674`, CM = `[[1647, 588], [42, 115]]`.

### Five Test Orders (Class Prediction vs. Probability)
| order_id | actual | pred_class (0.5) | pred_prob |
| :--- | :--- | :--- | :--- |
| 100376 | 0 | 0 | 0.0217 |
| 105045 | 0 | 0 | 0.2207 |
| 105272 | 0 | 0 | 0.0098 |
| 104708 | 0 | 0 | 0.0073 |
| 101619 | 1 | 1 | 0.5282 |

## 12. Stratified 5-Fold CV Comparison
| Approach | Precision | Recall | F1 | PR-AUC Mean | PR-AUC Std | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| (a) LR Default | 0.5117 | 0.0559 | 0.1000 | 0.2619 | 0.0354 | 0.7783 |
| (c) LR + SMOTE | 0.1497 | 0.6790 | 0.2452 | 0.2509 | 0.0299 | 0.7745 |
| (b) LR Balanced | 0.1498 | 0.6774 | 0.2453 | 0.2500 | 0.0306 | 0.7759 |
| (e) XGBoost Weighted | 0.1784 | 0.5672 | 0.2710 | 0.2475 | 0.0228 | 0.7639 |
| (d) RF Balanced | 0.2455 | 0.4010 | 0.3037 | 0.2460 | 0.0353 | 0.7662 |

- **Selection:** `(a) LR Default` is chosen by highest mean CV PR-AUC (`0.2619`). Note that the top approaches lie within one fold standard deviation (`~0.03`) of each other, making this a near-tie in CV performance.

## 13. Decision Tree & Pruning
- **Unpruned Tree PR-AUC:** Train = `1.0000`, Test = `0.0833` (gap = `0.9167`).
- **Pruned Tree (`max_depth=4, min_samples_leaf=20`) PR-AUC:** Train = `0.2157`, Test = `0.2228` (gap = `-0.0071` — pruning sharply reduces overfitting).
- **Root Gini Impurity Assertion:** Hand-computed = `0.122291610`, scikit-learn = `0.122291610` (verified within `1e-9`).

~~~text
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- num__order_value_inr <= -0.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.07
|   |   |   |   |--- class: 1
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- num__order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- cat__weather_heavy_rain <= 0.50
|   |   |   |--- num__order_value_inr <= -0.27
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.27
|   |   |   |   |--- class: 0
|   |   |--- cat__weather_heavy_rain >  0.50
|   |   |   |--- class: 1

~~~

## 14. Cost-Based Threshold Tuning (FN = INR 120, FP = INR 15)
- **Chosen Threshold (from OOF `train_df` only):** `0.12` (saved to `models/cancel_threshold.json`).
- **Test Set Comparison:**
  - At `0.12`: Cost = `INR 5229.93` / 1,000 orders, Precision = `0.2478`, Recall = `0.5414`, CM = `[[1977, 258], [72, 85]]`.
  - At `0.50`: Cost = `INR 7324.41` / 1,000 orders, Precision = `0.6000`, Recall = `0.0764`, CM = `[[2227, 8], [145, 12]]`.

## 15. SHAP Explanations (XGBoost TreeExplainer)
### Top 5 Global Features
| Rank | Feature | Mean |SHAP| |
| :--- | :--- | :--- |
| 1 | `num__rider_load` | 0.4821 |
| 2 | `num__distance_km` | 0.4514 |
| 3 | `num__order_value_inr` | 0.4246 |
| 4 | `cat__payment_mode_cod` | 0.4032 |
| 5 | `num__promo_used` | 0.2505 |

### Three Individual Test Orders (Additivity Verified within 1e-4)
- **Highest risk** (`order_id=101619`, p=`0.9480`, base=`-0.0005`, raw margin=`2.9030`, additivity diff=`9.63e-08`): Top 3 drivers: `num__rider_load` (+2.1200), `cat__payment_mode_cod` (+1.0887), `num__distance_km` (-0.4273). *Ops view:* `num__rider_load` pushes risk up most strongly for this order.
- **Median risk** (`order_id=103761`, p=`0.2536`, base=`-0.0005`, raw margin=`-1.0797`, additivity diff=`9.63e-08`): Top 3 drivers: `num__distance_km` (+0.9558), `num__order_value_inr` (-0.7016), `num__rider_load` (-0.4623). *Ops view:* `num__distance_km` pushes risk up most strongly for this order.
- **Lowest risk** (`order_id=104266`, p=`0.0075`, base=`-0.0005`, raw margin=`-4.8903`, additivity diff=`9.63e-08`): Top 3 drivers: `num__rider_load` (-1.2604), `num__avg_prep_min` (-1.0711), `num__promo_used` (-0.8636). *Ops view:* `num__rider_load` lowers cancellation risk most strongly for this order.

## 16. Saved Artefact
- **Model Path:** `models/cancel_pipeline.joblib` (`0.00` MB, under 25 MB limit), with `FunctionTransformer(build_features, ...)` as step 1.
