# Part B — Stage 1: Delivery-Time (ETA) Regression Model

## 1. Problem Framing & Baseline
- **Business Goal:** Show customers a delivery time they can trust at checkout.
- **ML Problem Type:** Supervised tabular regression.
- **Target Variable:** `delivery_time_min` (continuous, in minutes).
- **Primary Evaluation Metric:** Root Mean Squared Error (RMSE, in minutes), which penalises large ETA misses more heavily than MAE.
- **Baseline Model:** Constant predictor using the training-set mean (`53.9166` minutes).
- **Baseline Test RMSE:** `14.7496` minutes (reporting benchmark only; not used for model selection or logged in `experiment_log.csv`).
- **Success Criterion:** Final model must reduce test RMSE by at least 30% relative to the baseline (`<= 10.3247` minutes).

## 3. Linear & Distance-Based Models (5-Fold CV)
- **Linear Regression CV RMSE:** `4.7938` ± `0.1416` minutes.

### Top 3 Linear Regression Coefficients (by absolute value)
| Feature | Coefficient (min) |
| :--- | :--- |
| `cat__weather_heavy_rain` | 14.0564 |
| `num__distance_km` | 11.6361 |
| `cat__weather_rain` | 6.0030 |

Numeric features are standardised (change in minutes per 1 SD). One-hot dummy coefficients represent the difference in minutes relative to the dropped baseline category:
- `city` baseline: `Bengaluru`
- `weather` baseline: `clear`
- `payment_mode` baseline: `card`
- `cuisine` baseline: `Biryani`
- `distance_band` baseline: `long`

### KNN Regressor (Odd k from 3 to 31)
| k | Mean CV RMSE | Std CV RMSE |
| :--- | :--- | :--- |
| 3 | 7.8618 | 0.2364 |
| 5 | 7.4518 | 0.2475 |
| 7 | 7.2470 | 0.2675 |
| 9 | 7.1766 | 0.2483 |
| 11 | 7.1585 | 0.2423 |
| 13 | 7.1365 | 0.2554 |
| 15 | 7.1312 | 0.2584 |
| 17 | 7.1348 | 0.2485 |
| 19 | 7.1493 | 0.2580 |
| 21 | 7.1620 | 0.2501 |
| 23 | 7.1743 | 0.2483 |
| 25 | 7.1898 | 0.2426 |
| 27 | 7.2035 | 0.2470 |
| 29 | 7.2145 | 0.2438 |
| 31 | 7.2347 | 0.2451 |

- **Chosen k:** `15` (Mean CV RMSE: `7.1312` minutes).

## 4. Regularised Linear Models (5-Fold CV)
| Model | Best Hyperparameters | Mean CV RMSE |
| :--- | :--- | :--- |
| Ridge | `alpha=2.154` | `4.7938` |
| Lasso | `alpha=0.003594` | `4.7925` |
| ElasticNet | `alpha=0.001`, `l1_ratio=0.8` | `4.7935` |

- **Lasso Zeroed Coefficients:** `4` feature(s) set to exactly zero: `num__price_tier`, `num__hour_sin`, `cat__city_Mumbai`, `cat__cuisine_Pizza` (a zeroed dummy means no difference from its baseline category).
- **Why Lasso zeroes features while Ridge does not:** Lasso's L1 penalty (`sum(|w|)`) forms a diamond-shaped constraint with sharp corners on the coordinate axes where solutions hit exact zeros, whereas Ridge's circular L2 penalty (`sum(w^2)`) shrinks coefficients smoothly toward zero without reaching it.

## 5. Tree Ensembles (80/20 ETA Validation Split)
- **Random Forest $R^2$:** Out-of-Bag = `0.8680`, ETA Validation = `0.8649`, Test (reporting only) = `0.8653`.
- **XGBoost Early Stopping:** Best iteration = `164` (ETA Validation RMSE = `4.9580` minutes).

### Random Forest Top 5 Features (Impurity vs. Permutation)
| Rank | Feature | Impurity Importance |
| :--- | :--- | :--- |
| 1 | `num__distance_km` | 0.6566 |
| 2 | `num__prep_time_min` | 0.1492 |
| 3 | `num__dist_x_rain` | 0.0586 |
| 4 | `num__rider_load` | 0.0271 |
| 5 | `num__peak_hour` | 0.0228 |

| Rank | Feature | Permutation Importance |
| :--- | :--- | :--- |
| 1 | `num__distance_km` | 1.0394 |
| 2 | `num__prep_time_min` | 0.2199 |
| 3 | `num__dist_x_rain` | 0.0930 |
| 4 | `num__rider_load` | 0.0409 |
| 5 | `num__peak_hour` | 0.0395 |

- **Why they may disagree:** Impurity-based importance is computed on training splits and favours continuous or high-cardinality features with many split points, whereas permutation importance measures the actual drop in validation accuracy when a feature is shuffled and splits credit across correlated features.

## 6. Final Model Selection & Experiment Tracking
- **Protocol:** Hyperparameter search used 5-fold CV on `train_df` (`RandomizedSearchCV`, 20 configs) and the 80/20 ETA validation split; the test set was evaluated once for the `FINAL` row in `experiments/experiment_log.csv`.
- **Final Test Metrics (`FINAL` row):** RMSE = `4.9583` min, MAE = `3.5897` min, $R^2$ = `0.8870`.
- **30% Baseline Reduction Target (`<= 10.3247` min):** **Yes** (`66.38%` reduction from baseline `14.7496` min).

## 7. Residual & Segment Analysis (Test Set)
- **Overall Residuals (`actual - predicted`):** Mean = `0.0164` min, Std = `4.9593` min.
- **Business Interpretation:** A typical ETA estimate is off by roughly `3.6` minutes (MAE) to `5.0` minutes (RMSE).

### Test RMSE by City
| City | Count | Test RMSE (min) | Residual Std (min) |
| :--- | :--- | :--- | :--- |
| Bengaluru | 518 | 4.8298 | 4.8343 |
| Delhi | 450 | 4.6437 | 4.6463 |
| Hyderabad | 426 | 4.9956 | 5.0010 |
| Mumbai | 525 | 4.7147 | 4.7177 |
| Pune | 473 | 5.5782 | 5.5761 |

### Test RMSE by Distance Band (and Distance Missing)
| Distance Band | Count | Test RMSE (min) | Residual Std (min) |
| :--- | :--- | :--- | :--- |
| short (0-3 km] | 950 | 3.6093 | 3.6112 |
| medium (3-6 km] | 866 | 4.2035 | 4.2060 |
| long (>6 km) | 485 | 5.3798 | 5.3848 |
| distance missing | 91 | 13.7047 | 13.7806 |

- **Error Spread with Distance:** Check whether RMSE and residual std rise from `short (0-3 km)` to `long (>6 km)` above; because longer trips accumulate traffic and rider variance, wider ETA ranges (rather than a single point minute) should be shown for long or missing-distance orders.
- **Limitations:** Predictions are least reliable when `distance_km` is missing (forcing median imputation) or on long-distance orders during severe weather where variance is highest. Additionally, any drift in restaurant prep times or fleet load not captured at quote time directly widens residual error.

## 8. Saved Artefact
- **Path:** `models/eta_pipeline.joblib` (`0.07` MB, under the 25 MB limit).
- **SHA-256:** `cc78e18b0bfb3b8cd84c21b5300111d1b0bc79d99d4023ee0ea34d3776522d5c`
- **Security Note:** A `joblib` / `pickle` model file can execute arbitrary code during deserialisation and must **never** be loaded from an untrusted source.
