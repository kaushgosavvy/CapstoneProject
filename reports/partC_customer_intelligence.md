# Part C: Customer Segmentation, Anomaly Detection & Recommendation

## 1. Customer Segmentation (K-Means, K = 2 to 7)
| K | WCSS | Dunn Index |
| --- | --- | --- |
| 2.0000 | 3587.0425 | 0.1740 |
| 3.0000 | 900.6426 | 0.3342 |
| 4.0000 | 811.7905 | 0.0108 |
| 5.0000 | 741.7513 | 0.0138 |
| 6.0000 | 702.1487 | 0.0282 |
| 7.0000 | 667.2131 | 0.0282 |

- **Chosen K:** `3` — WCSS drops sharply from `K=2` to `K=3` and flattens after `K=3` (clear elbow), while `K=3` also maintains strong cluster separation on the Dunn index.

## 2. Segment Profiles & PCA
| segment | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share | Business Name | Recommended Action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 338 | 5.08 | 647.27 | 0.15 | 0.40 | High-Ticket Late-Night Diners | Prioritise late-night rider availability and curated premium combos after 9 PM. |
| 1 | 842 | 3.06 | 280.62 | 0.10 | 0.05 | Casual Regulars | Send personalised reorder nudges and low-friction weekend meal bundles. |
| 2 | 620 | 9.01 | 421.31 | 0.45 | 0.10 | Frequent Deal-Seekers | Cap blanket discounts; shift to minimum-basket or loyalty-tier offers. |

### PCA Explained Variance (Sum = `1.000000`, Components for 95% Variance = `3`)
| Component | Explained Variance Ratio | Cumulative |
| --- | --- | --- |
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

### 2D PCA Coordinates of Cluster Centroids
| Segment | PC1 | PC2 |
| --- | --- | --- |
| 0 (High-Ticket Late-Night Diners) | 1.4340 | 2.2305 |
| 1 (Casual Regulars) | -1.5106 | 0.0398 |
| 2 (Frequent Deal-Seekers) | 1.2697 | -1.2700 |

- **PCA Limitation:** PCA only captures linear combinations of the four standardised features, so the resulting axes are harder to interpret in original business units than raw segment means. In addition, projecting onto 2D discards variance from PC3–PC4, which can make distinct clusters appear closer or overlapping in two dimensions.

## 3. Anomaly Detection Comparison (Against `anomaly_truth.csv`)
| Method | Flagged | True Positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Z-score (|z| > 3) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR (1.5x rule) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation Forest (0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

## 4. Isolation Forest Sensitivity & Deployment Choice
| Method | Flagged | True Positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Isolation Forest (contamination=0.005) | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| Isolation Forest (contamination=0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| Isolation Forest (contamination=0.02) | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

- **Deployment Recommendation:** Judging from the table, **Z-score (`|z| > 3`)** achieves `1.000` F1 (`120/120` true positives) and is simplest to deploy if only extreme basket values matter, while **Isolation Forest (`contamination=0.01`, F1 `0.975`)** is preferable in production for catching multi-feature anomalies without tuning a univariate cutoff. A z-score rule fails when strong right skew and extreme outliers inflate the mean and standard deviation ("masking") enough to hide milder anomalies. Although `order_value_inr` is strongly right-skewed (Part A), the 120 injected baskets (`INR 14,000–40,000`) are so far above normal orders that masking does not hide them here.
## 5. Item-Based Collaborative Filtering
- **Matrix Sparsity:** `0.9179` (`19694` ratings across `3000` panel users and `80` restaurants).
- **Neighbour Rule:** Top 10 rated restaurants with positive item-item cosine similarity (ties broken by smaller `restaurant_id`).
- **Test RMSE:** Global-mean predictor = `1.1751`, Item-based CF = `1.0055` (Item-based CF is lower because even with ~`91.8%` sparsity, user mean-centring plus positive-similarity neighbours capture cuisine preferences much better than a single global average).

### Top-5 Recommendations (Refitted on All Ratings)
- **User 1:** `restaurant_id=71` (`2.469076`), `restaurant_id=58` (`2.343936`), `restaurant_id=56` (`2.288605`), `restaurant_id=46` (`2.282392`), `restaurant_id=6` (`2.278685`)
- **User 2:** `restaurant_id=42` (`4.781524`), `restaurant_id=68` (`4.723649`), `restaurant_id=10` (`4.698831`), `restaurant_id=8` (`4.680101`), `restaurant_id=59` (`4.644614`)
- **User 3:** `restaurant_id=1` (`4.000000`), `restaurant_id=11` (`4.000000`), `restaurant_id=12` (`4.000000`), `restaurant_id=13` (`4.000000`), `restaurant_id=14` (`4.000000`)
