# Part A: Data Audit Report

| Step | Row Count | Missing Values |
| :--- | :--- | :--- |
| 0. Counts before cleanup | 12400 | 1245 |
| 1. Removing duplicates | 12000 | 1200 |
| 2. Standardising strings | 12000 | 1440 |
| 3. Correcting types | 12000 | 1440 |
| 4. Remove impossible values | 11960 | 1437 |

Total rows flagged for outliers: Training data : 124, Test data: 30### Exploratory Analysis Report

#### Skewness before and after Log Transform ($log(1+x)$)
| Feature | Skewness (Before) | Skewness (After) |
| :--- | :--- | :--- |
| `delivery_time_min` | 0.7171 | -0.0730 |
| `order_value_inr` | 10.5761 | 0.6739 |

#### Top 3 Features Correlated with `delivery_time_min`
| Feature | Pearson Correlation Coefficient |
| :--- | :--- |
| `is_delivery_above_60` | 0.7927 |
| `distance_km` | 0.7820 |
| `prep_time_min` | 0.3703 |

#### Data Quality Audit Table
| Dimension | Concrete Defect Found | Affected Rows | Task 2 Cleaning Step |
| :--- | :--- | :--- | :--- |
| **Accuracy** | Impossible item counts (equal to 0) or negative distance_km | 40 | Step 4 (Remove impossible values) |
| **Completeness**| Genuinely missing values (NaN) and text 'NA' placeholder in weather | 1491 | Step 2 (Standardise strings) |
| **Consistency** | Order values stored as string text (e.g., 'INR 1,240') and non-standardised city names / casing | 2659 | Step 2 & 3 (Standardise strings & Correct types) |
| **Timeliness** | Timestamps falling outside 2026-01-01 to 2026-04-30 or in the future | None found, 0 rows | Verified during parsing in Step 3 |
