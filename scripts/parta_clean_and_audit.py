import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from scipy import stats

from src.cleaning import clean_orders, flag_outliers, impute_train_test


orders = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])

# Run the function on the raw dataset
cleaned_orders = clean_orders(orders)


# Part A - Task 4
train_df, test_df = train_test_split(
    cleaned_orders,
    test_size=0.2,
    stratify=cleaned_orders['cancelled'],
    random_state=42
)

train_df, test_df = flag_outliers(train_df, test_df)
train_imputed, test_imputed = impute_train_test(train_df, test_df)


# Part A - Task 5
# 1. Load the imputed training dataset
train_imputed = pd.read_csv('data/train_imputed.csv')

# Convert order_ts to datetime to ensure correct analysis
train_imputed['order_ts'] = pd.to_datetime(train_imputed['order_ts'])

# 2. Load the helper datasets
restaurants = pd.read_csv('data/restaurants.csv')
customers = pd.read_csv('data/customers.csv')

# Drop the 'city' column from customers before merging to prevent column conflicts/duplicates
if 'city' in customers.columns:
    customers_clean = customers.drop(columns=['city'])
else:
    customers_clean = customers.copy()

# 3. Merge with restaurants using indicator="_merge_restaurant"
merged_df = pd.merge(
    train_imputed,
    restaurants,
    on='restaurant_id',
    how='left',
    indicator='_merge_restaurant'
)

# Assert that no row is left_only for the restaurant merge
assert (merged_df['_merge_restaurant'] != 'left_only').all(), "Assertion Error: Found orders without a matching restaurant!"

# 4. Merge with customers using indicator="_merge_customer"
merged_df = pd.merge(
    merged_df,
    customers_clean,
    on='customer_id',
    how='left',
    indicator='_merge_customer'
)

# Assert that no row is left_only for the customer merge
assert (merged_df['_merge_customer'] != 'left_only').all(), "Assertion Error: Found orders without a matching customer!"

print("Merges completed successfully! All assertions passed.")

# (a) Build a table of mean delivery_time_min, order count, and cancellation rate by city and weather
stats_by_city_weather = merged_df.groupby(['city', 'weather']).agg(
    mean_delivery_time=('delivery_time_min', 'mean'),
    order_count=('order_id', 'count'),
    cancellation_rate=('cancelled', 'mean')
).reset_index()

print("Summary statistics by City and Weather:")
print(stats_by_city_weather)

# (b) Build a per-city table of the percentage of orders with delivery_time_min above 60
merged_df['is_delivery_above_60'] = (merged_df['delivery_time_min'] > 60).astype(int)

pct_above_60_by_city = merged_df.groupby('city').agg(
    percentage_above_60=('is_delivery_above_60', lambda x: x.mean() * 100)
).reset_index()

print("Percentage of orders with delivery time above 60 minutes by city:")
print(pct_above_60_by_city)


# Part A - Task 6 (NumPy exercise)
delivery_time_arr = merged_df['delivery_time_min'].to_numpy()
city_arr = merged_df['city'].to_numpy()
weather_arr = merged_df['weather'].to_numpy()

unique_cities = np.sort(np.unique(city_arr))

pct_numpy_delivery_above_60min = {}
for city in unique_cities:
    city_mask = (city_arr == city)
    orders_over_60min_mask = (delivery_time_arr > 60)
    percent_order_60_city = (np.sum(city_mask & orders_over_60min_mask) / np.sum(city_mask)) * 100
    pct_numpy_delivery_above_60min[city] = percent_order_60_city

# pandas equivalent
pct_pandas_delivery_above_60min = merged_df.groupby('city')['delivery_time_min'].apply(lambda x: (x > 60).mean() * 100).to_dict()
print(pct_numpy_delivery_above_60min)
print(pct_pandas_delivery_above_60min)

# Assert both match within 1e-6
max_pct_diff = max(abs(pct_numpy_delivery_above_60min[c] - pct_pandas_delivery_above_60min[c]) for c in unique_cities)
for city in unique_cities:
    diff = abs(pct_numpy_delivery_above_60min[city] - pct_pandas_delivery_above_60min[city])
    assert diff < 1e-6, f"Mismatch for city:{city} by {diff}"
print(f"Assertion (a) passed: NumPy percentage above 60 minutes matches within {1e-6}! (max diff: {max_pct_diff:.2e})")

unique_weather = np.sort(np.unique(weather_arr))

# --- (b) 5 by 3 matrix of mean delivery time by city and weather ---
mean_delivery_matrix = np.zeros((5, 3))

for row_idx, city in enumerate(unique_cities):
    for col_idx, weather in enumerate(unique_weather):
        combined_mask = (city_arr == city) & (weather_arr == weather)
        mean_delivery_matrix[row_idx, col_idx] = np.mean(delivery_time_arr[combined_mask])

# Calculate pandas equivalent for validation
pandas_pivot = merged_df.groupby(['city', 'weather'])['delivery_time_min'].mean().unstack().loc[unique_cities, unique_weather].to_numpy()

max_matrix_diff = float(np.max(np.abs(mean_delivery_matrix - pandas_pivot)))
assert np.allclose(mean_delivery_matrix, pandas_pivot, atol=1e-6), "Matrix mismatch!"
print(f"Assertion (b) passed: 5x3 mean delivery time matrix matches within {1e-6}! (max diff: {max_matrix_diff:.2e})")

readable_matrix_df = pd.DataFrame(
    mean_delivery_matrix,
    index=unique_cities,
    columns=unique_weather
)

print("\n5x3 Mean Delivery Time Matrix (City x Weather):")
print(readable_matrix_df)


# Part A - Task 7 (Exploratory analysis on the training set)
raw_orders = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])

# --- 2. Calculate Skewness Table ---
delivery_before = train_df['delivery_time_min']
val_before = train_df['order_value_inr']

delivery_after = np.log1p(delivery_before)
val_after = np.log1p(val_before)

skew_del_before = stats.skew(delivery_before.dropna())
skew_del_after = stats.skew(delivery_after.dropna())
skew_val_before = stats.skew(val_before.dropna())
skew_val_after = stats.skew(val_after.dropna())

# --- 3. Calculate Correlations with delivery_time_min ---
numeric_cols = merged_df.select_dtypes(include=[np.number]).columns
drop_cols = [c for c in ['delivery_time_min', 'order_id', 'customer_id', 'restaurant_id', 'is_delivery_above_60'] if c in numeric_cols]
correlations = merged_df[numeric_cols].corr()['delivery_time_min'].drop(drop_cols)
top_3_corr = correlations.abs().nlargest(3)
top_3_features = [(feat, correlations[feat]) for feat in top_3_corr.index]

# --- 4. Gather Data Quality Metrics (on deduplicated raw orders) ---
duplicates_removed = raw_orders.drop_duplicates(keep='first')
zero_items_count = (pd.to_numeric(duplicates_removed['items'], errors='coerce') == 0).sum()
raw_dist_num = pd.to_numeric(duplicates_removed['distance_km'], errors='coerce')
neg_distance_count = (raw_dist_num < 0).sum()
accuracy_defects = int(zero_items_count + neg_distance_count)

completeness_defects = int(
    duplicates_removed[['distance_km', 'prep_time_min', 'rider_load', 'weather']].isna().sum().sum()
    + (duplicates_removed['weather'] == 'NA').sum()
)

raw_val_str = duplicates_removed['order_value_inr'].astype(str)
text_val_count = (raw_val_str.str.contains('INR') | raw_val_str.str.contains(',')).sum()
city_casing_count = (~duplicates_removed['city'].isin(['Bengaluru', 'Delhi', 'Hyderabad', 'Mumbai', 'Pune'])).sum()
date_format_count = duplicates_removed['order_ts'].astype(str).str.contains('/').sum()
consistency_defects = int(text_val_count + city_casing_count + date_format_count)

timestamp_defects = int(((cleaned_orders['order_ts'] < '2026-01-01') | (cleaned_orders['order_ts'] > '2026-04-30 23:59')).sum())

skewness_table = f"""\n### Exploratory Analysis Report (Training Set)

#### Skewness before and after Log Transform (log1p)
| Feature | Skewness (Before) | Skewness (After) |
| :--- | :--- | :--- |
| `delivery_time_min` | {skew_del_before:.4f} | {skew_del_after:.4f} |
| `order_value_inr` | {skew_val_before:.4f} | {skew_val_after:.4f} |
"""

corr_table = """\n#### Top 3 Features Correlated with `delivery_time_min`
| Feature | Pearson Correlation Coefficient |
| :--- | :--- |
"""
for feat, coeff in top_3_features:
    corr_table += f"| `{feat}` | {coeff:.4f} |\n"

timeliness_str = "None found, 0 rows" if timestamp_defects == 0 else f"{timestamp_defects} rows"    

dq_table = f"""\n#### Data Quality Audit Table (Deduplicated Raw Orders)
| Dimension | Concrete Defect Found | Affected Rows | Task 2 Cleaning Step |
| :--- | :--- | :--- | :--- |
| **Accuracy** | Impossible item counts (equal to 0) or negative distance_km | {accuracy_defects} | Step 4 (Remove impossible values) |
| **Completeness** | Genuinely missing values (NaN) and text 'NA' placeholder in weather | {completeness_defects} | Step 2 (Standardise strings) |
| **Consistency** | Order values stored as text ({text_val_count}), non-standard city spelling/casing ({city_casing_count}), and dd/mm/YYYY dates ({date_format_count}) | {consistency_defects} | Step 2 & 3 (Standardise strings & Correct types) |
| **Timeliness** | Timestamps falling outside 2026-01-01 to 2026-04-30 or in the future | {timeliness_str}| Verified during parsing in Step 3 |
"""

full_report = skewness_table + corr_table + dq_table
with open("reports/partA_data_audit.md", "a") as f:
    f.write(full_report)


# Part A - Task 8 (Hypothesis Tests)
alpha = 0.05

# 1. Shapiro-Wilk & Two-Group Comparison (Clear vs Rain)
clear_delivery = merged_df[merged_df['weather'] == 'clear']['delivery_time_min']
rain_delivery = merged_df[merged_df['weather'] == 'rain']['delivery_time_min']

sample_clear = clear_delivery.sample(n=500, random_state=42)
sample_rain = rain_delivery.sample(n=500, random_state=42)

shapiro_clear_stat, shapiro_clear_p = stats.shapiro(sample_clear)
shapiro_rain_stat, shapiro_rain_p = stats.shapiro(sample_rain)

clear_normal = shapiro_clear_p > alpha
rain_normal = shapiro_rain_p > alpha

if clear_normal and rain_normal:
    test_name = "Independent two-sample t-test"
    test_stat, test_p = stats.ttest_ind(sample_clear, sample_rain, equal_var=False)
    normality_note = "Both samples look normal (p > 0.05), so an independent two-sample t-test is used."
else:
    test_name = "Mann-Whitney U test"
    test_stat, test_p = stats.mannwhitneyu(sample_clear, sample_rain, alternative='two-sided')
    normality_note = "Shapiro-Wilk indicates non-normality (p <= 0.05), so the non-parametric Mann-Whitney U test is used."

if test_p < alpha:
    t1_decision = "Reject H0: rain significantly shifts delivery times, so operations should adjust delivery promises and rider incentives during wet weather."
else:
    t1_decision = "Fail to reject H0: there is no statistically significant difference in delivery times between clear and rainy weather."

# 2. Compare Delivery Time Across Cities (Five-way evaluation)
city_groups = [group['delivery_time_min'].values for name, group in merged_df.groupby('city')]

if not (clear_normal and rain_normal):
    anova_kw_name = "Kruskal-Wallis test"
    anova_kw_stat, anova_kw_p = stats.kruskal(*city_groups)
else:
    anova_kw_name = "One-way ANOVA"
    anova_kw_stat, anova_kw_p = stats.f_oneway(*city_groups)

if anova_kw_p < alpha:
    t2_decision = "Reject H0: delivery times differ significantly across cities, so operations should investigate city-specific bottlenecks and SLAs."
else:
    t2_decision = "Fail to reject H0: median delivery times do not differ significantly across the five cities, so uniform city-level baselines are appropriate."

# 3. Chi-square test of independence: payment_mode vs cancelled
contingency_table = pd.crosstab(merged_df['payment_mode'], merged_df['cancelled'])
chi2_stat, chi2_p, dof, expected_freq = stats.chi2_contingency(contingency_table)

if chi2_p < alpha:
    t3_decision = "Reject H0: payment mode and cancellation are associated, though a significant association does not prove causation because confounders like order value or weather may drive both."
else:
    t3_decision = "Fail to reject H0: there is no statistically significant association between payment mode and cancellation, and even a significant association would not prove causation due to potential confounders."

observed_df = pd.crosstab(
    merged_df['payment_mode'],
    merged_df['cancelled'],
    margins=True,
    margins_name='Total'
)
expected_df = pd.DataFrame(
    expected_freq,
    index=observed_df.index[:-1],
    columns=observed_df.columns[:-1]
)
expected_df['Total'] = expected_df.sum(axis=1)
expected_df.loc['Total'] = expected_df.sum(axis=0)

# 4. Confidence Interval
n_delivery = len(merged_df['delivery_time_min'])
x_bar = merged_df['delivery_time_min'].mean()
s_std = merged_df['delivery_time_min'].std(ddof=1)
margin_of_error = 1.96 * (s_std / np.sqrt(n_delivery))
ci_lower = x_bar - margin_of_error
ci_upper = x_bar + margin_of_error

hyp_report = f"""
### Hypothesis Tests (Imputed Training Set, alpha = {alpha})

#### 1. Clear vs. Rain Delivery Time ({test_name})
- **H0:** The distributions of `delivery_time_min` in clear and rain weather are equal.
- **H1:** The distributions of `delivery_time_min` in clear and rain weather differ.
- **Shapiro-Wilk:** Clear stat={shapiro_clear_stat:.4f} (p={shapiro_clear_p:.6g}), Rain stat={shapiro_rain_stat:.4f} (p={shapiro_rain_p:.6g}). {normality_note}
- **Test Statistic & p-value:** {test_name} stat={test_stat:.4f}, p={test_p:.6g} (alpha={alpha})
- **Decision:** {t1_decision}

#### 2. Delivery Time Across Five Cities ({anova_kw_name})
- **H0:** All five cities have the same median `delivery_time_min`.
- **H1:** At least one city has a different median `delivery_time_min`.
- **Test Statistic & p-value:** {anova_kw_name} stat={anova_kw_stat:.4f}, p={anova_kw_p:.6g} (alpha={alpha})
- **Decision:** {t2_decision}

#### 3. Payment Mode vs. Cancellation (Chi-Square Test of Independence)
- **H0:** `payment_mode` and `cancelled` are independent.
- **H1:** `payment_mode` and `cancelled` are not independent.
- **Test Statistic & p-value:** Chi2 stat={chi2_stat:.4f}, p={chi2_p:.6g} (alpha={alpha})
- **Decision:** {t3_decision}

**Observed Frequency Table:**
{observed_df.to_string()}

**Expected Frequency Table:**
{expected_df.round(2).to_string()}

#### 4. 95% Confidence Interval & Error Definitions
- **95% Confidence Interval:** `[{ci_lower:.4f}, {ci_upper:.4f}]` minutes (mean={x_bar:.4f}, sd={s_std:.4f}, n={n_delivery}).
- **Confidence Interval Interpretation:** If we repeated this sampling process infinitely, 95% of the calculated intervals would contain the true, unknown population mean delivery time.
- **Type I Error (Test 1):** Concluding that rain affects delivery times when in reality weather has no effect.
- **Type II Error (Test 1):** Failing to detect that rain impacts delivery times when a true difference actually exists.
"""

print(hyp_report)
with open("reports/partA_data_audit.md", "a") as f:
    f.write(hyp_report)