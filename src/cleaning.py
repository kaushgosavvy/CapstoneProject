import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

orders = pd.read_csv(r"data\orders.csv", keep_default_na=False, na_values=[""])



def clean_orders(df):
    '''
    This function takes a pandas dataframe as input, removes the exact duplicate rows keeping the first one,
    standardises strings,parses dates,and removes impossible values. It logs the row count and missing value count after
    each step to reports/partA_data_audit.md.
    '''

    df_clean = df.copy()
    log = []
    #columns_to_audit = ['distance_km', 'prep_time_min', 'rider_load', 'weather']
    
    

    # --- Step 1: Removing duplicate rows ---
    df_clean = df_clean.drop_duplicates(keep='first')
    log.append({
        "Step": "1. Removing duplicates",
        "Row Count": len(df_clean),
        "Missing Values": df_clean[['distance_km', 'prep_time_min', 'rider_load', 'weather']].isna().sum().sum()
    })
    
    # --- Step 2: Standardise strings ---
    
    for col in df_clean.select_dtypes(include='object').columns:
        df_clean[col] = df_clean[col].astype(str).str.strip()
        
    # Converting city to title case and mapping Bangalore to Bengaluru
    if 'city' in df_clean.columns:
        df_clean['city'] = df_clean['city'].str.title().replace({"Bangalore": "Bengaluru"})
        
    # Replacing string 'NA' in weather with true missing value (NaN)
    if 'weather' in df_clean.columns:
        df_clean['weather'] = df_clean['weather'].replace('NA', np.nan)
        
    log.append({
        "Step": "2. Standardising strings",
        "Row Count": len(df_clean),
        "Missing Values": df_clean[['distance_km', 'prep_time_min', 'rider_load', 'weather']].isna().sum().sum()
    })
    
    # --- Step 3: Correcting types ---
    if 'order_value_inr' in df_clean.columns:
        df_clean['order_value_inr'] = (
            df_clean['order_value_inr']
            .astype(str)
            .str.replace('INR', '', regex=False)
            .str.replace(',', '', regex=False)
            .str.strip()
        )
        df_clean['order_value_inr'] = pd.to_numeric(df_clean['order_value_inr'], errors='coerce')
        
    # Parse order_ts using separate explicit formats
    if 'order_ts' in df_clean.columns:
        ts_series = df_clean['order_ts'].astype(str)
        mask_hyphen = ts_series.str.contains('-')
        parsed_ts = pd.Series(pd.NaT, index=df_clean.index)
        
        # Parse year-first formats (e.g., 2026-02-08 15:11)
        parsed_ts[mask_hyphen] = pd.to_datetime(ts_series[mask_hyphen], format='%Y-%m-%d %H:%M', errors='raise')
        # Parse day-first formats (e.g., 26/03/2026 13:53)
        parsed_ts[~mask_hyphen] = pd.to_datetime(ts_series[~mask_hyphen], format='%d/%m/%Y %H:%M', errors='raise')
        
        df_clean['order_ts'] = parsed_ts
        
    log.append({
        "Step": "3. Correcting types",
        "Row Count": len(df_clean),
        "Missing Values": df_clean[['distance_km', 'prep_time_min', 'rider_load', 'weather']].isna().sum().sum()
    })
    
    # --- Step 4: Removing impossible values ---
    df_clean['distance_km'] = pd.to_numeric(df_clean['distance_km'], errors='coerce')
    df_clean['items'] = pd.to_numeric(df_clean['items'], errors='coerce')
    
    # Retain rows where items != 0 AND (distance_km >= 0 OR distance_km is NaN)
    valid_mask = (df_clean['items'] != 0) & ((df_clean['distance_km'] >= 0) | df_clean['distance_km'].isna())
    df_clean = df_clean[valid_mask]
    
    log.append({
        "Step": "4. Remove impossible values",
        "Row Count": len(df_clean),
        "Missing Values": df_clean[['distance_km', 'prep_time_min', 'rider_load', 'weather']].isna().sum().sum()
    })
    
    # Generate markdown audit report
    os.makedirs('reports', exist_ok=True)
    
    md_table = "| Step | Row Count | Missing Values |\n| :--- | :--- | :--- |\n"
    for entry in log:
        md_table += f"| {entry['Step']} | {entry['Row Count']} | {entry['Missing Values']} |\n"
        
    with open('reports/partA_data_audit.md', 'w') as f:
        f.write("# Part A: Data Audit Report\n\n" + md_table)
        
    print("Audit logged successfully to reports/partA_data_audit.md:")
    print(md_table)

    #Assertion Checks
    # Assert: No duplicate rows
    assert df_clean.duplicated().sum() == 0, "Validation Error: Duplicate rows found in cleaned data!"

    # Assert: City has exactly the five specified values
    expected_cities = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
    actual_cities = set(df_clean['city'].unique())
    assert actual_cities == expected_cities, f"Validation Error: Cities do not match exactly! Found: {actual_cities}"

    # Assert: items is at least 1
    assert (df_clean['items'] >= 1).all(), "Validation Error: Found rows with items less than 1!"

    # Assert: distance_km is positive where present (ignoring NaNs)
    valid_distances = df_clean['distance_km'].dropna()
    assert (valid_distances > 0).all(), "Validation Error: Found non-positive distances!"

    # Assert: every order_ts is parsed (no missing timestamps in cleaned dataset)
    assert df_clean['order_ts'].notna().all(), "Validation Error: Found unparsed or missing timestamps!"

    # Assert: order_ts between 2026-01-01 00:00 and 2026-04-30 23:59 inclusive
    min_ts = pd.Timestamp('2026-01-01 00:00:00')
    max_ts = pd.Timestamp('2026-04-30 23:59:00')
    assert (df_clean['order_ts'] >= min_ts).all() and (df_clean['order_ts'] <= max_ts).all(), "Validation Error: Timestamps fall outside the expected 2026-01-01 to 2026-04-30 range!"

    # Assert: order_value_inr is numeric and contains no missing values in this column
    assert pd.api.types.is_numeric_dtype(df_clean['order_value_inr']), "Validation Error: order_value_inr is not numeric!"
    assert df_clean['order_value_inr'].notna().all(), "Validation Error: order_value_inr contains missing values!"

    # Print final verification report
    cleaned_row_count = len(df_clean)
    print(f"All assertions passed successfully!")
    print(f"Final cleaned row count: {cleaned_row_count} (Reference expected: 11,960)")
    return df_clean

# Run the function on the raw dataset
cleaned_orders = clean_orders(orders)


#Part A - Task 4
train_df, test_df = train_test_split(
    cleaned_orders,
    test_size=0.2,
    stratify=cleaned_orders['cancelled'],
    random_state=42
)

''' write flag_outliers(train, test) that adds a column
 is_value_outlier (1 where order_value_inr lies outside the interquartile-range fences, 
 Q1 minus 1.5 times IQR and Q3 plus 1.5 times IQR, computed on the training set and applied to both sets), 
 report how many rows each set flags, and keep the flagged rows (do not remove or cap them); '''

def flag_outliers(train, test):
    train_df = train.copy()
    test_df = test.copy()
    q1 = train_df['order_value_inr'].quantile(0.25)
    q3 = train_df['order_value_inr'].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - (iqr * 1.5)
    upper_bound = q3 + (iqr * 1.5)
    train_df['is_value_outlier'] = ((train_df['order_value_inr'] < lower_bound) | (train_df['order_value_inr'] > upper_bound)).astype(int)
    test_df['is_value_outlier'] = ((test_df['order_value_inr'] < lower_bound) | (test_df['order_value_inr'] > upper_bound)).astype(int)
    train_outlier_count = train_df['is_value_outlier'].sum()
    test_outlier_count = test_df['is_value_outlier'].sum()
    add_to_report = f"\nTotal rows flagged for outliers: Training data : {train_outlier_count}, Test data: {test_outlier_count}"
    print(add_to_report)
    with open("reports/partA_data_audit.md","a") as f:
         f.write(add_to_report)
    print("Flagged counts logged successfully to reports/partA_data_audit.md:")

    #Saving train and test data to csv
    train_df.to_csv('data/train.csv', index=False)
    test_df.to_csv('data/test.csv', index=False)
    print("Saved data/train.csv and data/test.csv.")
    

flag_outliers(train_df,test_df)

'''
(b) write impute_train_test(train, test): medians (numeric columns) 
and the mode (weather) are computed on the training set only and applied to both; 
assert zero missing values afterwards; save data/train_imputed.csv and data/test_imputed.csv. 
data/train.csv and data/test.csv keep their missing values (the Part B pipelines impute inside cross-validation).
'''

def impute_train_test(train, test):
    '''
    Imputes missing values in train and test datasets using training set statistics.
    Medians for numeric columns, mode for the 'weather' categorical column.
    '''
    train_df = train.copy()
    test_df = test.copy()
    
    columns_to_impute = ['distance_km', 'prep_time_min', 'rider_load', 'weather']
    
    for col in columns_to_impute:
        if col == 'weather':
            # Mode of training set
            imputation_value = train_df['weather'].mode()[0]
        else:
            # Median of training set
            imputation_value = train_df[col].median()
            
        train_df[col] = train_df[col].fillna(imputation_value)
        test_df[col] = test_df[col].fillna(imputation_value)
    columns_to_audit = ['distance_km', 'prep_time_min', 'rider_load', 'weather']
    assert train_df[columns_to_audit].isna().sum().sum() == 0, "Train set still has missing values!"
    assert test_df[columns_to_audit].isna().sum().sum() == 0, "Test set still has missing values!"
    # Save data/train_imputed.csv and data/test_imputed.csv
    train_df.to_csv('data/train_imputed.csv', index=False)
    test_df.to_csv('data/test_imputed.csv', index=False)
    print("Saved data/train_imputed.csv and data/test_imputed.csv successfully. Assertions passed!")
        
    return train_df, test_df

impute_train_test(train_df,test_df)



'''Merge the imputed training set (data/train_imputed.csv) with restaurants.csv and customers.csv 
using left joins on restaurant_id and customer_id. Use indicator="_merge_restaurant" on the first merge 
and indicator="_merge_customer" on the second (pandas raises a ValueError if a second merge reuses the 
default indicator name), and avoid a renamed duplicate city column (drop customers.city before merging, 
or pass suffixes=("", "_cust")); assert that no row is left_only in either indicator. On the merged table 
build (a) a table of mean delivery_time_min, order count and cancellation rate by city and weather with 
groupby and agg, and (b) a per-city table of the percentage of orders with delivery_time_min above 60. 
These two tables are what task 6 recomputes with NumPy.'''

# 1. Load the imputed training dataset
train_imputed = pd.read_csv('data/train_imputed.csv')

# Convert order_ts to datetime to ensure correct analysis
train_imputed['order_ts'] = pd.to_datetime(train_imputed['order_ts'])

# 2. Load the helper datasets (assuming they are in the root directory or same directory as orders.csv)
restaurants = pd.read_csv(r'data\restaurants.csv')
customers = pd.read_csv(r'data\customers.csv')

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