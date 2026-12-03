import os
import pandas as pd
import numpy as np


def clean_orders(df):
    '''
    This function takes a pandas dataframe as input, removes the exact duplicate rows keeping the first one,
    standardises strings, parses dates, and removes impossible values. It logs the row count and missing value count after
    each step to reports/partA_data_audit.md.
    '''

    df_clean = df.copy()
    log = []
    # Before starting cleanup
    log.append({
        "Step": "0. Counts before cleanup",
        "Row Count": len(df_clean),
        "Missing Values": df_clean[['distance_km', 'prep_time_min', 'rider_load', 'weather']].isna().sum().sum()
    })

    # Step 1: Removing duplicate rows
    df_clean = df_clean.drop_duplicates(keep='first')
    log.append({
        "Step": "1. Removing duplicates",
        "Row Count": len(df_clean),
        "Missing Values": df_clean[['distance_km', 'prep_time_min', 'rider_load', 'weather']].isna().sum().sum()
    })

    # Step 2: Standardise strings
    for col in df_clean.select_dtypes(include='object').columns:
        df_clean[col] = df_clean[col].str.strip()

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

    # Retain rows where items >= 1 AND (distance_km > 0 OR distance_km is NaN)
    valid_mask = (df_clean['items'] >= 1) & ((df_clean['distance_km'] > 0) | df_clean['distance_km'].isna())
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

    # Assertion Checks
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
    print("All assertions passed successfully!")
    print(f"Final cleaned row count: {cleaned_row_count} (Reference expected: 11,960)")
    return df_clean


def flag_outliers(train, test):
    '''This function accepts train and test dataframes and adds a column
    is_value_outlier (1 where order_value_inr lies outside the interquartile-range fences,
    Q1 minus 1.5 times IQR and Q3 plus 1.5 times IQR, computed on the training set and applied to both sets),
    and reports how many rows each set flags'''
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

    missing_total = (
        train_df[['distance_km', 'prep_time_min', 'rider_load', 'weather']].isna().sum().sum()
        + test_df[['distance_km', 'prep_time_min', 'rider_load', 'weather']].isna().sum().sum()
    )
    table_row = f"| 5. Flag outliers (train={train_outlier_count}, test={test_outlier_count}) | {len(train_df)} train / {len(test_df)} test | {missing_total} |\n"
    with open("reports/partA_data_audit.md", "a") as f:
        f.write(table_row)
    print(f"Total rows flagged for outliers: Training data: {train_outlier_count}, Test data: {test_outlier_count}")

    # Saving train and test data to csv (keep missing values)
    train_df.to_csv('data/train.csv', index=False)
    test_df.to_csv('data/test.csv', index=False)
    print("Saved data/train.csv and data/test.csv.")
    return train_df, test_df


def impute_train_test(train, test):
    '''
    This function accepts train and test dataframes and imputes missing values in train and test datasets using training set statistics.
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

    table_row = f"| 6. Impute train & test (median/mode) | {len(train_df)} train / {len(test_df)} test | 0 |\n"
    with open("reports/partA_data_audit.md", "a") as f:
        f.write(table_row)

    # Save data/train_imputed.csv and data/test_imputed.csv
    train_df.to_csv('data/train_imputed.csv', index=False)
    test_df.to_csv('data/test_imputed.csv', index=False)
    print("Saved data/train_imputed.csv and data/test_imputed.csv successfully. Assertions passed!")

    return train_df, test_df