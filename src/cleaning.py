import pandas as pd
import numpy as np
from pathlib import Path

def clean_orders(df):
    df=df.copy()

    # Store cleaning audit details
    audit_log = []

    def record_audit(step_name, data):
        missing_columns = [
            "distance_km",
            "prep_time_min",
            "rider_load",
            "weather"
        ]

        missing_count = data[missing_columns].isna().sum().sum()

        audit_log.append({
            "Cleaning Step": step_name,
            "Rows Remaining": len(data),
            "Missing Cells": int(missing_count)
        })

    # Record raw dataset before cleaning
    record_audit("Raw: Before cleaning", df)

    # Cleaning step 1: Remove exact duplicate rows
    df=df.drop_duplicates(keep="first")

    record_audit("Step 1: Remove duplicates", df)
    
    # Cleaning Step 2: Standardise text

    # Remove extra spaces from text columns
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()

    # Standardise city names
    df["city"] = df["city"].str.title()
    df["city"] = df["city"].replace("Bangalore", "Bengaluru")

    # Convert "NA" in weather to actual missing values
    df["weather"] = df["weather"].replace("NA", np.nan)

    record_audit("Step 2: Standardise text", df)
    
    # Cleaning Step 3: Convert data types

    # Convert order value from text to numeric
    df["order_value_inr"] = (
        df["order_value_inr"]
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )

    # Convert order timestamps using the two specified formats
    date_format_1 = pd.to_datetime(
        df["order_ts"],
        format="%Y-%m-%d %H:%M",
        errors="coerce"
    )

    date_format_2 = pd.to_datetime(
        df["order_ts"],
        format="%d/%m/%Y %H:%M",
        errors="coerce"
    )

    df["order_ts"] = date_format_1.fillna(date_format_2)

    record_audit("Step 3: Convert data types", df)

    # Cleaning Step 4: Remove invalid records

    # Remove rows where items are zero
    df = df[df["items"] != 0]

    # Remove rows with negative distance, but preserve missing distances
    df = df[df["distance_km"].isna() | (df["distance_km"] > 0)]

    record_audit("Step 4: Remove invalid records", df)

    # Final validation assertions
    assert df.duplicated().sum() == 0
    assert df["city"].nunique() == 5
    assert (df["items"] >= 1).all()
    assert (df["distance_km"].dropna() > 0).all()
    assert df["order_ts"].notna().all()
    assert df["order_value_inr"].dtype == "float64"

    assert df["order_ts"].min() >= pd.Timestamp("2026-01-01")
    assert df["order_ts"].max() <= pd.Timestamp("2026-04-30 23:59")

    return df, audit_log
    
    if __name__ == "__main__":
      df = pd.read_csv(
        "data/orders.csv",
        keep_default_na=False,
        na_values=[""]
      )

    print("Original rows:", len(df))

    # Apply cleaning
    cleaned_df, audit_log = clean_orders(df)

    # Display audit log
    print("\nDATA CLEANING AUDIT")

    for record in audit_log:
        print(record)

    print("Rows after removing duplicates:", len(cleaned_df))
    print("Duplicates remaining:", cleaned_df.duplicated().sum())

    print("Unique cities:", sorted(cleaned_df["city"].dropna().unique()))
    print("Weather NA values:", (cleaned_df["weather"] == "NA").sum())
    print("Missing weather values:", cleaned_df["weather"].isna().sum())

    print("Order value data type:", cleaned_df["order_value_inr"].dtype)
    print("Order timestamp data type:", cleaned_df["order_ts"].dtype)

    print("Missing order values:", cleaned_df["order_value_inr"].isna().sum())
    print("Missing timestamps:", cleaned_df["order_ts"].isna().sum())

    print(cleaned_df[["order_value_inr", "order_ts"]].head())


    print("Rows after all cleaning steps:", len(cleaned_df))

    print("Rows with zero items:", (cleaned_df["items"] == 0).sum())
    print("Rows with negative distance:", (cleaned_df["distance_km"] < 0).sum())

    print("Minimum items:", cleaned_df["items"].min())
    print("Minimum distance:", cleaned_df["distance_km"].min())


def flag_outliers(train, test):

    train = train.copy()
    test = test.copy()

    # Calculate quartiles using training data only
    Q1 = train["order_value_inr"].quantile(0.25)
    Q3 = train["order_value_inr"].quantile(0.75)

    IQR = Q3 - Q1

    # Calculate IQR fences
    lower_fence = Q1 - 1.5 * IQR
    upper_fence = Q3 + 1.5 * IQR

    # Flag outliers in training data
    train["is_value_outlier"] = (
        (train["order_value_inr"] < lower_fence) |
        (train["order_value_inr"] > upper_fence)
    ).astype(int)

    # Apply the same fences to testing data
    test["is_value_outlier"] = (
        (test["order_value_inr"] < lower_fence) |
        (test["order_value_inr"] > upper_fence)
    ).astype(int)

    print("Training outliers:", train["is_value_outlier"].sum())
    print("Testing outliers:", test["is_value_outlier"].sum())

    return train, test

def impute_train_test(train, test):

    train = train.copy()
    test = test.copy()

    # Calculate medians using training data only
    numeric_columns = [
        "distance_km",
        "prep_time_min",
        "rider_load"
    ]

    for col in numeric_columns:
        median_value = train[col].median()

        print(f"{col} median: {median_value}")
     
        train[col] = train[col].fillna(median_value)
        test[col] = test[col].fillna(median_value)

    # Calculate weather mode using training data only
    weather_mode = train["weather"].mode()[0]
    print("Weather mode:", weather_mode)

    train["weather"] = train["weather"].fillna(weather_mode)
    test["weather"] = test["weather"].fillna(weather_mode)

   

    
    # Validate missing values
    assert train.isna().sum().sum() == 0
    assert test.isna().sum().sum() == 0

    print("Training missing cells:", train.isna().sum().sum())
    print("Testing missing cells:", test.isna().sum().sum())

    return train, test

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

train_flagged, test_flagged = flag_outliers(train, test)

# Apply missing-value imputation
train_imputed, test_imputed = impute_train_test(
    train_flagged, test_flagged
)

print("Imputed training shape:", train_imputed.shape)
print("Imputed testing shape:", test_imputed.shape)

print("Training shape:", train_flagged.shape)
print("Testing shape:", test_flagged.shape)

# Save datasets after outlier flagging and imputation
train_imputed.to_csv("data/train_imputed.csv", index=False)
test_imputed.to_csv("data/test_imputed.csv", index=False)

print("Imputed datasets saved successfully!")