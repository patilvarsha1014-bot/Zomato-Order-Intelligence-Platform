import pandas as pd
from sklearn.model_selection import train_test_split

from src.cleaning import clean_orders

def run_preprocessing():

    # Load the original orders dataset
    df = pd.read_csv(
        "data/orders.csv",
        keep_default_na=False,
        na_values=[""]
    )

    # Clean the dataset
    cleaned_df, audit_log = clean_orders(df)

    print("Cleaned dataset shape:", cleaned_df.shape)

    # Separate features and target
    X = cleaned_df.drop(columns=["cancelled"])
    y = cleaned_df["cancelled"]

    # Split into 80% training and 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))


    print("\nCancellation distribution:")

    print(
        "Original:",
        y.value_counts(normalize=True)
    )

    print(
        "Training:",
        y_train.value_counts(normalize=True)
    )

    print(
        "Testing:",
        y_test.value_counts(normalize=True)
    )

    # Save training and testing datasets
    train_df = X_train.copy()
    train_df["cancelled"] = y_train

    test_df = X_test.copy()
    test_df["cancelled"] = y_test

    # Outlier detection using IQR (training data only)

    Q1 = train_df["order_value_inr"].quantile(0.25)
    Q3 = train_df["order_value_inr"].quantile(0.75)

    IQR = Q3 - Q1

    lower_fence = Q1 - 1.5 * IQR
    upper_fence = Q3 + 1.5 * IQR

    print("\nIQR Outlier Fences")
    print("Q1:", Q1)
    print("Q3:", Q3)
    print("IQR:", IQR)
    print("Lower fence:", lower_fence)
    print("Upper fence:", upper_fence)

    # Flag outliers in training data
    train_df["is_value_outlier"] = (
        (train_df["order_value_inr"] < lower_fence) |
        (train_df["order_value_inr"] > upper_fence)
    )

    # Apply the same training fences to testing data
    test_df["is_value_outlier"] = (
        (test_df["order_value_inr"] < lower_fence) |
        (test_df["order_value_inr"] > upper_fence)
    )

    # Preserve datasets before imputation
    train_original = train_df.copy()
    test_original = test_df.copy()

    print("\nOutlier counts:")
    print("Training outliers:", train_df["is_value_outlier"].sum())
    print("Testing outliers:", test_df["is_value_outlier"].sum())

    # Missing value imputation using training data only

    # Calculate median values from training data
    prep_time_median = train_df["prep_time_min"].median()
    rider_load_median = train_df["rider_load"].median()

    distance_median = train_df["distance_km"].median()

    # Calculate most frequent weather value from training data
    weather_mode = train_df["weather"].mode()[0]

    print("\nImputation values:")
    print("Preparation time median:", prep_time_median)
    print("Rider load median:", rider_load_median)
    print("Weather mode:", weather_mode)
    print("Distance median:", distance_median)

    # Fill missing values in training data
    train_df["prep_time_min"] = train_df["prep_time_min"].fillna(prep_time_median)
    train_df["rider_load"] = train_df["rider_load"].fillna(rider_load_median)
    train_df["weather"] = train_df["weather"].fillna(weather_mode)
    train_df["distance_km"] = train_df["distance_km"].fillna(distance_median)

    # Fill missing values in testing data using training values
    test_df["prep_time_min"] = test_df["prep_time_min"].fillna(prep_time_median)
    test_df["rider_load"] = test_df["rider_load"].fillna(rider_load_median)
    test_df["weather"] = test_df["weather"].fillna(weather_mode)
    test_df["distance_km"] = test_df["distance_km"].fillna(distance_median)

    # Check missing values after imputation
    print("\nMissing values after imputation:")

    print("Training missing cells:", train_df.isna().sum().sum())
    print("Testing missing cells:", test_df.isna().sum().sum())

    # Check important columns individually
    print("\nTraining missing values:")
    print(train_df[["prep_time_min", "rider_load", "weather"]].isna().sum())

    print("\nTesting missing values:")
    print(test_df[["prep_time_min", "rider_load", "weather"]].isna().sum())

    # Identify all remaining missing values

    print("\nAll remaining training missing values:")
    print(train_df.isna().sum()[train_df.isna().sum() > 0])

    print("\nAll remaining testing missing values:")
    print(test_df.isna().sum()[test_df.isna().sum() > 0])

    print("\nFinal dataset shapes:")
    print("Training:", train_df.shape)
    print("Testing:", test_df.shape)

    # Save datasets with original missing values
    train_original.to_csv("data/train.csv", index=False)
    test_original.to_csv("data/test.csv", index=False)

    # Save datasets after imputation
    train_df.to_csv("data/train_imputed.csv", index=False)
    test_df.to_csv("data/test_imputed.csv", index=False)

    print("\nAll four datasets saved successfully!")

    return cleaned_df, audit_log, train_df, test_df
if __name__ == "__main__":
    run_preprocessing()