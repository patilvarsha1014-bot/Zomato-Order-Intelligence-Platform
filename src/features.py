from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.base import BaseEstimator, TransformerMixin
def build_features(df, freq_counts):

    df = df.copy()

    project_root = Path(__file__).resolve().parents[1]

    restaurants = pd.read_csv(
        project_root / "data" / "restaurants.csv"
    )


    df = df.merge(
        restaurants,
        on="restaurant_id",
        how="left"
    )



    df["restaurant_frequency"] = (
    df["restaurant_id"].map(freq_counts).fillna(0)
)

    df["rain_indicator"] = df["weather"].isin(
        ["rain", "heavy_rain"]
    ).astype(int)

    df["distance_rain_interaction"] = (
    df["distance_km"] * df["rain_indicator"]
)

    df["distance_band"] = pd.cut(
    df["distance_km"],
    bins=[-float("inf"), 2, 5, float("inf")],
    labels=["short", "medium", "long"]
)

    df["order_ts"] = pd.to_datetime(df["order_ts"])

    df["hour"] = df["order_ts"].dt.hour

    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)

    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    df["peak_hour"] = df["hour"].between(19, 21).astype(int)

    return df

class RestaurantFrequencyTransformer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        self.freq_counts_ = (
            X["restaurant_id"].value_counts().to_dict()
        )
        return self

    def transform(self, X):
        return build_features(X, self.freq_counts_)

def make_eta_validation_split(train_df):

    # Split the original training dataframe
    train_part, val_part = train_test_split(
        train_df,
        test_size=0.2,
        random_state=42
    )

    # Target variable
    y_train = train_part["delivery_time_min"]
    y_val = val_part["delivery_time_min"]

    # Columns that must not be used as model features
    drop_columns = [
        "delivery_time_min",
        "cancelled",
        "refund_issued",
        "is_value_outlier",
        "order_id",
        "customer_id"
    ]

    X_train = train_part.drop(columns=drop_columns)
    X_val = val_part.drop(columns=drop_columns)

    return X_train, X_val, y_train, y_val
