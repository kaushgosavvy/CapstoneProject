import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour_sin",
    "hour_cos",
    "peak_hour",
    "restaurant_freq",
    "dist_x_rain",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
]


def build_features(df, freq_counts, restaurants_path="data/restaurants.csv"):
    """Feature engineering step wrapped in FunctionTransformer."""
    out = df.copy()

    # (a) Join restaurant metadata (drop duplicate columns if already present)
    restaurants = pd.read_csv(restaurants_path)
    rest_cols = [c for c in restaurants.columns if c != "restaurant_id" and c in out.columns]
    if rest_cols:
        out = out.drop(columns=rest_cols)
    out = pd.merge(out, restaurants, on="restaurant_id", how="left")

    # (b) Extract hour and peak_hour flag (19 to 21 inclusive)
    ts = pd.to_datetime(out["order_ts"])
    hour = ts.dt.hour
    out["peak_hour"] = ((hour >= 19) & (hour <= 21)).astype(int)

    # (c) Cyclical hour encoding
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)

    # (d) Training-set frequency encoding for restaurant_id (0 if unseen)
    out["restaurant_freq"] = out["restaurant_id"].map(freq_counts).fillna(0).astype(float)

    # (e) Interaction feature (distance * rain indicator) + binned feature
    is_rain = out["weather"].isin(["rain", "heavy_rain"]).astype(int)
    out["dist_x_rain"] = out["distance_km"] * is_rain

    out["distance_band"] = pd.cut(
        out["distance_km"],
        bins=[0, 3, 6, 10, np.inf],
        labels=["short", "medium", "long", "very_long"],
    ).astype("object")

    return out[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def make_preprocessor(drop_first=False):
    """Build ColumnTransformer for numeric imputation+scaling and categorical OHE."""
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(drop="first" if drop_first else None, handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])


def make_eta_preprocessor_pipeline(freq_counts, drop_first=False):
    """Return [FunctionTransformer(build_features), ColumnTransformer] ready for a model."""
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("preprocess", make_preprocessor(drop_first=drop_first)),
    ])