from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import ks_2samp


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used"
]

MODEL_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used"
]

WEATHER_CATEGORIES = [
    "clear",
    "rain",
    "heavy_rain",
    "missing"
]

EPSILON = 1e-4


# --------------------------------------------------
# POPULATION STABILITY INDEX
# --------------------------------------------------

def numeric_psi(reference, actual):

    reference = pd.Series(reference).dropna().astype(float)
    actual = pd.Series(actual).dropna().astype(float)

    if len(reference) == 0 or len(actual) == 0:
        raise ValueError("Reference or actual data is empty.")

    # A constant reference column has one bin.
    if reference.nunique() == 1:
        return 0.0, 1

    if reference.nunique() <= 2:
        return 0.0, 1

    # Ten reference quantile bins.
    quantiles = np.quantile(
        reference,
        np.linspace(0, 1, 11)
    )

    # Remove duplicate edges.
    internal_edges = np.unique(quantiles[1:-1])

    edges = np.concatenate([
        [-np.inf],
        internal_edges,
        [np.inf]
    ])

    reference_bins = pd.cut(
        reference,
        bins=edges,
        include_lowest=True
    )

    actual_bins = pd.cut(
        actual,
        bins=edges,
        include_lowest=True
    )

    bin_count = len(edges) - 1

    expected = (
        reference_bins.value_counts(sort=False)
        .to_numpy(dtype=float)
        .copy() / len(reference)
    )

    observed = (
        actual_bins.value_counts(sort=False)
        .to_numpy(dtype=float)
        .copy() / len(actual)
    )

    # Add epsilon to empty bins.
    expected[expected == 0] += EPSILON
    observed[observed == 0] += EPSILON

    # Normalize proportions.
    expected /= expected.sum()
    observed /= observed.sum()

    psi = np.sum(
        (observed - expected)
        * np.log(observed / expected)
    )

    return float(psi), bin_count


# --------------------------------------------------
# WEATHER CATEGORICAL PSI
# --------------------------------------------------

def weather_psi(reference, actual):

    reference = (
        reference.fillna("missing")
        .astype(str)
    )

    actual = (
        actual.fillna("missing")
        .astype(str)
    )

    expected = (
        reference.value_counts(normalize=True)
        .reindex(WEATHER_CATEGORIES, fill_value=0)
        .to_numpy(dtype=float)
        .copy()
    )

    observed = (
        actual.value_counts(normalize=True)
        .reindex(WEATHER_CATEGORIES, fill_value=0)
        .to_numpy(dtype=float)
        .copy()
    )

    expected[expected == 0] += EPSILON
    observed[observed == 0] += EPSILON

    expected /= expected.sum()
    observed /= observed.sum()

    psi = np.sum(
        (observed - expected)
        * np.log(observed / expected)
    )

    return float(psi)


# --------------------------------------------------
# DRIFT CLASSIFICATION
# --------------------------------------------------

def classify_drift(psi):

    if psi < 0.1:
        return "No drift"

    elif psi <= 0.2:
        return "Monitor"

    return "Significant drift"


# --------------------------------------------------
# NUMERIC FEATURE ANALYSIS
# --------------------------------------------------

def analyze_numeric(reference, actual, feature):

    reference_values = reference[feature].dropna()
    actual_values = actual[feature].dropna()

    ks_result = ks_2samp(
        reference_values,
        actual_values
    )

    psi, bins = numeric_psi(
        reference_values,
        actual_values
    )

    return {
        "Feature": feature,
        "Feature status": (
            "Model feature"
            if feature in MODEL_FEATURES
            else "Not a model feature"
        ),
        "Reference rows": len(reference_values),
        "Actual rows": len(actual_values),
        "KS statistic": round(
            float(ks_result.statistic), 6
        ),
        "KS p-value": round(
            float(ks_result.pvalue), 6
        ),
        "PSI": round(psi, 6),
        "Bins used": bins,
        "Drift status": classify_drift(psi)
    }


# --------------------------------------------------
# WEATHER ANALYSIS
# --------------------------------------------------

def analyze_weather(reference, actual):

    psi = weather_psi(
        reference["weather"],
        actual["weather"]
    )

    return {
        "Feature": "weather",
        "Feature status": "Model feature",
        "Reference rows": len(reference),
        "Actual rows": len(actual),
        "KS statistic": None,
        "KS p-value": None,
        "PSI": round(psi, 6),
        "Bins used": 4,
        "Drift status": classify_drift(psi)
    }


# --------------------------------------------------
# CREATE SHIFTED TEST DATA
# --------------------------------------------------

def create_shifted_data(test_df):

    shifted = test_df.copy()

    # Increase delivery distance by 4 km.
    shifted["distance_km"] = (
        shifted["distance_km"] + 4
    )

    # Target heavy-rain count: 25% rounded
    target_count = round(0.25 * len(shifted))

    current_count = (
        shifted["weather"] == "heavy_rain"
    ).sum()

    rows_to_change = target_count - current_count

    if rows_to_change < 0:
        raise ValueError(
            "Existing heavy_rain share exceeds 25%."
        )

    # Every non-heavy-rain row is eligible,
    # including rows with missing weather.
    candidates = shifted.index[
        shifted["weather"] != "heavy_rain"
    ]

    selected = pd.Series(candidates).sample(
        n=rows_to_change,
        random_state=42
    )

    shifted.loc[
        selected.to_numpy(),
        "weather"
    ] = "heavy_rain"

    actual_count = (
        shifted["weather"] == "heavy_rain"
    ).sum()

    assert actual_count == target_count

    return shifted


# --------------------------------------------------
# RUN DRIFT ANALYSIS
# --------------------------------------------------

def run_analysis(reference, actual, comparison_name):

    print("\n" + "=" * 65)
    print(comparison_name)
    print("=" * 65)

    results = []

    for feature in NUMERIC_FEATURES:

        result = analyze_numeric(
            reference,
            actual,
            feature
        )

        results.append(result)

    weather_result = analyze_weather(
        reference,
        actual
    )

    results.append(weather_result)

    results_df = pd.DataFrame(results)

    print(results_df.to_string(index=False))

    return results_df


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    reference = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    print("REFERENCE DATA:", reference.shape)
    print("TEST DATA:", test.shape)

    print(
        "\nReference missing weather:",
        reference["weather"].isna().sum()
    )

    print(
        "Test missing weather:",
        test["weather"].isna().sum()
    )

    # Normal comparison
    normal_results = run_analysis(
        reference,
        test,
        "NORMAL TEST DATA DRIFT"
    )

    # Shifted comparison
    shifted = create_shifted_data(test)

    shifted_path = (
        ROOT / "data" / "test_shifted.csv"
    )

    shifted.to_csv(
        shifted_path,
        index=False
    )

    print("\nShifted data saved:", shifted_path)

    print(
        "Shifted heavy_rain count:",
        (shifted["weather"] == "heavy_rain").sum()
    )

    print(
        "Shifted heavy_rain share:",
        round(
            (shifted["weather"] == "heavy_rain").mean(),
            4
        )
    )

    shifted_results = run_analysis(
        reference,
        shifted,
        "SHIFTED TEST DATA DRIFT"
    )

    # Save reports
    normal_results.to_csv(
        REPORT_DIR / "drift_normal.csv",
        index=False
    )

    shifted_results.to_csv(
        REPORT_DIR / "drift_shifted.csv",
        index=False
    )

    print("\nDrift analysis completed.")

    print(
        "Normal report:",
        REPORT_DIR / "drift_normal.csv"
    )

    print(
        "Shifted report:",
        REPORT_DIR / "drift_shifted.csv"
    )


if __name__ == "__main__":
    main()
