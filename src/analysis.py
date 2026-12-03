import pandas as pd
import numpy as np

def run_analysis():

    # Load the imputed training dataset
    train_df = pd.read_csv("data/train_imputed.csv")

    # Load restaurant dataset
    restaurants_df = pd.read_csv("data/restaurants.csv")

    # Load customer dataset
    customers_df = pd.read_csv("data/customers.csv")

    print("Training data:", train_df.shape)
    print("Restaurants data:", restaurants_df.shape)
    print("Customers data:", customers_df.shape)

    # Merge training data with restaurants
    merged_df = train_df.merge(
        restaurants_df,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant"
    )

    # Check merge results
    print("\nRestaurant merge results:")
    print(merged_df["_merge_restaurant"].value_counts())

    # Check for unmatched restaurants
    assert (merged_df["_merge_restaurant"] != "left_only").all()

    print("All training orders matched with restaurants!")
    print("Merged dataset shape:", merged_df.shape)

    # Remove city from customers to avoid duplicate city columns
    customers_for_merge = customers_df.drop(columns=["city"])

    # Merge with customers
    merged_df = merged_df.merge(
        customers_for_merge,
        on="customer_id",
        how="left",
        indicator="_merge_customer"
    )

    # Check customer merge results
    print("\nCustomer merge results:")
    print(merged_df["_merge_customer"].value_counts())

    # Verify that every customer matched
    assert (merged_df["_merge_customer"] != "left_only").all()

    print("All training orders matched with customers!")
    print("Final merged dataset shape:", merged_df.shape)

    # Group data by city and weather
    pandas_stats = merged_df.groupby(
        ["city", "weather"]
    ).agg(
        mean_delivery_time=("delivery_time_min", "mean"),
        order_count=("order_id", "count"),
        cancellation_rate=("cancelled", "mean")
    ).reset_index()

    # Convert cancellation rate into percentage
    pandas_stats["cancellation_rate"] = (
        pandas_stats["cancellation_rate"] * 100
    )

    print("\nPandas Statistics: City and Weather")
    print(pandas_stats)

    # Calculate percentage of deliveries taking more than 60 minutes
    slow_delivery = merged_df[
        merged_df["delivery_time_min"] > 60
    ]

    city_slow_delivery = (
        slow_delivery.groupby("city").size()
        / merged_df.groupby("city").size()
        * 100
    )

    print("\nPercentage of deliveries above 60 minutes by city:")
    print(city_slow_delivery)

    # Convert columns into NumPy arrays
    delivery = merged_df["delivery_time_min"].to_numpy()
    cities = merged_df["city"].to_numpy()
    weather = merged_df["weather"].to_numpy()

    print("\nNumPy arrays created successfully!")
    print("Delivery array shape:", delivery.shape)
    print("Cities array shape:", cities.shape)
    print("Weather array shape:", weather.shape)

    # Get unique city names
    unique_cities = np.unique(cities)

    # Calculate percentage of slow deliveries using NumPy
    numpy_percentages = {}

    for city in unique_cities:

        # Select orders belonging to this city
        city_mask = cities == city

        # Select deliveries above 60 minutes
        slow_mask = delivery > 60

        # Count slow deliveries in this city
        slow_count = np.sum(city_mask & slow_mask)

        # Count all deliveries in this city
        total_count = np.sum(city_mask)

        # Calculate percentage
        percentage = (slow_count / total_count) * 100

        numpy_percentages[city] = percentage

    print("\nNumPy: Percentage above 60 minutes by city")
    print(numpy_percentages)

    # Compare NumPy results with Pandas results
    for city in unique_cities:
        pandas_value = city_slow_delivery.loc[city]
        numpy_value = numpy_percentages[city]

        assert np.isclose(
            pandas_value,
            numpy_value,
            atol=1e-6
        )

    print("\nSUCCESS: Pandas and NumPy percentages match!")

    # Define city and weather categories
    unique_cities = np.array([
        "Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"
    ])

    unique_weather = np.array([
        "clear", "rain", "heavy_rain"
    ])

    # Create an empty 5 x 3 matrix
    numpy_matrix = np.zeros((5, 3))

    # Calculate mean delivery time for each combination
    for i, city in enumerate(unique_cities):
        for j, condition in enumerate(unique_weather):

            mask = (cities == city) & (weather == condition)

            numpy_matrix[i, j] = np.mean(delivery[mask])

    print("\nNumPy Mean Delivery Time Matrix:")
    print(numpy_matrix)

    print("\nMatrix shape:", numpy_matrix.shape)

    # Create Pandas matrix for comparison
    pandas_matrix = (
        merged_df.pivot_table(
            index="city",
            columns="weather",
            values="delivery_time_min",
            aggfunc="mean"
        )
        .reindex(
            index=unique_cities,
            columns=unique_weather
        )
        .to_numpy()
    )

    # Compare Pandas and NumPy matrices
    assert np.allclose(
        numpy_matrix,
        pandas_matrix,
        atol=1e-6
    )

    print("\nPandas Mean Delivery Time Matrix:")
    print(pandas_matrix)

    print("\nSUCCESS: Pandas and NumPy matrices match!")

    # TASK 7: EXPLORATORY DATA ANALYSIS

    # Calculate skewness before log transformation
    delivery_skew_before = merged_df["delivery_time_min"].skew()
    order_value_skew_before = merged_df["order_value_inr"].skew()

    # Apply log transformation
    delivery_log = np.log1p(merged_df["delivery_time_min"])
    order_value_log = np.log1p(merged_df["order_value_inr"])

    # Calculate skewness after log transformation
    delivery_skew_after = delivery_log.skew()
    order_value_skew_after = order_value_log.skew()

    # Display results
    print("\nSKEWNESS ANALYSIS")

    print("Delivery time skewness before:", delivery_skew_before)
    print("Delivery time skewness after:", delivery_skew_after)

    print("Order value skewness before:", order_value_skew_before)
    print("Order value skewness after:", order_value_skew_after)

    # Find top 3 features correlated with delivery time

    numeric_df = merged_df.select_dtypes(include=np.number)

    correlation = numeric_df.corr()["delivery_time_min"]

    correlation = correlation.drop("delivery_time_min")

    top_3_correlations = correlation.abs().sort_values(
        ascending=False
    ).head(3)

    print("\nTOP 3 FEATURES CORRELATED WITH DELIVERY TIME")
    print(top_3_correlations)


    # DATA QUALITY ANALYSIS

    raw_df = pd.read_csv(
        "data/orders.csv",
        keep_default_na=False,
        na_values=[""]
    )

    print("\nDATA QUALITY CHECKS")

    # Accuracy
    print("Rows with zero items:", (raw_df["items"] == 0).sum())
    print("Rows with negative distance:",
        (pd.to_numeric(raw_df["distance_km"], errors="coerce") < 0).sum())

    # Completeness
    print("Missing distance:", raw_df["distance_km"].isna().sum())
    print("Missing preparation time:", raw_df["prep_time_min"].isna().sum())
    print("Missing rider load:", raw_df["rider_load"].isna().sum())
    print("Weather text NA:", (raw_df["weather"] == "NA").sum())

    # Consistency
    print("Bangalore spellings:", (raw_df["city"].str.strip().str.lower() == "bangalore").sum())

    # Timeliness
    print("Total raw rows:", len(raw_df))


    # Additional consistency checks

    print("\nADDITIONAL CONSISTENCY CHECKS")

    # Count the two date formats
    year_first = raw_df["order_ts"].str.match(
        r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$"
    )

    day_first = raw_df["order_ts"].str.match(
        r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$"
    )

    print("Year-first date format:", year_first.sum())
    print("Day-first date format:", day_first.sum())

    # Count order values stored with INR text
    text_order_values = raw_df["order_value_inr"].str.contains(
        "INR", case=False, na=False
    )

    print("Order values stored as INR text:", text_order_values.sum())

    # Check timestamps outside the required date range
    parsed_dates = pd.to_datetime(
        raw_df["order_ts"],
        format="mixed",
        dayfirst=True,
        errors="coerce"
    )

    outside_dates = (
        (parsed_dates < "2026-01-01 00:00") |
        (parsed_dates > "2026-04-30 23:59")
    )

    print("Timestamps outside required range:", outside_dates.sum())

    # HYPOTHESIS TEST 1: NORMALITY CHECK

    from scipy.stats import shapiro

    # Load imputed training dataset
    train_df = pd.read_csv("data/train_imputed.csv")

    # Select delivery times for clear and rain weather
    clear_data = train_df[
        train_df["weather"] == "clear"
    ]["delivery_time_min"].sample(n=500, random_state=42)

    rain_data = train_df[
        train_df["weather"] == "rain"
    ]["delivery_time_min"].sample(n=500, random_state=42)

    # Shapiro-Wilk normality test
    clear_stat, clear_p = shapiro(clear_data)
    rain_stat, rain_p = shapiro(rain_data)

    print("\nSHAPIRO-WILK NORMALITY TEST")

    print("Clear weather:")
    print("Test statistic:", clear_stat)
    print("P-value:", clear_p)

    print("\nRain weather:")
    print("Test statistic:", rain_stat)
    print("P-value:", rain_p)

    # Interpret normality
    alpha = 0.05

    print("\nNORMALITY DECISION")

    if clear_p > alpha:
        print("Clear weather: Normally distributed")
    else:
        print("Clear weather: Not normally distributed")

    if rain_p > alpha:
        print("Rain weather: Normally distributed")
    else:
        print("Rain weather: Not normally distributed")

        # MANN-WHITNEY U TEST

    from scipy.stats import mannwhitneyu

    u_stat, p_value = mannwhitneyu(
        clear_data,
        rain_data,
        alternative="two-sided"
    )

    print("\nMANN-WHITNEY U TEST")

    print("U statistic:", u_stat)
    print("P-value:", p_value)

    if p_value < 0.05:
        print("Decision: Reject H0")
        print("Delivery times differ significantly between clear and rain weather.")
    else:
        print("Decision: Fail to reject H0")
        print("No significant difference in delivery times was detected.")




    # HYPOTHESIS TEST 2: DELIVERY TIME ACROSS FIVE CITIES

    from scipy.stats import kruskal

    train_df = pd.read_csv("data/train_imputed.csv")

    # Separate delivery times for each city
    bengaluru = train_df.loc[
        train_df["city"] == "Bengaluru", "delivery_time_min"
    ]

    delhi = train_df.loc[
        train_df["city"] == "Delhi", "delivery_time_min"
    ]

    hyderabad = train_df.loc[
        train_df["city"] == "Hyderabad", "delivery_time_min"
    ]

    mumbai = train_df.loc[
        train_df["city"] == "Mumbai", "delivery_time_min"
    ]

    pune = train_df.loc[
        train_df["city"] == "Pune", "delivery_time_min"
    ]

    # Kruskal-Wallis test
    h_stat, p_value = kruskal(
        bengaluru,
        delhi,
        hyderabad,
        mumbai,
        pune
    )

    print("\nKRUSKAL-WALLIS TEST: FIVE CITIES")

    print("H statistic:", h_stat)
    print("P-value:", p_value)
    print("Significance level: 0.05")

    if p_value < 0.05:
        print("Decision: Reject H0")
        print("Delivery-time distributions differ significantly across cities.")
    else:
        print("Decision: Fail to reject H0")
        print("No statistically significant difference was detected across cities.")


    # HYPOTHESIS TEST 3: PAYMENT MODE AND CANCELLATION

    from scipy.stats import chi2_contingency

    train_df = pd.read_csv("data/train_imputed.csv")

    # Create observed frequency table
    observed_table = pd.crosstab(
        train_df["payment_mode"],
        train_df["cancelled"]
    )

    print("\nOBSERVED FREQUENCY TABLE")
    print(observed_table)

    # Perform Chi-square test
    chi2_stat, p_value, degrees_freedom, expected_table = chi2_contingency(
        observed_table
    )

    # Display expected frequency table
    expected_df = pd.DataFrame(
        expected_table,
        index=observed_table.index,
        columns=observed_table.columns
    )

    print("\nEXPECTED FREQUENCY TABLE")
    print(expected_df.round(2))

    print("\nCHI-SQUARE TEST RESULTS")
    print("Chi-square statistic:", chi2_stat)
    print("Degrees of freedom:", degrees_freedom)
    print("P-value:", p_value)
    print("Significance level: 0.05")

    if p_value < 0.05:
        print("Decision: Reject H0")
        print("Payment mode and cancellation are significantly associated.")
    else:
        print("Decision: Fail to reject H0")
        print("No significant association was detected.")

    print(
        "\nNote: A significant association does not prove that payment "
        "mode causes order cancellation."
    )



    # HYPOTHESIS TEST 4: 95% CONFIDENCE INTERVAL

    
    

    train_df = pd.read_csv("data/train_imputed.csv")

    # Calculate sample statistics
    delivery_time = train_df["delivery_time_min"]

    mean_value = delivery_time.mean()
    std_value = delivery_time.std()
    n = len(delivery_time)

    # Calculate margin of error
    margin_error = 1.96 * (std_value / np.sqrt(n))

    # Calculate confidence interval
    lower_limit = mean_value - margin_error
    upper_limit = mean_value + margin_error

    print("\n95% CONFIDENCE INTERVAL")

    print("Sample size:", n)
    print("Mean delivery time:", mean_value)
    print("Standard deviation:", std_value)
    print("Margin of error:", margin_error)

    print("Lower limit:", lower_limit)
    print("Upper limit:", upper_limit)

    print(
        f"95% Confidence Interval: "
        f"({lower_limit:.2f}, {upper_limit:.2f}) minutes"
    )


    # FINAL CONSISTENCY CHECKS

    # Compare Pandas and NumPy city percentages
    max_percentage_difference = max(
        abs(city_slow_delivery.loc[city] - numpy_percentages[city])
        for city in city_slow_delivery.index
    )

    print("\nFINAL CONSISTENCY CHECKS")
    print("Maximum percentage difference:", max_percentage_difference)

    # Compare Pandas and NumPy 5 x 3 matrices
    max_matrix_difference = np.max(
        np.abs(numpy_matrix - pandas_matrix)
    )

    print("Maximum matrix difference:", max_matrix_difference)

    # Verify both results
    assert max_percentage_difference < 1e-6
    assert max_matrix_difference < 1e-6

    print("SUCCESS: Both consistency checks passed!")
if __name__ == "__main__":
    run_analysis()