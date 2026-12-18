import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

from scipy.spatial.distance import cdist

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_score, recall_score, f1_score

from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error


# ==========================================
# 1. LOAD CUSTOMER DATA
# ==========================================

customers = pd.read_csv("data/customers.csv")

features = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share"
]

X = customers[features]


# ==========================================
# 2. STANDARDISATION
# ==========================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nStandardisation Completed")

print("Original Mean:")
print(X.mean())

print("\nStandardised Mean:")
print(X_scaled.mean(axis=0))

print("\nStandardised Standard Deviation:")
print(X_scaled.std(axis=0))


# ==========================================
# 3. DUNN INDEX FUNCTION
# ==========================================

def calculate_dunn_index(X, labels):

    unique_clusters = np.unique(labels)

    # Maximum intra-cluster distance
    max_intra_distance = 0

    for cluster in unique_clusters:

        cluster_points = X[labels == cluster]

        if len(cluster_points) > 1:

            distances = cdist(
                cluster_points,
                cluster_points,
                metric="euclidean"
            )

            diameter = distances.max()

            max_intra_distance = max(
                max_intra_distance,
                diameter
            )

    # Minimum inter-cluster distance
    min_inter_distance = np.inf

    for i in range(len(unique_clusters)):

        for j in range(i + 1, len(unique_clusters)):

            cluster_1 = X[
                labels == unique_clusters[i]
            ]

            cluster_2 = X[
                labels == unique_clusters[j]
            ]

            distances = cdist(
                cluster_1,
                cluster_2,
                metric="euclidean"
            )

            separation = distances.min()

            min_inter_distance = min(
                min_inter_distance,
                separation
            )

    if max_intra_distance == 0:
        return np.nan

    return min_inter_distance / max_intra_distance


# ==========================================
# 4. K-MEANS FOR K = 2 TO 7
# ==========================================

results = []

for k in range(2, 8):

    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    wcss = kmeans.inertia_

    dunn = calculate_dunn_index(
        X_scaled,
        labels
    )

    results.append({
        "K": k,
        "WCSS": wcss,
        "Dunn_Index": dunn
    })

    print(f"\nK = {k}")
    print("WCSS:", wcss)
    print("Dunn Index:", dunn)


# ==========================================
# 5. FINAL COMPARISON TABLE
# ==========================================

results_df = pd.DataFrame(results)

print("\n========== K-MEANS RESULTS ==========")

print(results_df.to_string(index=False))

results_df.to_csv(
    "reports/partC_kmeans_comparison.csv",
    index=False
)

print("\nK-Means comparison saved successfully.")

# ==========================================
# 6. FINAL CUSTOMER SEGMENTATION (K=3)
# ==========================================

best_k = 3

final_kmeans = KMeans(
    n_clusters=best_k,
    n_init=10,
    random_state=42
)

customers["segment"] = final_kmeans.fit_predict(X_scaled)

print("\n========== SEGMENT PROFILES ==========")

# Calculate segment sizes and original feature means

segment_profiles = customers.groupby("segment").agg(
    customer_count=("customer_id", "count"),
    monthly_orders=("monthly_orders", "mean"),
    avg_order_value_inr=("avg_order_value_inr", "mean"),
    promo_share=("promo_share", "mean"),
    late_night_share=("late_night_share", "mean")
).reset_index()

print(segment_profiles.to_string(index=False))

segment_profiles.to_csv(
    "reports/partC_segment_profiles.csv",
    index=False
)


# ==========================================
# 7. PCA
# ==========================================

from sklearn.decomposition import PCA

pca = PCA()

X_pca = pca.fit_transform(X_scaled)

explained_variance = pca.explained_variance_ratio_

print("\n========== PCA RESULTS ==========")

pca_results = pd.DataFrame({
    "Component": [
        "PC1", "PC2", "PC3", "PC4"
    ],
    "Explained_Variance_Ratio": explained_variance,
    "Cumulative_Variance": np.cumsum(explained_variance)
})

print(pca_results.to_string(
    index=False,
    float_format=lambda x: f"{x:.10f}"
))

print(
    "\nExplained variance sum:",
    f"{explained_variance.sum():.12f}"
)

# Number of components needed for 95% variance

components_95 = np.argmax(
    np.cumsum(explained_variance) >= 0.95
) + 1

print(
    "\nComponents required for 95% variance:",
    components_95
)

pca_results.to_csv(
    "reports/partC_pca_explained_variance.csv",
    index=False
)


# ==========================================
# 8. PCA CLUSTER CENTROIDS
# ==========================================

pca_2d = PCA(n_components=2)

pca_2d.fit(X_scaled)

centroids_2d = pca_2d.transform(
    final_kmeans.cluster_centers_
)

centroid_df = pd.DataFrame({
    "Segment": range(best_k),
    "PC1": centroids_2d[:, 0],
    "PC2": centroids_2d[:, 1]
})

print("\n========== PCA CENTROIDS ==========")

print(centroid_df.to_string(index=False))

centroid_df.to_csv(
    "reports/partC_pca_centroids.csv",
    index=False
)

print("\nSegment profiling and PCA completed successfully.")


# ==========================================
# TASK 3: ANOMALY DETECTION
# ==========================================

print("\n========== ANOMALY DETECTION ==========")

# 1. Load cleaned training and testing orders

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

orders = pd.concat(
    [train, test],
    ignore_index=True
)

print("Combined cleaned orders:", orders.shape)


# 2. Load anomaly ground truth

truth = pd.read_csv("data/anomaly_truth.csv")

true_anomalies = set(truth["order_id"])


# 3. Evaluation function

def evaluate_anomaly_method(method, predicted_ids):

    predicted_ids = set(predicted_ids)

    tp = len(predicted_ids.intersection(true_anomalies))

    precision = (
        tp / len(predicted_ids)
        if len(predicted_ids) > 0 else 0
    )

    recall = (
        tp / len(true_anomalies)
        if len(true_anomalies) > 0 else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    return {
        "Method": method,
        "Flagged_Count": len(predicted_ids),
        "True_Positives": tp,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    }


# ==========================================
# METHOD A: Z-SCORE
# ==========================================

mean_value = orders["order_value_inr"].mean()

std_value = orders["order_value_inr"].std()

z_scores = (
    orders["order_value_inr"] - mean_value
) / std_value

zscore_flags = z_scores.abs() > 3

zscore_ids = orders.loc[
    zscore_flags, "order_id"
]


# ==========================================
# METHOD B: IQR
# ==========================================

Q1 = orders["order_value_inr"].quantile(0.25)

Q3 = orders["order_value_inr"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR

upper_bound = Q3 + 1.5 * IQR

iqr_flags = (
    (orders["order_value_inr"] < lower_bound) |
    (orders["order_value_inr"] > upper_bound)
)

iqr_ids = orders.loc[
    iqr_flags, "order_id"
]


# ==========================================
# METHOD C: ISOLATION FOREST
# ==========================================

anomaly_features = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load"
]

X_anomaly = orders[anomaly_features]

imputer = SimpleImputer(strategy="median")

X_imputed = imputer.fit_transform(X_anomaly)

isolation_forest = IsolationForest(
    contamination=0.01,
    random_state=42
)

isolation_predictions = isolation_forest.fit_predict(
    X_imputed
)

isolation_flags = isolation_predictions == -1

isolation_ids = orders.loc[
    isolation_flags, "order_id"
]


# ==========================================
# EVALUATION
# ==========================================

anomaly_results = []

anomaly_results.append(
    evaluate_anomaly_method(
        "Z-Score",
        zscore_ids
    )
)

anomaly_results.append(
    evaluate_anomaly_method(
        "IQR",
        iqr_ids
    )
)

anomaly_results.append(
    evaluate_anomaly_method(
        "Isolation Forest",
        isolation_ids
    )
)

anomaly_results_df = pd.DataFrame(anomaly_results)

print("\n========== ANOMALY EVALUATION ==========")

print(
    anomaly_results_df.to_string(index=False)
)

anomaly_results_df.to_csv(
    "reports/partC_anomaly_comparison.csv",
    index=False
)

print("\nAnomaly detection evaluation completed.")

# ==========================================
# TASK 4: SENSITIVITY ANALYSIS
# ==========================================

print("\n========== ISOLATION FOREST SENSITIVITY ==========")

contamination_values = [0.005, 0.01, 0.02]

sensitivity_results = []

for contamination in contamination_values:

    model = IsolationForest(
        contamination=contamination,
        random_state=42
    )

    predictions = model.fit_predict(X_imputed)

    flags = predictions == -1

    predicted_ids = orders.loc[
        flags, "order_id"
    ]

    result = evaluate_anomaly_method(
        f"Isolation Forest ({contamination})",
        predicted_ids
    )

    sensitivity_results.append(result)


sensitivity_df = pd.DataFrame(sensitivity_results)

print("\nSensitivity Analysis Results:")

print(sensitivity_df.to_string(index=False))


sensitivity_df.to_csv(
    "reports/partC_isolation_sensitivity.csv",
    index=False
)


# ==========================================
# Z-SCORE SKEWNESS
# ==========================================

skewness = orders["order_value_inr"].skew()

print("\nOrder Value Skewness:", skewness)

print("\nSensitivity analysis completed.")


# ==========================================
# TASK 5: COLLABORATIVE FILTERING
# DATA INSPECTION
# ==========================================

print("\n========== COLLABORATIVE FILTERING ==========")

interactions = pd.read_csv(
    "data/interactions.csv"
)

print("\nDataset Shape:")
print(interactions.shape)

print("\nFirst 10 Records:")
print(interactions.head(10))

print("\nColumn Names:")
print(interactions.columns.tolist())

print("\nData Types:")
print(interactions.dtypes)

print("\nMissing Values:")
print(interactions.isnull().sum())

print("\nUnique Users:")
print(interactions["user_id"].nunique())

print("\nUnique Restaurants:")
print(interactions["restaurant_id"].nunique())

print("\nUnique Ratings:")
print(sorted(interactions["rating"].unique()))

print("\nDuplicate User-Restaurant Pairs:")
print(
    interactions.duplicated(
        subset=["user_id", "restaurant_id"]
    ).sum()
)

# Matrix dimensions

total_users = interactions["user_id"].nunique()

total_restaurants = interactions["restaurant_id"].nunique()

total_possible_ratings = (
    total_users * total_restaurants
)

actual_ratings = len(interactions)

sparsity = (
    1 - actual_ratings / total_possible_ratings
)

print("\nTotal Possible Ratings:", total_possible_ratings)

print("Actual Ratings:", actual_ratings)

print("Matrix Sparsity:", sparsity)

print("Matrix Sparsity (%):", sparsity * 100)

# ==========================================
# TASK 5: ITEM-BASED COLLABORATIVE FILTERING
# ==========================================

print("\n========== ITEM-BASED COLLABORATIVE FILTERING ==========")


# ==========================================
# 1. TRAIN-TEST SPLIT (80/20)
# ==========================================

train_ratings, test_ratings = train_test_split(
    interactions,
    test_size=0.20,
    random_state=42
)

train_ratings = train_ratings.reset_index(drop=True)
test_ratings = test_ratings.reset_index(drop=True)

print("\nTraining Ratings:", len(train_ratings))
print("Testing Ratings:", len(test_ratings))


# ==========================================
# 2. BUILD USER-ITEM MATRIX
# ==========================================

def build_user_item_matrix(ratings):

    matrix = ratings.pivot(
        index="user_id",
        columns="restaurant_id",
        values="rating"
    )

    matrix = matrix.reindex(
        index=sorted(interactions["user_id"].unique()),
        columns=sorted(interactions["restaurant_id"].unique())
    )

    return matrix


# ==========================================
# 3. MEAN-CENTRE USER RATINGS
# ==========================================

def build_item_similarity(ratings):

    matrix = build_user_item_matrix(ratings)

    user_means = ratings.groupby("user_id")["rating"].mean()

    centered = matrix.sub(user_means, axis=0)

    # Unrated entries count as zero
    centered = centered.fillna(0)

    # Item-item cosine similarity
    similarity = pd.DataFrame(
        cosine_similarity(centered.T),
        index=centered.columns,
        columns=centered.columns
    )

    global_mean = ratings["rating"].mean()

    return matrix, user_means, similarity, global_mean


# ==========================================
# 4. FIT USING TRAINING RATINGS ONLY
# ==========================================

(
    train_matrix,
    train_user_means,
    train_similarity,
    train_global_mean
) = build_item_similarity(train_ratings)


# ==========================================
# 5. PREDICTION FUNCTION
# ==========================================

def predict_rating(
    user_id,
    restaurant_id,
    ratings,
    user_means,
    similarity,
    global_mean
):

    # No training ratings for this user
    if user_id not in user_means.index:
        return global_mean

    user_mean = user_means[user_id]

    user_history = ratings[
        ratings["user_id"] == user_id
    ]

    neighbours = []

    for _, row in user_history.iterrows():

        rated_restaurant = row["restaurant_id"]

        sim = similarity.loc[
            restaurant_id,
            rated_restaurant
        ]

        # Only positive similarities
        if sim > 0:

            centered_rating = (
                row["rating"] - user_mean
            )

            neighbours.append((
                rated_restaurant,
                sim,
                centered_rating
            ))

    # Sort by similarity descending,
    # restaurant ID ascending for ties

    neighbours.sort(
        key=lambda x: (-x[1], x[0])
    )

    neighbours = neighbours[:10]

    if len(neighbours) == 0:
        return user_mean

    numerator = sum(
        sim * centered_rating
        for _, sim, centered_rating in neighbours
    )

    denominator = sum(
        abs(sim)
        for _, sim, _ in neighbours
    )

    return user_mean + numerator / denominator


# ==========================================
# 6. GLOBAL-MEAN PREDICTOR
# ==========================================

global_predictions = np.full(
    len(test_ratings),
    train_global_mean
)

actual_ratings = test_ratings["rating"].values

global_rmse = np.sqrt(
    mean_squared_error(
        actual_ratings,
        global_predictions
    )
)


# ==========================================
# 7. ITEM-BASED PREDICTIONS
# ==========================================

item_predictions = []

for _, row in test_ratings.iterrows():

    prediction = predict_rating(
        row["user_id"],
        row["restaurant_id"],
        train_ratings,
        train_user_means,
        train_similarity,
        train_global_mean
    )

    item_predictions.append(prediction)


item_rmse = np.sqrt(
    mean_squared_error(
        actual_ratings,
        item_predictions
    )
)


# ==========================================
# 8. RMSE COMPARISON
# ==========================================

print("\n========== RMSE COMPARISON ==========")

print("Global Mean RMSE:", global_rmse)

print("Item-Based RMSE:", item_rmse)

print(
    "\nBetter Model:",
    "Item-Based Collaborative Filtering"
    if item_rmse < global_rmse
    else "Global Mean"
)


# ==========================================
# 9. REFIT USING ALL RATINGS
# ==========================================

(
    full_matrix,
    full_user_means,
    full_similarity,
    full_global_mean
) = build_item_similarity(interactions)


# ==========================================
# 10. TOP-5 RESTAURANT RECOMMENDATIONS
# ==========================================

print("\n========== TOP-5 RECOMMENDATIONS ==========")

recommendation_results = []

all_restaurants = sorted(
    interactions["restaurant_id"].unique()
)

for user_id in [1, 2, 3]:

    # Restaurants already rated by this user
    rated_restaurants = set(
        interactions.loc[
            interactions["user_id"] == user_id,
            "restaurant_id"
        ]
    )

    candidates = []

    for restaurant_id in all_restaurants:

        if restaurant_id in rated_restaurants:
            continue

        predicted_rating = predict_rating(
            user_id,
            restaurant_id,
            interactions,
            full_user_means,
            full_similarity,
            full_global_mean
        )

        candidates.append((
            restaurant_id,
            predicted_rating
        ))

    # Sort by rounded prediction descending,
    # then restaurant ID ascending

    candidates.sort(
        key=lambda x: (
            -round(x[1], 6),
            x[0]
        )
    )

    top5 = candidates[:5]

    print(f"\nUser {user_id}:")

    for restaurant_id, predicted_rating in top5:

        print(
            f"Restaurant {restaurant_id}: "
            f"{predicted_rating:.6f}"
        )

        recommendation_results.append({
            "user_id": user_id,
            "restaurant_id": restaurant_id,
            "predicted_rating": predicted_rating
        })


# ==========================================
# 11. SAVE RESULTS
# ==========================================

recommendation_df = pd.DataFrame(
    recommendation_results
)

recommendation_df.to_csv(
    "reports/partC_top5_recommendations.csv",
    index=False
)

print("\nCollaborative filtering completed successfully.")
