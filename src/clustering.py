import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# =========================================================
# LOAD PROCESSED BUYER DATASET
# =========================================================

data = pd.read_csv("data/processed/buyer_data.csv")


# =========================================================
# SELECT NUMERICAL FEATURES FOR CLUSTERING
# =========================================================

features = data[
    [
        "satisfaction_score",
        "age",
        "property_count",
        "total_investment",
        "average_property_price",
        "average_floor_area"
    ]
].copy()

print("=" * 60)
print("FINAL FEATURES SELECTED FOR CLUSTERING")
print("=" * 60)

print("Feature Shape:", features.shape)
print("\nSelected Features:")
print(features.columns.tolist())


# =========================================================
# FEATURE SCALING
# =========================================================

scaler = StandardScaler()

scaled_data = scaler.fit_transform(features)

print("\nScaled Data Shape:", scaled_data.shape)
print("\nFeature scaling completed successfully!")


# =========================================================
# FIND OPTIMAL NUMBER OF CLUSTERS
# =========================================================

inertia_values = []
silhouette_scores = []

k_values = range(2, 11)

print("\n" + "=" * 60)
print("CLUSTER EVALUATION")
print("=" * 60)

for k in k_values:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(scaled_data)

    inertia_values.append(kmeans.inertia_)

    score = silhouette_score(
        scaled_data,
        labels
    )

    silhouette_scores.append(score)

    print(
        f"K = {k} | "
        f"Silhouette Score = {score:.4f}"
    )


# =========================================================
# SAVE ELBOW METHOD PLOT
# =========================================================

plt.figure()

plt.plot(
    list(k_values),
    inertia_values,
    marker="o"
)

plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")

plt.tight_layout()

plt.savefig(
    "outputs/plots/elbow_method.png"
)

plt.close()


# =========================================================
# SAVE SILHOUETTE SCORE PLOT
# =========================================================

plt.figure()

plt.plot(
    list(k_values),
    silhouette_scores,
    marker="o"
)

plt.title("Silhouette Score for Different K")
plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score")

plt.tight_layout()

plt.savefig(
    "outputs/plots/silhouette_scores.png"
)

plt.close()

print("\nCluster evaluation completed successfully!")


# =========================================================
# TEMPORARY FINAL K-MEANS MODEL
# =========================================================

# We will update this after checking the new silhouette scores.
optimal_k = 3

final_kmeans = KMeans(
    n_clusters=optimal_k,
    random_state=42,
    n_init=10
)

cluster_labels = final_kmeans.fit_predict(
    scaled_data
)

data["cluster"] = cluster_labels


# =========================================================
# FINAL K-MEANS RESULTS
# =========================================================

print("\n" + "=" * 60)
print("FINAL K-MEANS CLUSTERING")
print("=" * 60)

print("\nCluster Distribution:")
print(
    data["cluster"]
    .value_counts()
    .sort_index()
)

final_score = silhouette_score(
    scaled_data,
    cluster_labels
)

print("\nFinal Silhouette Score:")
print(round(final_score, 4))


# =========================================================
# SAVE CLUSTERED DATASET
# =========================================================

data.to_csv(
    "outputs/clustered_data/buyer_clusters.csv",
    index=False
)

print(
    "\nClustered dataset saved successfully!"
)


# =========================================================
# CLUSTER COMPOSITION CHECK
# =========================================================

print("\n" + "=" * 60)
print("CLUSTER COMPOSITION CHECK")
print("=" * 60)


print("\nCluster vs Client Type:")

print(
    pd.crosstab(
        data["cluster"],
        data["client_type"]
    )
)


print("\nCluster vs Acquisition Purpose:")

print(
    pd.crosstab(
        data["cluster"],
        data["acquisition_purpose"]
    )
)


print("\nCluster vs Loan Applied:")

print(
    pd.crosstab(
        data["cluster"],
        data["loan_applied"]
    )
)


# =========================================================
# NUMERICAL CLUSTER PROFILE
# =========================================================

print("\n" + "=" * 60)
print("NUMERICAL CLUSTER PROFILE")
print("=" * 60)

cluster_profile = data.groupby(
    "cluster"
)[
    [
        "age",
        "satisfaction_score",
        "property_count",
        "total_investment",
        "average_property_price",
        "average_floor_area"
    ]
].mean()

print(cluster_profile)



from sklearn.cluster import AgglomerativeClustering

# =========================================================
# HIERARCHICAL CLUSTERING
# =========================================================

hierarchical_model = AgglomerativeClustering(
    n_clusters=3,
    linkage="ward"
)

hierarchical_labels = hierarchical_model.fit_predict(
    scaled_data
)

data["hierarchical_cluster"] = hierarchical_labels

hierarchical_score = silhouette_score(
    scaled_data,
    hierarchical_labels
)

print("\n" + "=" * 60)
print("HIERARCHICAL CLUSTERING")
print("=" * 60)

print("\nHierarchical Cluster Distribution:")
print(
    data["hierarchical_cluster"]
    .value_counts()
    .sort_index()
)

print("\nHierarchical Silhouette Score:")
print(round(hierarchical_score, 4))


# =========================================================
# COMPARE K-MEANS VS HIERARCHICAL
# =========================================================

print("\nK-Means vs Hierarchical Clustering:")

print(
    pd.crosstab(
        data["cluster"],
        data["hierarchical_cluster"]
    )
)


# Save comparison dataset
data.to_csv(
    "outputs/clustered_data/clustering_comparison.csv",
    index=False
)

print(
    "\nHierarchical clustering completed successfully!"
)