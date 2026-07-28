import pandas as pd

# Load clustered buyer dataset
data = pd.read_csv(
    "outputs/clustered_data/buyer_clusters.csv"
)

print("=" * 60)
print("CLUSTER INTERPRETATION")
print("=" * 60)


# =========================================================
# Cluster Size
# =========================================================

print("\nCluster Sizes:")
print(
    data["cluster"]
    .value_counts()
    .sort_index()
)


# =========================================================
# Numerical Profile
# =========================================================

numerical_profile = data.groupby("cluster")[
    [
        "age",
        "satisfaction_score",
        "property_count",
        "total_investment",
        "average_property_price",
        "average_floor_area"
    ]
].mean().round(2)

print("\nNumerical Cluster Profile:")
print(numerical_profile)


# =========================================================
# Acquisition Purpose
# =========================================================

print("\nAcquisition Purpose by Cluster:")

print(
    pd.crosstab(
        data["cluster"],
        data["acquisition_purpose"],
        normalize="index"
    ).round(3) * 100
)


# =========================================================
# Loan Behaviour
# =========================================================

print("\nLoan Behaviour by Cluster:")

print(
    pd.crosstab(
        data["cluster"],
        data["loan_applied"],
        normalize="index"
    ).round(3) * 100
)


# =========================================================
# Client Type
# =========================================================

print("\nClient Type by Cluster:")

print(
    pd.crosstab(
        data["cluster"],
        data["client_type"],
        normalize="index"
    ).round(3) * 100
)


# =========================================================
# Gender Distribution
# =========================================================

print("\nGender Distribution by Cluster:")

print(
    pd.crosstab(
        data["cluster"],
        data["gender"],
        normalize="index"
    ).round(3) * 100
)


# =========================================================
# Most Common Country and Region
# =========================================================

print("\nMost Common Country by Cluster:")

print(
    data.groupby("cluster")["country"]
    .agg(lambda x: x.mode().iloc[0])
)


print("\nMost Common Region by Cluster:")

print(
    data.groupby("cluster")["region"]
    .agg(lambda x: x.mode().iloc[0])
)


# =========================================================
# Assign Business Segment Names
# =========================================================

segment_names = {
    0: "Portfolio Investors",
    1: "Standard Buyers",
    2: "Premium Property Buyers"
}

data["buyer_segment"] = data["cluster"].map(
    segment_names
)


# =========================================================
# Save Final Segmented Dataset
# =========================================================

data.to_csv(
    "outputs/clustered_data/final_buyer_segments.csv",
    index=False
)

print("\nSegment Distribution:")

print(
    data["buyer_segment"]
    .value_counts()
)


print(
    "\nFinal buyer segmentation dataset saved successfully!"
)