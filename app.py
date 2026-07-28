import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Real Estate Buyer Segmentation",
    page_icon="🏠",
    layout="wide"
)


# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_data():
    return pd.read_csv(
        "outputs/clustered_data/final_buyer_segments.csv"
    )


data = load_data()


# =========================================================
# TITLE
# =========================================================

st.title("🏠 Real Estate Buyer Segmentation Dashboard")

st.caption(
    "Machine Learning based Buyer Segmentation and "
    "Investment Profiling for Real Estate Market Intelligence"
)


# =========================================================
# SIDEBAR FILTERS
# =========================================================

st.sidebar.title("🔎 Filter Buyers")

country_options = ["All"] + sorted(
    data["country"].unique().tolist()
)

selected_country = st.sidebar.selectbox(
    "Country",
    country_options
)

if selected_country == "All":
    country_data = data
else:
    country_data = data[
        data["country"] == selected_country
    ]


region_options = ["All"] + sorted(
    country_data["region"].unique().tolist()
)

selected_region = st.sidebar.selectbox(
    "Region",
    region_options
)


purpose_options = ["All"] + sorted(
    data["acquisition_purpose"].unique().tolist()
)

selected_purpose = st.sidebar.selectbox(
    "Acquisition Purpose",
    purpose_options
)


client_type_options = ["All"] + sorted(
    data["client_type"].unique().tolist()
)

selected_client_type = st.sidebar.selectbox(
    "Client Type",
    client_type_options
)


# =========================================================
# APPLY FILTERS
# =========================================================

filtered_data = data.copy()

if selected_country != "All":
    filtered_data = filtered_data[
        filtered_data["country"] == selected_country
    ]

if selected_region != "All":
    filtered_data = filtered_data[
        filtered_data["region"] == selected_region
    ]

if selected_purpose != "All":
    filtered_data = filtered_data[
        filtered_data["acquisition_purpose"]
        == selected_purpose
    ]

if selected_client_type != "All":
    filtered_data = filtered_data[
        filtered_data["client_type"]
        == selected_client_type
    ]


# =========================================================
# EMPTY FILTER CHECK
# =========================================================

if filtered_data.empty:
    st.warning(
        "No buyers match the selected filters. "
        "Please change the filters."
    )
    st.stop()


# =========================================================
# KPI CARDS
# =========================================================

st.subheader("📌 Buyer Segmentation Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Buyers",
    f"{len(filtered_data):,}"
)

col2.metric(
    "Average Age",
    f"{filtered_data['age'].mean():.1f}"
)

col3.metric(
    "Average Investment",
    f"{filtered_data['total_investment'].mean():,.0f}"
)

col4.metric(
    "Average Properties",
    f"{filtered_data['property_count'].mean():.2f}"
)

st.divider()


# =========================================================
# MAIN DASHBOARD CHARTS
# =========================================================

left_col, right_col = st.columns(2)


# ---------------------------------------------------------
# BUYER SEGMENT DISTRIBUTION
# ---------------------------------------------------------

with left_col:

    st.subheader("📊 Buyer Segment Distribution")

    segment_counts = (
        filtered_data["buyer_segment"]
        .value_counts()
    )

    fig1, ax1 = plt.subplots(figsize=(6, 4))

    segment_counts.plot(
        kind="bar",
        ax=ax1
    )

    ax1.set_title("Buyer Distribution by Segment")
    ax1.set_xlabel("")
    ax1.set_ylabel("Number of Buyers")

    plt.xticks(rotation=20)
    plt.tight_layout()

    st.pyplot(fig1, width="stretch")

    plt.close(fig1)


# ---------------------------------------------------------
# AVERAGE INVESTMENT BY SEGMENT
# ---------------------------------------------------------

with right_col:

    st.subheader("💰 Average Investment by Segment")

    avg_investment = (
        filtered_data.groupby(
            "buyer_segment"
        )["total_investment"]
        .mean()
        .sort_values(ascending=False)
    )

    fig2, ax2 = plt.subplots(figsize=(6, 4))

    avg_investment.plot(
        kind="bar",
        ax=ax2
    )

    ax2.set_title("Average Total Investment")
    ax2.set_xlabel("")
    ax2.set_ylabel("Average Investment")

    plt.xticks(rotation=20)
    plt.tight_layout()

    st.pyplot(fig2, width="stretch")

    plt.close(fig2)


st.divider()


# =========================================================
# INVESTOR BEHAVIOR SUMMARY
# =========================================================

st.subheader("💼 Investor Behavior Summary")

investment_summary = (
    filtered_data.groupby(
        "buyer_segment"
    )[
        [
            "total_investment",
            "average_property_price",
            "property_count",
            "average_floor_area"
        ]
    ]
    .mean()
    .round(2)
)

investment_summary = investment_summary.rename(
    columns={
        "total_investment": "Avg Total Investment",
        "average_property_price": "Avg Property Price",
        "property_count": "Avg Property Count",
        "average_floor_area": "Avg Floor Area"
    }
)

st.dataframe(
    investment_summary,
    width="stretch"
)


st.divider()


# =========================================================
# GEOGRAPHIC BUYER ANALYSIS
# =========================================================

st.subheader("🌍 Geographic Buyer Analysis")

# Find Top 10 regions by number of buyers
top_regions = (
    filtered_data["region"]
    .value_counts()
    .head(10)
    .index
)

geo_filtered = filtered_data[
    filtered_data["region"].isin(top_regions)
]

geo_data = (
    geo_filtered.groupby(
        ["region", "buyer_segment"]
    )
    .size()
    .unstack(fill_value=0)
)

fig3, ax3 = plt.subplots(figsize=(10, 5))

geo_data.plot(
    kind="bar",
    ax=ax3
)

ax3.set_title("Top 10 Regions by Buyer Segment")
ax3.set_xlabel("Region")
ax3.set_ylabel("Number of Buyers")

plt.xticks(
    rotation=35,
    ha="right"
)

plt.tight_layout()

st.pyplot(
    fig3,
    width="stretch"
)

plt.close(fig3)


# Complete geographic data
with st.expander("View Complete Geographic Data"):

    complete_geo_data = (
        filtered_data.groupby(
            ["region", "buyer_segment"]
        )
        .size()
        .unstack(fill_value=0)
    )

    st.dataframe(
        complete_geo_data,
        width="stretch"
    )

# =========================================================
# SEGMENT INSIGHTS PANEL
# =========================================================

st.subheader("🔍 Segment Insights Panel")

segment_options = sorted(
    filtered_data["buyer_segment"].unique()
)

selected_segment = st.selectbox(
    "Select Buyer Segment",
    segment_options
)

segment_data = filtered_data[
    filtered_data["buyer_segment"] == selected_segment
]


col5, col6, col7, col8 = st.columns(4)

col5.metric(
    "Buyers",
    f"{len(segment_data):,}"
)

col6.metric(
    "Average Investment",
    f"{segment_data['total_investment'].mean():,.0f}"
)

col7.metric(
    "Average Property Price",
    f"{segment_data['average_property_price'].mean():,.0f}"
)

col8.metric(
    "Average Properties",
    f"{segment_data['property_count'].mean():.2f}"
)


# =========================================================
# BUSINESS INSIGHT
# =========================================================

st.write("### 💡 Segment Recommendation")

if selected_segment == "Portfolio Investors":

    st.success(
        "Portfolio Investors own the highest number of "
        "properties and have the highest total investment. "
        "They are suitable for portfolio expansion, "
        "premium investment opportunities, and loyalty programs."
    )

elif selected_segment == "Premium Property Buyers":

    st.info(
        "Premium Property Buyers prefer higher-value and "
        "larger properties. They are suitable for luxury "
        "property campaigns and premium property recommendations."
    )

elif selected_segment == "Standard Buyers":

    st.info(
        "Standard Buyers represent the largest buyer segment "
        "and show comparatively moderate investment behaviour. "
        "They are suitable for mainstream residential campaigns "
        "and personalised property recommendations."
    )


# =========================================================
# SEGMENT STATISTICS
# =========================================================

with st.expander("View Detailed Segment Statistics"):

    statistics = segment_data[
        [
            "age",
            "satisfaction_score",
            "property_count",
            "total_investment",
            "average_property_price",
            "average_floor_area"
        ]
    ].describe().round(2)

    st.dataframe(
        investment_summary,
        width="stretch"
    )


st.divider()


# =========================================================
# SEGMENT STATISTICS
# =========================================================

with st.expander("View Detailed Segment Statistics"):

    statistics = segment_data[
        [
            "age",
            "satisfaction_score",
            "property_count",
            "total_investment",
            "average_property_price",
            "average_floor_area"
        ]
    ].describe().round(2)

    st.dataframe(
        statistics,
        width="stretch"
    )