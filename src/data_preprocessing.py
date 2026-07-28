import pandas as pd

# ==========================
# Load datasets
# ==========================

clients = pd.read_csv("data/raw/clients.csv")
properties = pd.read_csv("data/raw/properties.csv")


# ==========================
# Clean Clients Dataset
# ==========================

clients["date_of_birth"] = pd.to_datetime(
    clients["date_of_birth"],
    format="mixed",
    errors="coerce"
)

# Remove duplicate rows
clients = clients.drop_duplicates()

# Standardize categorical text columns
client_text_columns = [
    "client_type",
    "gender",
    "country",
    "region",
    "acquisition_purpose",
    "loan_applied",
    "referral_channel"
]

for col in client_text_columns:
    clients[col] = clients[col].astype(str).str.strip().str.title()


# ==========================
# Clean Properties Dataset
# ==========================

# Convert transaction date to datetime
properties["transaction_date"] = pd.to_datetime(
    properties["transaction_date"],
    errors="coerce"
)

# Convert sale price to numeric
properties["sale_price"] = (
    properties["sale_price"]
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
    .astype(float)
)

# Remove rows that do not have a client reference
properties = properties.dropna(subset=["client_ref"])

# Remove duplicate rows
properties = properties.drop_duplicates()


# ==========================
# Check cleaned datasets
# ==========================

print("=" * 60)
print("CLEANED CLIENTS DATASET")
print("=" * 60)

print("Shape:", clients.shape)

print("\nMissing Values:")
print(clients.isnull().sum())

print("\nData Types:")
print(clients.dtypes)


print("\n" + "=" * 60)
print("CLEANED PROPERTIES DATASET")
print("=" * 60)

print("Shape:", properties.shape)

print("\nMissing Values:")
print(properties.isnull().sum())

print("\nData Types:")
print(properties.dtypes)


# ==========================
# Feature Engineering - Age
# ==========================

reference_date = pd.Timestamp("2026-01-01")

clients["age"] = (
    reference_date.year
    - clients["date_of_birth"].dt.year
)

print("\nAge Summary:")
print(clients["age"].describe())


# ==========================
# Merge Clients + Properties
# ==========================

merged_data = properties.merge(
    clients,
    left_on="client_ref",
    right_on="client_id",
    how="inner"
)

print("\n" + "=" * 60)
print("MERGED DATASET")
print("=" * 60)

print("Shape:", merged_data.shape)

print("\nFirst 5 Rows:")
print(merged_data.head())

print("\nMissing Values:")
print(merged_data.isnull().sum())



# ==========================
# Buyer-Level Aggregation
# ==========================

property_summary = properties.groupby("client_ref").agg(
    property_count=("listing_id", "count"),
    total_investment=("sale_price", "sum"),
    average_property_price=("sale_price", "mean"),
    average_floor_area=("floor_area_sqft", "mean")
).reset_index()

print("\n" + "=" * 60)
print("PROPERTY SUMMARY PER BUYER")
print("=" * 60)

print(property_summary.head())
print("\nShape:", property_summary.shape)


# ==========================
# Merge Buyer Summary with Clients
# ==========================

buyer_data = clients.merge(
    property_summary,
    left_on="client_id",
    right_on="client_ref",
    how="left"
)

# Buyers without property transactions get 0
buyer_data["property_count"] = buyer_data["property_count"].fillna(0)
buyer_data["total_investment"] = buyer_data["total_investment"].fillna(0)
buyer_data["average_property_price"] = buyer_data["average_property_price"].fillna(0)
buyer_data["average_floor_area"] = buyer_data["average_floor_area"].fillna(0)

# Remove duplicate reference column
buyer_data = buyer_data.drop(columns=["client_ref"])


# ==========================
# Save Processed Dataset
# ==========================

buyer_data.to_csv(
    "data/processed/buyer_data.csv",
    index=False
)

print("\n" + "=" * 60)
print("FINAL BUYER DATASET")
print("=" * 60)

print("Shape:", buyer_data.shape)

print("\nFirst 5 Rows:")
print(buyer_data.head())

print("\nMissing Values:")
print(buyer_data.isnull().sum())

print("\nProcessed dataset saved successfully!")