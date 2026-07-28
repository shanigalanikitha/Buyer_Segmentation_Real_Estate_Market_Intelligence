import pandas as pd
import matplotlib.pyplot as plt

# Load processed buyer-level dataset
data = pd.read_csv("data/processed/buyer_data.csv")

print("=" * 60)
print("BUYER DATASET")
print("=" * 60)

print("Shape:", data.shape)

print("\nColumns:")
print(data.columns.tolist())

print("\nBasic Statistics:")
print(data.describe())


# ==========================
# 1. Client Type Distribution
# ==========================

data["client_type"].value_counts().plot(kind="bar")
plt.title("Client Type Distribution")
plt.xlabel("Client Type")
plt.ylabel("Number of Buyers")
plt.tight_layout()
plt.savefig("outputs/plots/client_type_distribution.png")
plt.close()


# ==========================
# 2. Acquisition Purpose
# ==========================

data["acquisition_purpose"].value_counts().plot(kind="bar")
plt.title("Acquisition Purpose Distribution")
plt.xlabel("Acquisition Purpose")
plt.ylabel("Number of Buyers")
plt.tight_layout()
plt.savefig("outputs/plots/acquisition_purpose_distribution.png")
plt.close()


# ==========================
# 3. Loan Applied Distribution
# ==========================

data["loan_applied"].value_counts().plot(kind="bar")
plt.title("Loan Applied Distribution")
plt.xlabel("Loan Applied")
plt.ylabel("Number of Buyers")
plt.tight_layout()
plt.savefig("outputs/plots/loan_distribution.png")
plt.close()


# ==========================
# 4. Age Distribution
# ==========================

plt.hist(data["age"], bins=10)
plt.title("Buyer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Buyers")
plt.tight_layout()
plt.savefig("outputs/plots/age_distribution.png")
plt.close()


# ==========================
# 5. Total Investment Distribution
# ==========================

plt.hist(data["total_investment"], bins=20)
plt.title("Total Investment Distribution")
plt.xlabel("Total Investment")
plt.ylabel("Number of Buyers")
plt.tight_layout()
plt.savefig("outputs/plots/total_investment_distribution.png")
plt.close()

print("\nEDA plots saved successfully!")




# ==========================
# 6. Region Distribution
# ==========================

data["region"].value_counts().plot(kind="bar")
plt.title("Buyer Distribution by Region")
plt.xlabel("Region")
plt.ylabel("Number of Buyers")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/plots/region_distribution.png")
plt.close()


# ==========================
# 7. Country Distribution
# ==========================

data["country"].value_counts().plot(kind="bar")
plt.title("Buyer Distribution by Country")
plt.xlabel("Country")
plt.ylabel("Number of Buyers")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/plots/country_distribution.png")
plt.close()


# ==========================
# 8. Satisfaction Score
# ==========================

data["satisfaction_score"].value_counts().sort_index().plot(kind="bar")
plt.title("Customer Satisfaction Distribution")
plt.xlabel("Satisfaction Score")
plt.ylabel("Number of Buyers")
plt.tight_layout()
plt.savefig("outputs/plots/satisfaction_distribution.png")
plt.close()


# ==========================
# 9. Property Count Distribution
# ==========================

data["property_count"].value_counts().sort_index().plot(kind="bar")
plt.title("Number of Properties per Buyer")
plt.xlabel("Property Count")
plt.ylabel("Number of Buyers")
plt.tight_layout()
plt.savefig("outputs/plots/property_count_distribution.png")
plt.close()


# ==========================
# 10. Investment by Acquisition Purpose
# ==========================

investment_by_purpose = data.groupby(
    "acquisition_purpose"
)["total_investment"].mean()

investment_by_purpose.plot(kind="bar")
plt.title("Average Investment by Acquisition Purpose")
plt.xlabel("Acquisition Purpose")
plt.ylabel("Average Total Investment")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("outputs/plots/investment_by_purpose.png")
plt.close()


print("Additional business EDA plots saved successfully!")