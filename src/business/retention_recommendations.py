import pandas as pd

# Load prioritized customers
priority_df = pd.read_csv("reports/prioritized_customers.csv")

# Load original customer information
customer_df = pd.read_csv(
    "data/processed/cleaned_customer_churn.csv"
)

print("Priority columns:", priority_df.columns.tolist())
print("Customer columns:", customer_df.columns.tolist())

customer_df = pd.read_csv("data/processed/cleaned_customer_churn.csv")

customer_df = customer_df.rename(
    columns={"customerID": "CustomerID"}
)
# Merge customer information
df = priority_df.merge(
    customer_df,
    on="CustomerID",
    how="left"
)

print("Merged data shape:", df.shape)
print("Missing customer IDs:", df["CustomerID"].isna().sum())


# Generate retention recommendations
def recommend_action(row):

    actions = []

    if row["Contract"] == "Month-to-month":
        actions.append("Offer a suitable long-term contract")

    if row["OnlineSecurity"] == "No":
        actions.append("Offer online security consultation")

    if row["TechSupport"] == "No":
        actions.append("Offer technical support review")

    if row["PaymentMethod"] == "Electronic check":
        actions.append("Offer automatic payment setup assistance")

    if row["tenure"] <= 12:
        actions.append("Provide an onboarding check-in")

    if len(actions) == 0:
        actions.append("Conduct a general customer satisfaction check")

    return "; ".join(actions)


# Apply recommendations
df["RecommendedActions"] = df.apply(
    recommend_action,
    axis=1
)

# Save final recommendation report
df.to_csv(
    "reports/retention_recommendations.csv",
    index=False
)

# Display high-risk customers
high_risk = df[df["RiskCategory"] == "High"]

print("Retention recommendations generated!")

print("\nTotal customers:", len(df))
print("High-risk customers:", len(high_risk))

print("\nSample high-risk recommendations:")

print(
    high_risk[
        [
            "CustomerID",
            "ChurnProbability",
            "ExpectedMonthlyRevenueAtRisk",
            "RecommendedActions"
        ]
    ].head(10).to_string(index=False)
)

print("\nRecommendation report saved successfully!")
