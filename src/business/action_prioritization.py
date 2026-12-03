
import pandas as pd

# Load customer revenue risk report
df = pd.read_csv("reports/customer_revenue_risk.csv")

# Assign customer risk categories
def assign_priority(probability):

    if probability >= 0.70:
        return "High"

    elif probability >= 0.40:
        return "Medium"

    else:
        return "Low"


df["RiskCategory"] = df["ChurnProbability"].apply(assign_priority)

# Sort customers by expected monthly revenue at risk
df = df.sort_values(
    by="ExpectedMonthlyRevenueAtRisk",
    ascending=False
)

# Assign priority rank
df["PriorityRank"] = range(1, len(df) + 1)

# Save prioritized customer report
df.to_csv(
    "reports/prioritized_customers.csv",
    index=False
)

# Display summary
print("Customer Risk Prioritization Completed!")

print("\nRisk category distribution:")
print(df["RiskCategory"].value_counts())

print("\nTop 10 customers to prioritize:")
print(
    df[
        [
            "CustomerID",
            "ChurnProbability",
            "MonthlyCharges",
            "ExpectedMonthlyRevenueAtRisk",
            "RiskCategory",
            "PriorityRank"
        ]
    ].head(10).to_string(index=False)
)

print("\nPrioritized customer report saved successfully!")
