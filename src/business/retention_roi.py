import pandas as pd

# Load the customer retention report
df = pd.read_csv("reports/retention_recommendations.csv")

print("Total customers:", len(df))
print(df.head())


# Business assumptions for the retention campaign
campaign_cost = 10
retention_success_rate = 0.30

# Calculate expected benefit
df["ExpectedRetentionBenefit"] = (
    df["ExpectedAnnualRevenueAtRisk"] * retention_success_rate
)

# Calculate campaign cost
df["CampaignCost"] = campaign_cost

# Calculate estimated profit
df["EstimatedProfit"] = (
    df["ExpectedRetentionBenefit"] - df["CampaignCost"]
)

# Calculate ROI percentage
df["ROI"] = (
    (df["EstimatedProfit"] / df["CampaignCost"]) * 100
)


total_campaign_cost = df["CampaignCost"].sum()
total_expected_benefit = df["ExpectedRetentionBenefit"].sum()
total_estimated_profit = total_expected_benefit - total_campaign_cost

overall_roi = (
    total_estimated_profit / total_campaign_cost
) * 100

print("\nRetention Campaign ROI Analysis")
print("--------------------------------")
print("Total campaign cost:", round(total_campaign_cost, 2))
print("Expected retention benefit:", round(total_expected_benefit, 2))
print("Estimated profit:", round(total_estimated_profit, 2))
print("Overall ROI:", round(overall_roi, 2), "%")


df.to_csv("reports/retention_roi_analysis.csv", index=False)

print("\nROI report saved successfully!")
