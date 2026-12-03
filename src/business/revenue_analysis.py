
import pandas as pd
import joblib

# Load cleaned customer data
df = pd.read_csv("data/processed/cleaned_customer_churn.csv")

# Load test data
X_test = joblib.load("data/processed/X_test.pkl")

# Load selected model
model = joblib.load("models/logistic_regression.pkl")

# Get churn probabilities
churn_probabilities = model.predict_proba(X_test)[:, 1]

# Create customer-level report
customer_report = pd.DataFrame()

customer_report["CustomerID"] = df.loc[X_test.index, "customerID"].values
customer_report["MonthlyCharges"] = X_test["MonthlyCharges"].values
customer_report["ChurnProbability"] = churn_probabilities

# Apply selected threshold
customer_report["PredictedChurn"] = (
    customer_report["ChurnProbability"] >= 0.40
).astype(int)

# Calculate expected revenue exposure
customer_report["ExpectedMonthlyRevenueAtRisk"] = (
    customer_report["ChurnProbability"]
    * customer_report["MonthlyCharges"]
)

customer_report["ExpectedAnnualRevenueAtRisk"] = (
    customer_report["ExpectedMonthlyRevenueAtRisk"] * 12
)

# Sort customers by expected monthly revenue exposure
customer_report = customer_report.sort_values(
    by="ExpectedMonthlyRevenueAtRisk",
    ascending=False
)

# Calculate total expected exposure
total_monthly_risk = customer_report[
    "ExpectedMonthlyRevenueAtRisk"
].sum()

total_annual_risk = total_monthly_risk * 12

print("Total customers analysed:", len(customer_report))
print("Expected monthly revenue at risk:", round(total_monthly_risk, 2))
print("Expected annual revenue at risk:", round(total_annual_risk, 2))

# Save customer report
customer_report.to_csv(
    "reports/customer_revenue_risk.csv",
    index=False
)

print("\nCustomer revenue risk report saved successfully!")
