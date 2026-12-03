import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import shap
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)


st.set_page_config(
    page_title="Customer Retention Intelligence",
    page_icon="📊",
    layout="wide"
)

st.title("Customer Retention Decision Intelligence System")

st.write(
    "An intelligent system to predict customer churn, "
    "identify revenue at risk and support retention decisions."
)

st.divider()


# Load project reports
customer_df = pd.read_csv("reports/customer_revenue_risk.csv")
priority_df = pd.read_csv("reports/prioritized_customers.csv")
recommendation_df = pd.read_csv("reports/retention_recommendations.csv")
roi_df = pd.read_csv("reports/retention_roi_analysis.csv")

# Load trained model
model = joblib.load("models/logistic_regression.pkl")


total_customers = len(customer_df)

predicted_churners = int(customer_df["PredictedChurn"].sum())

total_revenue_at_risk = customer_df[
    "ExpectedMonthlyRevenueAtRisk"
].sum()

high_risk_customers = len(
    priority_df[priority_df["RiskCategory"] == "High"]
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", total_customers)

col2.metric("Predicted Churners", predicted_churners)

col3.metric(
    "Monthly Revenue at Risk",
    f"${total_revenue_at_risk:,.2f}"
)

col4.metric("High-Risk Customers", high_risk_customers)

st.divider()


# Risk analysis section
st.header("Customer Risk Analysis")

col1, col2 = st.columns(2)

# Customer distribution by risk category
risk_counts = priority_df["RiskCategory"].value_counts()

with col1:
    st.subheader("Customers by Risk Category")
    st.bar_chart(risk_counts)

# Predicted churn distribution
churn_counts = customer_df["PredictedChurn"].value_counts()

churn_counts.index = churn_counts.index.map({
    0: "Not Predicted to Churn",
    1: "Predicted to Churn"
})

with col2:
    st.subheader("Predicted Churn Distribution")
    st.bar_chart(churn_counts)

st.divider()

# Revenue exposure by risk category
st.subheader("Revenue at Risk by Customer Category")

risk_revenue = priority_df.groupby(
    "RiskCategory"
)["ExpectedMonthlyRevenueAtRisk"].sum()

st.bar_chart(risk_revenue)

st.divider()



# Individual customer analysis
st.header("Individual Customer Analysis")

# Show customers in priority order
st.subheader("Prioritized Customer List")

display_columns = [
    "PriorityRank",
    "CustomerID",
    "ChurnProbability",
    "ExpectedMonthlyRevenueAtRisk",
    "RiskCategory"
]

st.dataframe(
    priority_df[display_columns].sort_values("PriorityRank"),
    use_container_width=True,
    hide_index=True
)

st.divider()

# Search for an individual customer
st.subheader("Search Customer")

customer_ids = recommendation_df["CustomerID"].tolist()

selected_customer_id = st.selectbox(
    "Select a Customer ID",
    customer_ids
)

# Get selected customer's information
selected_customer = recommendation_df[
    recommendation_df["CustomerID"] == selected_customer_id
].iloc[0]

# Display customer information
col1, col2, col3 = st.columns(3)

col1.metric(
    "Churn Probability",
    f"{selected_customer['ChurnProbability']:.2%}"
)

col2.metric(
    "Monthly Revenue at Risk",
    f"${selected_customer['ExpectedMonthlyRevenueAtRisk']:.2f}"
)

col3.metric(
    "Risk Category",
    selected_customer["RiskCategory"]
)

# Show customer details
st.subheader("Customer Details")

details = [
    "gender",
    "tenure",
    "Contract",
    "InternetService",
    "OnlineSecurity",
    "TechSupport",
    "PaymentMethod"
]

st.dataframe(
    selected_customer[details].to_frame(
        name="Customer Information"
    ),
    use_container_width=True
)

# Display recommended retention actions
st.subheader("Recommended Retention Actions")

actions = selected_customer["RecommendedActions"].split("; ")

for action in actions:
    st.write("•", action)


# Retention ROI Simulator
st.header("Retention Campaign ROI Simulator")

st.write(
    "Experiment with campaign costs and assumed retention "
    "success rates to estimate financial outcomes."
)

col1, col2 = st.columns(2)

with col1:
    campaign_cost = st.slider(
        "Campaign Cost per Customer ($)",
        min_value=1,
        max_value=50,
        value=10
    )

with col2:
    success_rate = st.slider(
        "Assumed Retention Success Rate (%)",
        min_value=5,
        max_value=80,
        value=30
    )

# Select customers for the campaign
risk_options = ["All", "High", "Medium", "Low"]

selected_risk = st.selectbox(
    "Select Customer Risk Category",
    risk_options
)

if selected_risk == "All":
    campaign_df = recommendation_df.copy()
else:
    campaign_df = recommendation_df[
        recommendation_df["RiskCategory"] == selected_risk
    ].copy()

# Calculate expected financial outcomes
customer_count = len(campaign_df)

total_campaign_cost = customer_count * campaign_cost

expected_benefit = (
    campaign_df["ExpectedAnnualRevenueAtRisk"].sum()
    * (success_rate / 100)
)

estimated_profit = expected_benefit - total_campaign_cost

if total_campaign_cost > 0:
    estimated_roi = (
        estimated_profit / total_campaign_cost
    ) * 100
else:
    estimated_roi = 0

# Display results
st.subheader("Campaign Financial Summary")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Targeted Customers", customer_count)

col2.metric(
    "Campaign Cost",
    f"${total_campaign_cost:,.2f}"
)

col3.metric(
    "Expected Benefit",
    f"${expected_benefit:,.2f}"
)

col4.metric(
    "Estimated ROI",
    f"{estimated_roi:,.2f}%"
)

st.metric(
    "Estimated Profit",
    f"${estimated_profit:,.2f}"
)

# Explain the assumptions
st.caption(
    "Note: This is a hypothetical financial simulation. "
    "The retention success rate and campaign cost are user-defined "
    "assumptions, not measured campaign results."
)


# Model Performance Evaluation
st.header("Machine Learning Model Performance")

# Load test data
X_test = joblib.load("data/processed/X_test.pkl")
y_test = joblib.load("data/processed/y_test.pkl")

# Predict churn probabilities
churn_probabilities = model.predict_proba(X_test)[:, 1]

# Apply selected threshold
threshold = 0.40

y_pred = (churn_probabilities >= threshold).astype(int)

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, churn_probabilities)

st.write("Selected Model: Logistic Regression")
st.write("Classification Threshold:", threshold)

# Display metrics
col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Accuracy", f"{accuracy:.2%}")
col2.metric("Precision", f"{precision:.2%}")
col3.metric("Recall", f"{recall:.2%}")
col4.metric("F1 Score", f"{f1:.2%}")
col5.metric("ROC-AUC", f"{roc_auc:.3f}")

st.divider()

# Confusion Matrix and ROC Curve
col1, col2 = st.columns(2)

with col1:
    st.subheader("Confusion Matrix")

    fig, ax = plt.subplots()

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=["Not Churn", "Churn"],
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)

with col2:
    st.subheader("ROC Curve")

    fig, ax = plt.subplots()

    RocCurveDisplay.from_predictions(
        y_test,
        churn_probabilities,
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)

st.caption(
    "Metrics are calculated on the held-out test dataset. "
    "The classification threshold of 0.40 was selected "
    "using validation data."
)


# SHAP Explainability
st.header("Model Explainability (SHAP)")

st.write(
    "SHAP helps explain how different customer features "
    "influence the model's churn predictions."
)

col1, col2 = st.columns(2)

with col1:
    st.subheader("SHAP Summary Plot")

    st.image(
        "reports/shap_summary.png",
        caption="Feature impact on churn predictions",
        use_container_width=True
    )

with col2:
    st.subheader("SHAP Feature Importance")

    st.image(
        "reports/shap_feature_importance.png",
        caption="Most influential features in the model",
        use_container_width=True
    )

st.caption(
    "SHAP values explain model behavior, not causal relationships. "
    "A feature's contribution does not prove that changing it "
    "will prevent customer churn."
)


# Individual Customer SHAP Explanation
st.header("Individual Customer Explainability")

# Load original customer data and validation data
cleaned_df = pd.read_csv(
    "data/processed/cleaned_customer_churn.csv"
)

X_val = joblib.load("data/processed/X_val.pkl")

# Get the preprocessing and classification steps
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

# Transform validation data
X_val_processed = preprocessor.transform(X_val)

# Get feature names after preprocessing
feature_names = preprocessor.get_feature_names_out()

# Create SHAP explainer
explainer = shap.LinearExplainer(
    classifier,
    X_val_processed
)

st.write(
    "Select a customer to understand which features "
    "influenced the model's churn prediction."
)

# Select customer
customer_id = st.selectbox(
    "Choose a customer for SHAP explanation",
    recommendation_df["CustomerID"].tolist(),
    key="shap_customer"
)

# Get the selected customer's original features
customer_features = cleaned_df[
    cleaned_df["customerID"] == customer_id
].drop(columns=["customerID", "Churn"])

# Keep the same feature order used during model training
customer_features = customer_features[X_val.columns]

# Transform the selected customer
customer_processed = preprocessor.transform(customer_features)

# Calculate SHAP values
customer_shap_values = explainer.shap_values(
    customer_processed
)

# Convert SHAP values into a simple table
shap_values_df = pd.DataFrame({
    "Feature": feature_names,
    "SHAP Value": np.array(customer_shap_values).flatten()
})

# Sort by absolute SHAP contribution
shap_values_df["Importance"] = (
    shap_values_df["SHAP Value"].abs()
)

shap_values_df = shap_values_df.sort_values(
    "Importance",
    ascending=False
)

# Display the five most influential features
st.subheader("Top 5 Influential Features")

top_features = shap_values_df.head(5)

st.dataframe(
    top_features[["Feature", "SHAP Value"]],
    use_container_width=True,
    hide_index=True
)

# Display feature contributions
st.subheader("Feature Contribution Chart")

chart_data = top_features.set_index("Feature")["SHAP Value"]

st.bar_chart(chart_data)

st.caption(
    "Positive SHAP values push the model prediction towards churn. "
    "Negative SHAP values push it away from churn. "
    "These are model contributions, not causal effects."
)
