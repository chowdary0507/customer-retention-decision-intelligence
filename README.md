# Customer Retention Decision Intelligence System

An end-to-end Machine Learning and Data Science project that predicts customer churn, identifies revenue at risk, prioritizes customers and supports retention decisions through business analytics and an interactive Streamlit dashboard.

## Project Overview

Customer churn is an important business problem in subscription-based businesses. Losing customers can affect recurring revenue and long-term business growth.

This project uses customer data to:
- Predict the probability of customer churn.
- Identify customers with higher churn risk.
- Estimate monthly and annual revenue exposure.
- Prioritize customers based on expected revenue at risk.
- Generate rule-based retention recommendations.
- Estimate campaign ROI under different business assumptions.
- Explain model predictions using SHAP.

## Tech Stack

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Streamlit
- Joblib
- Git and GitHub

## Dataset

**IBM Telco Customer Churn Dataset**

Source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

The dataset contains 7,043 customer records and 21 columns, including customer demographics, subscription details, services, billing information and churn status.

## Project Workflow

1. Data preprocessing and cleaning.
2. Exploratory Data Analysis.
3. Feature engineering and preprocessing pipelines.
4. Training Logistic Regression, Random Forest and XGBoost.
5. Model comparison using validation data.
6. Classification threshold tuning.
7. Final model evaluation on test data.
8. Global and individual SHAP explainability.
9. Revenue-at-risk analysis.
10. Customer prioritization.
11. Rule-based retention recommendations.
12. Retention ROI simulation.
13. Interactive Streamlit dashboard.

## Model Development

Three classification algorithms were evaluated:

- Logistic Regression
- Random Forest
- XGBoost

The dataset was divided into:
- Training: 4,507 records
- Validation: 1,127 records
- Testing: 1,409 records

The selected model is Logistic Regression, with a classification threshold of 0.40 selected using validation data.

### Final Test Results

| Metric | Result |
|---|---:|
| Accuracy | 78.21% |
| Precision | 58% |
| Recall | 67% |
| F1-score | 62% |
| ROC-AUC | 0.843 |

The threshold was selected to balance precision and recall for the churn class.

## Business Intelligence Features

### 1. Revenue at Risk

Estimates probability-weighted monthly and annual revenue exposure for each customer.

### 2. Customer Prioritization

Classifies customers into High, Medium and Low risk categories and ranks them using expected monthly revenue exposure.

### 3. Retention Recommendations

Generates rule-based suggestions using customer characteristics such as contract type, online security, technical support, payment method and tenure.

### 4. Retention ROI Analysis

Estimates potential campaign benefits, costs, profit and ROI using configurable business assumptions.

### 5. Model Explainability

Uses SHAP to explain global feature importance and individual customer predictions.

## Streamlit Dashboard

The dashboard includes:

- Business KPI cards.
- Customer risk distribution.
- Predicted churn distribution.
- Revenue exposure charts.
- Prioritized customer table.
- Individual customer search.
- Customer-level retention recommendations.
- Interactive ROI simulator.
- Model performance metrics.
- Confusion matrix and ROC curve.
- Global and individual SHAP explanations.

## Project Structure

```text
customer-retention-decision-intelligence/
│
├── app/
│   └── dashboard.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb
│
├── reports/
│
├── src/
│   ├── data/
│   │   └── preprocessing.py
│   │
│   ├── features/
│   │   └── feature_engineering.py
│   │
│   ├── models/
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   ├── predict.py
│   │   ├── compare_models.py
│   │   └── threshold_tuning.py
│   │
│   ├── explainability/
│   │   └── shap_analysis.py
│   │
│   └── business/
│       ├── revenue_analysis.py
│       ├── action_prioritization.py
│       ├── retention_recommendations.py
│       └── retention_roi.py
│
├── tests/
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/chowdary0507/customer-retention-decision-intelligence.git

cd customer-retention-decision-intelligence
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset from Kaggle and place the CSV file inside:

```text
data/raw/
```

## Running the Project

Run the scripts from the project root in the following order:

```bash
python src/data/preprocessing.py

python src/features/feature_engineering.py

python src/models/train.py

python src/models/compare_models.py

python src/models/threshold_tuning.py

python src/models/evaluate.py

python src/explainability/shap_analysis.py

python src/business/revenue_analysis.py

python src/business/action_prioritization.py

python src/business/retention_recommendations.py

python src/business/retention_roi.py
```

Launch the dashboard:

```bash
streamlit run app/dashboard.py
```

## Important Assumptions and Limitations

- Model predictions indicate estimated churn risk, not certainty.
- SHAP explains model behavior and does not establish causal relationships.
- Retention recommendations are rule-based suggestions, not proven interventions.
- Revenue at risk is probability-weighted revenue exposure, not confirmed lost revenue.
- Annual revenue exposure assumes monthly exposure remains constant over 12 months.
- ROI calculations use hypothetical campaign costs and retention success rates. They are scenario estimates, not measured campaign outcomes.
- The project uses a historical telecom customer dataset and has not been validated in a live production environment.

## Future Improvements

- Experiment with additional classification algorithms.
- Improve model calibration and decision threshold selection.
- Evaluate retention strategies using actual campaign outcomes.
- Add automated model monitoring.
- Deploy the dashboard for external access.

## Author
MASTANAIAH RAYANI
B.Tech Computer Science and Engineering  Specialization: Data Science and Machine Learning
