import joblib
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Load validation data
X_val = joblib.load("data/processed/X_val.pkl")
y_val = joblib.load("data/processed/y_val.pkl")

# Load trained models
models = {
    "Logistic Regression": joblib.load("models/logistic_regression.pkl"),
    "Random Forest": joblib.load("models/random_forest.pkl"),
    "XGBoost": joblib.load("models/xgboost.pkl")
}

# Compare model performance
for name, model in models.items():

    y_pred = model.predict(X_val)
    y_prob = model.predict_proba(X_val)[:, 1]

    print("\nModel:", name)
    print("Accuracy:", round(accuracy_score(y_val, y_pred), 3))
    print("Precision:", round(precision_score(y_val, y_pred), 3))
    print("Recall:", round(recall_score(y_val, y_pred), 3))
    print("F1 Score:", round(f1_score(y_val, y_pred), 3))
    print("ROC-AUC:", round(roc_auc_score(y_val, y_prob), 3))