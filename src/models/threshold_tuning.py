import joblib
from sklearn.metrics import precision_score, recall_score, f1_score

# Load validation data
X_val = joblib.load("data/processed/X_val.pkl")
y_val = joblib.load("data/processed/y_val.pkl")

# Load trained Logistic Regression model
model = joblib.load("models/logistic_regression.pkl")

# Get churn probabilities
y_prob = model.predict_proba(X_val)[:, 1]

# Test different thresholds
thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

for threshold in thresholds:

    y_pred = (y_prob >= threshold).astype(int)

    precision = precision_score(y_val, y_pred)
    recall = recall_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred)

    print("\nThreshold:", threshold)
    print("Precision:", round(precision, 3))
    print("Recall:", round(recall, 3))
    print("F1 Score:", round(f1, 3))