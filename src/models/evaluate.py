import joblib
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# Load testing data
X_test = joblib.load("data/processed/X_test.pkl")
y_test = joblib.load("data/processed/y_test.pkl")

# Load selected model
model = joblib.load("models/logistic_regression.pkl")

# Get churn probabilities
y_prob = model.predict_proba(X_test)[:, 1]

# Apply selected threshold
threshold = 0.40
y_pred = (y_prob >= threshold).astype(int)

# Evaluate model
print("Selected model: Logistic Regression")
print("Selected threshold:", threshold)

print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nROC-AUC Score:", roc_auc_score(y_test, y_prob))
