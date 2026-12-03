import joblib

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# Load training data
X_train = joblib.load("data/processed/X_train.pkl")
y_train = joblib.load("data/processed/y_train.pkl")

# Load preprocessor
preprocessor = joblib.load("models/preprocessor.pkl")

# Create model pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train model
model.fit(X_train, y_train)

# Save trained model
joblib.dump(model, "models/logistic_regression.pkl")

print("Logistic Regression model trained successfully!")

# Create Random Forest pipeline
rf_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])

# Train Random Forest
rf_model.fit(X_train, y_train)

# Save trained model
joblib.dump(rf_model, "models/random_forest.pkl")

print("Random Forest model trained successfully!")

# Create XGBoost pipeline
xgb_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        random_state=42,
        eval_metric="logloss"
    ))
])

# Train XGBoost
xgb_model.fit(X_train, y_train)

# Save trained model
joblib.dump(xgb_model, "models/xgboost.pkl")

print("XGBoost model trained successfully!")