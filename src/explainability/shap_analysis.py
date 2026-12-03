import joblib
import shap

# Load trained model
model = joblib.load("models/logistic_regression.pkl")

# Load validation data
X_val = joblib.load("data/processed/X_val.pkl")

# Get preprocessing and classifier from pipeline
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

# Transform validation data
X_val_processed = preprocessor.transform(X_val)

# Get feature names
feature_names = preprocessor.get_feature_names_out()

# Create SHAP explainer
explainer = shap.LinearExplainer(
    classifier,
    X_val_processed
)

# Calculate SHAP values
shap_values = explainer(X_val_processed)

print("SHAP analysis completed successfully!")
print("Number of customers explained:", X_val_processed.shape[0])
print("Number of features:", len(feature_names))

import matplotlib.pyplot as plt

# SHAP summary plot
shap.summary_plot(
    shap_values,
    X_val_processed,
    feature_names=feature_names,
    show=False
)

plt.tight_layout()
plt.savefig("reports/shap_summary.png", dpi=300, bbox_inches="tight")
plt.show()

# SHAP feature importance bar plot
shap.summary_plot(
    shap_values,
    X_val_processed,
    feature_names=feature_names,
    plot_type="bar",
    show=False
)

plt.tight_layout()
plt.savefig("reports/shap_feature_importance.png", dpi=300, bbox_inches="tight")
plt.show()

print("SHAP plots saved successfully!")
