import pandas as pd
from pathlib import Path

# Get the main project folder
project_folder = Path(__file__).resolve().parents[2]

# Give the location of our dataset
file_path = project_folder / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

# Read the dataset
df = pd.read_csv(file_path)

# Display basic information
print("Dataset loaded successfully!")

print("\nDataset shape:")
print(df.shape)

print("\nFirst five rows:")
print(df.head())

print("\nColumn names:")
print(df.columns)

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nChurn count:")
print(df["Churn"].value_counts())

print("\nChurn percentage:")
print(df["Churn"].value_counts(normalize=True) * 100)



# Check the TotalCharges column

print("\nTotalCharges data type:")
print(df["TotalCharges"].dtype)

# Check whether any rows contain blank spaces
blank_values = df["TotalCharges"].astype(str).str.strip() == ""

print("\nNumber of blank TotalCharges values:")
print(blank_values.sum())

# Display those rows if they exist
print("\nRows with blank TotalCharges:")
print(df.loc[blank_values, ["customerID", "tenure", "TotalCharges", "Churn"]])


# Convert TotalCharges into numeric format

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Check missing values again
print("\nMissing TotalCharges after conversion:")
print(df["TotalCharges"].isnull().sum())

# Fill missing values with 0
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Check the result
print("\nMissing TotalCharges after cleaning:")
print(df["TotalCharges"].isnull().sum())

print("\nTotalCharges data type after cleaning:")
print(df["TotalCharges"].dtype)


# Save the cleaned dataset

output_path = project_folder / "data" / "processed" / "cleaned_customer_churn.csv"

df.to_csv(output_path, index=False)

print("\nCleaned dataset saved successfully!")
print("Saved location:", output_path)

print("\nFinal dataset shape:")
print(df.shape)

print("\nRemaining missing values:")
print(df.isnull().sum().sum())
