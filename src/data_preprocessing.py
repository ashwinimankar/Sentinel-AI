
import pandas as pd

print("Welcome to Sentinel AI!")

# Load transaction dataset
data = pd.read_csv("dataset/transactions.csv")

print("\n--- TRANSACTION DATA ---")
print(data.head())

# Total transactions
print("\nTotal Transactions:", len(data))

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Count fraudulent and genuine transactions
print("\nTransaction Classification:")
print(data["is_fraud"].value_counts())

print("\nData preprocessing completed successfully!")
