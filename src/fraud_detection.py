
import pandas as pd

# Load transaction dataset
data = pd.read_csv("dataset/transactions.csv")

print("\n===== SENTINEL AI FRAUD DETECTION =====")

# Identify suspicious transactions
def detect_fraud(row):

    if row["amount"] > 50000:
        return "High Risk"

    elif int(row["time"].split(":")[0]) < 5:
        return "Medium Risk"

    else:
        return "Low Risk"


# Apply fraud detection
data["risk_level"] = data.apply(detect_fraud, axis=1)

# Display transaction results
print(data[["transaction_id", "amount", "location", "risk_level"]])

# Display risk summary
print("\n===== RISK SUMMARY =====")
print(data["risk_level"].value_counts())

# Save results
data.to_csv("reports/fraud_detection_results.csv", index=False)

print("\nFraud detection completed successfully!")
print("Results saved in reports folder.")
