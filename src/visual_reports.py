
import pandas as pd
import matplotlib.pyplot as plt
import os

print("\n===== SENTINEL AI VISUAL REPORTS =====")

# Load transaction dataset
data = pd.read_csv("dataset/transactions.csv")

# Create reports folder if it does not exist
os.makedirs("reports", exist_ok=True)


# CHART 1: Fraud vs Genuine Transactions
fraud_counts = data["is_fraud"].value_counts().sort_index()

labels = ["Genuine", "Fraudulent"]
values = [
    fraud_counts.get(0, 0),
    fraud_counts.get(1, 0)
]

plt.figure(figsize=(7, 5))
plt.bar(labels, values)
plt.title("Genuine vs Fraudulent Transactions")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")
plt.savefig("reports/fraud_comparison.png")
plt.show()
plt.close()


# Calculate risk scores
def calculate_risk(row):
    score = 0

    if row["amount"] > 50000:
        score += 60

    hour = int(row["time"].split(":")[0])

    if hour < 5:
        score += 40

    return score


data["risk_score"] = data.apply(calculate_risk, axis=1)


# CHART 2: Transaction Risk Analysis
data["risk_level"] = data["risk_score"].apply(
    lambda score: "High Risk" if score >= 80
    else "Medium Risk" if score >= 40
    else "Low Risk"
)

risk_counts = data["risk_level"].value_counts()

plt.figure(figsize=(7, 5))
plt.bar(risk_counts.index, risk_counts.values)
plt.title("Transaction Risk Analysis")
plt.xlabel("Risk Level")
plt.ylabel("Number of Transactions")
plt.savefig("reports/risk_analysis.png")
plt.show()
plt.close()


# CHART 3: Transaction Amount Analysis
plt.figure(figsize=(10, 5))
plt.bar(data["transaction_id"], data["amount"])
plt.title("Transaction Amount Analysis")
plt.xlabel("Transaction ID")
plt.ylabel("Transaction Amount (Rs.)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("reports/transaction_amounts.png")
plt.show()
plt.close()


print("\nAll visual reports generated successfully!")
print("Check the reports folder for three chart images.")
