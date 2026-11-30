
import pandas as pd

# Load transaction dataset
data = pd.read_csv("dataset/transactions.csv")

print("\n===== SENTINEL AI RISK ANALYSIS =====")

# Calculate risk score
def calculate_risk(row):

    score = 0

    # Check transaction amount
    if row["amount"] > 50000:
        score += 60

    # Check transaction time
    hour = int(row["time"].split(":")[0])

    if hour < 5:
        score += 40

    return score


# Calculate risk scores
data["risk_score"] = data.apply(calculate_risk, axis=1)

# Classify risk levels
def classify_risk(score):

    if score >= 80:
        return "High Risk"

    elif score >= 40:
        return "Medium Risk"

    else:
        return "Low Risk"


data["risk_level"] = data["risk_score"].apply(classify_risk)

# Display results
print("\nTransaction Risk Analysis:")
print(data[["transaction_id", "amount", "time",
            "risk_score", "risk_level"]])

# Display risk summary
print("\n===== RISK SUMMARY =====")
print(data["risk_level"].value_counts())

# Save results
data.to_csv("reports/risk_analysis_results.csv", index=False)

print("\nRisk analysis completed successfully!")
print("Results saved in reports folder.")

