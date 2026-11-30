
from datetime import datetime
import pandas as pd
import joblib

print("\n===== SENTINEL AI PREDICTION SYSTEM =====")

# Load the saved machine learning model
model = joblib.load("models/fraud_model.pkl")

print("\nEnter Transaction Details")

# Validate transaction amount
while True:
    try:
        amount = float(input("Enter transaction amount: "))

        if amount <= 0:
            print("Amount must be greater than zero.")
        else:
            break

    except ValueError:
        print("Please enter a valid number.")


# Validate transaction time
while True:
    time = input("Enter transaction time (HH:MM): ").strip()

    try:
        datetime.strptime(time, "%H:%M")
        break
    except ValueError:
        print("Invalid time! Enter time like 10:30 or 02:30.")


# Validate transaction type
valid_types = {
    "upi": "UPI",
    "card": "Card",
    "cash": "Cash",
    "netbanking": "NetBanking"
}

while True:
    transaction_type = input(
        "Enter transaction type (UPI/Card/Cash/NetBanking): "
    ).strip().lower()

    if transaction_type in valid_types:
        transaction_type = valid_types[transaction_type]
        break
    else:
        print("Invalid transaction type! Please try again.")


# Validate transaction location
while True:
    location = input("Enter transaction location: ").strip()

    if location:
        location = location.title()
        break
    else:
        print("Location cannot be empty.")


# Extract transaction hour
hour = int(time.split(":")[0])

# Prepare input data
new_transaction = pd.DataFrame([{
    "amount": amount,
    "hour": hour,
    "transaction_type": transaction_type,
    "location": location
}])

# Predict transaction
prediction = model.predict(new_transaction)

# Calculate fraud probability
probability = model.predict_proba(new_transaction)[0][1]

print("\n===== PREDICTION RESULT =====")

if prediction[0] == 1:
    print("Result: FRAUDULENT TRANSACTION")
else:
    print("Result: GENUINE TRANSACTION")

print("Fraud Probability:", round(probability * 100, 2), "%")

# Explainable AI - Show warning signs

print("\n===== WHY THIS TRANSACTION WAS FLAGGED =====")

warning_signs = []

if amount > 50000:
    warning_signs.append("Transaction amount is unusually high.")

if hour < 5:
    warning_signs.append("Transaction was made during late-night hours.")

if warning_signs:
    for reason in warning_signs:
        print("-", reason)
else:
    print("No high-amount or late-night warning signs detected.")

print("\nThese are rule-based warning indicators,")
print("not an exact explanation of the ML model's internal decision.")


print("\nSentinel AI prediction completed!")
