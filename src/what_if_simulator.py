
import pandas as pd
import joblib
from datetime import datetime

print("\n===== SENTINEL AI WHAT-IF FRAUD SIMULATOR =====")

# Load trained machine learning model
model = joblib.load("models/fraud_model.pkl")

# Get original transaction details
print("\nEnter Original Transaction Details")

while True:
    try:
        amount = float(input("Enter transaction amount: "))
        if amount > 0:
            break
        print("Amount must be greater than zero.")
    except ValueError:
        print("Please enter a valid number.")

while True:
    time = input("Enter transaction time (HH:MM): ").strip()
    try:
        datetime.strptime(time, "%H:%M")
        break
    except ValueError:
        print("Enter time like 10:30 or 02:30.")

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
    print("Invalid transaction type. Try again.")

location = input("Enter transaction location: ").strip().title()

while not location:
    print("Location cannot be empty.")
    location = input("Enter transaction location: ").strip().title()

hour = int(time.split(":")[0])

# Predict original transaction
original_data = pd.DataFrame([{
    "amount": amount,
    "hour": hour,
    "transaction_type": transaction_type,
    "location": location
}])

original_prediction = model.predict(original_data)[0]
original_probability = model.predict_proba(original_data)[0][1]

# Get changed transaction details
print("\n===== CHANGE TRANSACTION DETAILS =====")

while True:
    try:
        new_amount = float(input("Enter new transaction amount: "))
        if new_amount > 0:
            break
        print("Amount must be greater than zero.")
    except ValueError:
        print("Please enter a valid number.")

while True:
    new_time = input("Enter new transaction time (HH:MM): ").strip()
    try:
        datetime.strptime(new_time, "%H:%M")
        break
    except ValueError:
        print("Enter time like 10:30 or 02:30.")

new_hour = int(new_time.split(":")[0])

# Predict changed transaction
new_data = pd.DataFrame([{
    "amount": new_amount,
    "hour": new_hour,
    "transaction_type": transaction_type,
    "location": location
}])

new_prediction = model.predict(new_data)[0]
new_probability = model.predict_proba(new_data)[0][1]

# Display comparison
print("\n===== WHAT-IF SIMULATION RESULTS =====")

print("\nOriginal Transaction")
print("Amount: Rs.", amount)
print("Time:", time)
print("Prediction:", "FRAUDULENT" if original_prediction == 1 else "GENUINE")
print("Fraud Probability:", round(original_probability * 100, 2), "%")

print("\nModified Transaction")
print("Amount: Rs.", new_amount)
print("Time:", new_time)
print("Prediction:", "FRAUDULENT" if new_prediction == 1 else "GENUINE")
print("Fraud Probability:", round(new_probability * 100, 2), "%")

print("\n===== SIMULATION COMPLETED =====")
print("Only amount and time were changed.")
print("Transaction type and location remained the same.")
