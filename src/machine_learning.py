
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

print("\n===== SENTINEL AI MACHINE LEARNING =====")

# Load transaction dataset
data = pd.read_csv("dataset/transactions.csv")

# Extract transaction hour
data["hour"] = data["time"].str.split(":").str[0].astype(int)

# Select input features
X = data[["amount", "hour", "transaction_type", "location"]]

# Select target column
y = data["is_fraud"]

# Divide numerical and categorical columns
numeric_features = ["amount", "hour"]
categorical_features = ["transaction_type", "location"]

# Prepare data processing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# Create Machine Learning pipeline
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Train the model
model.fit(X_train, y_train)

print("\nModel training completed successfully!")

# Make predictions
predictions = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

# Display classification report
print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

# Save trained model
joblib.dump(model, "models/fraud_model.pkl")

print("\nMachine Learning model saved successfully!")
print("Location: models/fraud_model.pkl")
