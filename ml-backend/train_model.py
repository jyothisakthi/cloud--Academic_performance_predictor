import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle

# Load dataset
df = pd.read_excel("data.xlsx")

# Replace Yes/No with 1/0
yes_no_cols = [
    "failed_before", "family_help", "paid_classes", "extra_support",
    "internet", "extracurricular", "higher_education"
]

for col in yes_no_cols:
    df[col] = df[col].map({"Yes": 1, "No": 0})

# Features
X = df[[
    "hours_studied",
    "failed_before",
    "family_help",
    "paid_classes",
    "extra_support",
    "internet",
    "extracurricular",
    "last_score",
    "attendance",
    "higher_education"
]]

# Target
y = df["result"]  # Pass / Fail column

# Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# XGBoost model
model = xgb.XGBClassifier(
    n_estimators=150,
    max_depth=4,
    learning_rate=0.1,
    subsample=0.9,
    colsample_bytree=0.9,
    eval_metric="logloss"
)

model.fit(X_train, Y_train)

# Test accuracy
predictions = model.predict(X_test)
print("Accuracy:", accuracy_score(Y_test, predictions))

# Save model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)