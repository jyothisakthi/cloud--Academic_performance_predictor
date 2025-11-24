from flask import Flask, request, jsonify, send_file
import pickle
import numpy as np
import pandas as pd
import tempfile
from flask_cors import CORS
from flask_cors import CORS
app = Flask(__name__)

# Enable CORS AFTER app is created
CORS(app, resources={r"/*": {"origins": "*"}})

app = Flask(__name__)
CORS(app)

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Mapping Excel column names → model feature names
COLUMN_MAP = {
    "Hours studied per week": "hours_studied",
    "Failed a subject/grade": "failed_before",
    "Family help with studies": "family_help",
    "Paid extra classes": "paid_classes",
    "Extra educational support": "extra_support",
    "Internet access at home": "internet",
    "Extracurricular activities": "extracurricular",
    "Last exam score": "last_score",
    "Average attendance": "attendance",
    "Want higher education": "higher_education"
}

YES_NO_COLUMNS = [
    "failed_before",
    "family_help",
    "paid_classes",
    "extra_support",
    "internet",
    "extracurricular",
    "higher_education"
]

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    features = np.array([[ 
        float(data["hours_studied"]),
        1 if data["failed_before"] == "Yes" else 0,
        1 if data["family_help"] == "Yes" else 0,
        1 if data["paid_classes"] == "Yes" else 0,
        1 if data["extra_support"] == "Yes" else 0,
        1 if data["internet"] == "Yes" else 0,
        1 if data["extracurricular"] == "Yes" else 0,
        float(data["last_score"]),
        float(data["attendance"]),
        1 if data["higher_education"] == "Yes" else 0
    ]])

    result = model.predict(features)[0]
    return jsonify({"prediction": result})


@app.route("/bulk_predict", methods=["POST"])
def bulk_predict():
    file = request.files["file"]

    # Read Excel / CSV
    if file.filename.endswith(".xlsx"):
        df = pd.read_excel(file)
    else:
        df = pd.read_csv(file)

    # Rename long Excel column names to model names
    df.rename(columns=COLUMN_MAP, inplace=True)

    # Convert Yes/No → 1/0
    for col in YES_NO_COLUMNS:
        df[col] = df[col].map({"Yes": 1, "No": 0})

    # Select model features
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

    # Run predictions
    df["Prediction"] = model.predict(X)

    # Return file
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx")
    df.to_excel(temp.name, index=False)

    return send_file(temp.name, as_attachment=True, download_name="predicted.xlsx")


if __name__ == "__main__":
    app.run(port=5000, debug=True)
