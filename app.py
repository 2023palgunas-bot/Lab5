from flask import Flask, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)
model = joblib.load("model.pkl")
columns = joblib.load("columns.pkl")
encoders = joblib.load("encoders.pkl")


@app.route("/")
def home():
    return "Customer Churn Prediction API Running"


@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    input_data = pd.DataFrame([data])
    input_data = input_data.reindex(columns=columns, fill_value=0)

    # Encode any text fields (e.g. "Female", "Yes") using the same
    # encoders that were fit during training.
    for column, le in encoders.items():
        if column in input_data.columns:
            input_data[column] = le.transform(input_data[column].astype(str))

    prediction = model.predict(input_data)[0]
    result = "Churn" if prediction == 1 else "No Churn"
    return jsonify({"prediction": result})


if __name__ == "__main__":
    app.run(debug=True)
