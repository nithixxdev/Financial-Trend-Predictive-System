```python
from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

try:
    model = joblib.load("financial_model.pkl")
    print("Prediction model loaded successfully.")
except Exception as e:
    print("Failed to load model:", e)
    model = None

@app.route("/")
def home():
    return jsonify({
        "project": "Financial Trend Predictive System",
        "status": "Running",
        "developer": "AI & Data Science Student"
    })

@app.route("/predict", methods=["POST"])
def predict():

    if model is None:
        return jsonify({"error": "Prediction model not available."}), 500

    try:
        data = request.get_json()

        open_price = float(data["Open"])
        high_price = float(data["High"])
        low_price = float(data["Low"])
        volume = int(data["Volume"])

        input_data = np.array([[open_price,
                                high_price,
                                low_price,
                                volume]])

        prediction = model.predict(input_data)[0]

        trend = "Stable"

        if prediction > open_price:
            trend = "Bullish"

        elif prediction < open_price:
            trend = "Bearish"

        return jsonify({
            "Predicted_Close": round(float(prediction), 2),
            "Current_Open": open_price,
            "Expected_Change": round(prediction - open_price, 2),
            "Market_Trend": trend
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 400

@app.route("/health")
def health():
    return jsonify({
        "server": "Online",
        "model_loaded": model is not None
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
```
