```python
import joblib
import numpy as np

print("=" * 50)
print("      Financial Trend Prediction System")
print("=" * 50)

try:
    model = joblib.load("financial_model.pkl")
    print("Model loaded successfully.\n")
except FileNotFoundError:
    print("Error: financial_model.pkl not found.")
    exit()

try:
    open_price = float(input("Enter Opening Price : "))
    high_price = float(input("Enter Highest Price : "))
    low_price = float(input("Enter Lowest Price : "))
    volume = int(input("Enter Trading Volume : "))

    if open_price <= 0 or high_price <= 0 or low_price <= 0 or volume <= 0:
        raise ValueError

except ValueError:
    print("\nInvalid input detected.")
    print("Please enter positive numeric values only.")
    exit()

input_data = np.array([[open_price, high_price, low_price, volume]])

predicted_price = model.predict(input_data)[0]

print("\nPrediction Result")
print("-" * 30)
print(f"Predicted Closing Price : ₹{predicted_price:.2f}")

difference = predicted_price - open_price

if difference > 0:
    print(f"Expected Gain        : ₹{difference:.2f}")
    print("Market Trend         : BULLISH 📈")
elif difference < 0:
    print(f"Expected Loss        : ₹{abs(difference):.2f}")
    print("Market Trend         : BEARISH 📉")
else:
    print("Market Trend         : STABLE ➖")

print("\nInvestment Suggestion")

if difference > 10:
    print("Recommendation : BUY")
elif difference < -10:
    print("Recommendation : SELL")
else:
    print("Recommendation : HOLD")

print("\nPrediction completed successfully.")
print("=" * 50)
```
