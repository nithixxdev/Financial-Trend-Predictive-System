```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

print("Loading stock market dataset...")

data = pd.read_csv("stock_data.csv")

required_columns = [
    "Open",
    "High",
    "Low",
    "Volume",
    "Close"
]

for column in required_columns:
    if column not in data.columns:
        raise Exception(f"Missing column: {column}")

data = data.dropna()

X = data[["Open", "High", "Low", "Volume"]]
y = data["Close"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Random Forest model...")

model = RandomForestRegressor(
    n_estimators=150,
    max_depth=8,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nModel Evaluation")
print("------------------------")
print(f"RMSE : {rmse:.2f}")
print(f"R2 Score : {r2:.4f}")

joblib.dump(model, "financial_model.pkl")

print("\nModel saved successfully as financial_model.pkl")

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance")
print(feature_importance)

print("\nTraining completed successfully.")
```
