import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# -------------------------------
# Load Dataset
# -------------------------------
data = pd.read_csv("Housing.csv")

# Display first 5 rows
print("First 5 Records:\n")
print(data.head())

# Display column names
print("\nColumns in Dataset:\n")
print(data.columns)

# -------------------------------
# Select Features and Target
# -------------------------------
X = data[['area', 'bedrooms', 'bathrooms']]

y = data['Hprice']

# -------------------------------
# Split Dataset
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -------------------------------
# Train Model
# -------------------------------
model = LinearRegression()

model.fit(X_train, y_train)

# -------------------------------
# Prediction
# -------------------------------
predictions = model.predict(X_test)

print("\nPredicted Prices:\n")
print(predictions)

# -------------------------------
# Accuracy
# -------------------------------
print("\nModel Performance")

print("R2 Score :", r2_score(y_test, predictions))

print("Mean Squared Error :", mean_squared_error(y_test, predictions))

# -------------------------------
# Coefficients
# -------------------------------
print("\nIntercept :", model.intercept_)

print("Coefficients :")

for feature, coef in zip(X.columns, model.coef_):
    print(feature, ":", coef)

# -------------------------------
# Predict a New House Price
# -------------------------------

new_house = pd.DataFrame({
    'area': [5000],
    'bedrooms': [3],
    'bathrooms': [2]
})

predicted_price = model.predict(new_house)

print("\nPredicted Price for New House : ₹", predicted_price[0])

# -------------------------------
# Scatter Plot
# -------------------------------

plt.figure(figsize=(8,6))

plt.scatter(y_test, predictions)

plt.xlabel("Actual Price")

plt.ylabel("Predicted Price")

plt.title("Actual Price vs Predicted Price")

plt.grid(True)

plt.show()