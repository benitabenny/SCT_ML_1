import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import pickle
import os

# Load dataset
df = pd.read_csv("../data/train.csv")

# Select features
features = ['GrLivArea', 'BedroomAbvGr', 'FullBath']
X = df[features]
y = df['SalePrice']

# Handle missing values
X = X.fillna(X.mean())

# Split data
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_val)

print("MAE:", mean_absolute_error(y_val, y_pred))
print("R2 Score:", r2_score(y_val, y_pred))

# Save model
os.makedirs("../models", exist_ok=True)
with open("../models/model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved successfully!")