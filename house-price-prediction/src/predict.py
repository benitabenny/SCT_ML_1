import pandas as pd
import pickle

# Load model
model = pickle.load(open("../models/model.pkl", "rb"))

# Load test data
test_df = pd.read_csv("../data/test.csv")

features = ['GrLivArea', 'BedroomAbvGr', 'FullBath']
X_test = test_df[features]

# Handle missing values
X_test = X_test.fillna(X_test.mean())

# Predict
predictions = model.predict(X_test)

# Save results
output = pd.DataFrame({
    "Id": test_df["Id"],
    "SalePrice": predictions
})

output.to_csv("../predictions.csv", index=False)

print("Predictions saved as predictions.csv")