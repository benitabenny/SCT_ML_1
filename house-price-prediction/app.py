from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

# 🔹 Load model safely (prevents path issues)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "models", "model.pkl")

model = pickle.load(open(model_path, "rb"))


# 🔹 HOME PAGE
@app.route('/')
def home():
    return render_template('index.html')


# 🔹 SINGLE PREDICTION
@app.route('/predict', methods=['POST'])
def predict():
    try:
        sqft = float(request.form['sqft'])
        bedrooms = int(request.form['bedrooms'])
        bathrooms = int(request.form['bathrooms'])

        features = np.array([[sqft, bedrooms, bathrooms]])
        prediction = model.predict(features)[0]

        # 📊 Graph data
        sizes = list(range(500, 4000, 200))
        prices = [int(model.predict([[s, bedrooms, bathrooms]])[0]) for s in sizes]

        return render_template('index.html',
                               prediction_text=f"Estimated Price: $ {int(prediction):,}",
                               sizes=sizes,
                               prices=prices,
                               selected_sqft=sqft,
                               selected_price=int(prediction))

    except:
        return render_template('index.html',
                               prediction_text="Invalid input!")


# 🔹 SCENARIO ANALYSIS (MULTIPLE PROPERTIES)
@app.route('/scenario', methods=['POST'])
def scenario():
    results = []

    try:
        for i in range(1, 4):
            sqft = float(request.form.get(f'sqft{i}', 0))
            bed = int(request.form.get(f'bed{i}', 0))
            bath = int(request.form.get(f'bath{i}', 0))

            if sqft > 0 and bed > 0 and bath > 0:
                pred = model.predict([[sqft, bed, bath]])[0]

                results.append({
                    "area": sqft,
                    "bed": bed,
                    "bath": bath,
                    "price": f"$ {int(pred):,}"
                })

        return render_template('index.html', scenario_results=results)

    except Exception as e:
        return render_template('index.html',
                               scenario_error="Error processing scenario inputs.")


# 🔹 RUN APP
if __name__ == "__main__":
    app.run(debug=True)